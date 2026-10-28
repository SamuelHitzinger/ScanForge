import CoreML
import CryptoKit
import Foundation

enum LiveModelError: LocalizedError {
    case invalid(String)
    var errorDescription: String? { if case .invalid(let text) = self { return text }; return nil }
}

/// Installed as a complete four-model set. The marker is written only after every compile.
enum LiveModelStore {
    private static let installationGate = DispatchSemaphore(value: 1)
    static let names = ["EdgeTAMVideoImageEncoder", "EdgeTAMVideoInitializer",
                        "EdgeTAMVideoMemoryEncoder", "EdgeTAMVideoPropagator"]
    static var root: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("EdgeTAM-v1", isDirectory: true)
    }
    static var installed: Bool {
        FileManager.default.fileExists(atPath: root.appendingPathComponent("installed.json").path)
            && names.allSatisfy { FileManager.default.fileExists(atPath: compiled($0).path) }
    }
    static func compiled(_ name: String) -> URL { root.appendingPathComponent(name + ".mlmodelc") }

    struct Listing: Decodable { let models: [Entry] }
    struct Entry: Decodable { let name: String; let revision: String; let bytes: Int }

    /// Caller uses Task.detached: extraction/hashing never executes on the UI/capture queue.
    static func install(config: PCServerConfig) async throws {
        // Multiple screens may request installation. Never replace caches concurrently.
        guard installationGate.wait(timeout: .now()) == .success else {
            throw LiveModelError.invalid("An EdgeTAM installation is already in progress.")
        }
        defer { installationGate.signal() }
        guard !installed else { return }
        let fm = FileManager.default
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        func request(_ path: String) throws -> URLRequest {
            guard let url = URL(string: path, relativeTo: config.baseURL)?.absoluteURL else { throw PCServerError.badResponse }
            var request = URLRequest(url: url)
            request.timeoutInterval = 300
            request.setValue("Bearer " + config.token, forHTTPHeaderField: "Authorization")
            return request
        }
        let (data, response) = try await URLSession.shared.data(for: request("/api/models"))
        try validate(response, config: config)
        let listing = try JSONDecoder().decode(Listing.self, from: data)
        var revisions: [String: String] = [:]
        for name in names {
            try Task.checkCancellation()
            guard let entry = listing.models.first(where: { $0.name == name + ".mlpackage" }) else {
                throw LiveModelError.invalid("EdgeTAM not installed on the PC: missing \(name).mlpackage")
            }
            guard entry.bytes > 0, entry.bytes <= 2 * 1024 * 1024 * 1024 else { throw PCServerError.badResponse }
            let (download, response) = try await URLSession.shared.download(for: request("/api/models/" + entry.name))
            defer { try? fm.removeItem(at: download) }
            try validate(response, config: config)
            let staging = root.appendingPathComponent(UUID().uuidString, isDirectory: true)
            try fm.createDirectory(at: staging, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: staging) }
            let files = try StoredModelZIP.extract(download, to: staging, package: entry.name, limit: entry.bytes)
            var hash = SHA256()
            for file in files.sorted(by: { $0.relative < $1.relative }) {
                hash.update(data: Data((file.relative + "\0").utf8))
                let handle = try FileHandle(forReadingFrom: file.url)
                defer { try? handle.close() }
                while let chunk = try handle.read(upToCount: 1_048_576), !chunk.isEmpty { hash.update(data: chunk) }
            }
            let revision = hash.finalize().map { String(format: "%02x", $0) }.joined()
            guard revision == entry.revision else { throw LiveModelError.invalid("Model changed during download. Try again.") }
            let compiledURL = try await MLModel.compileModel(at: staging.appendingPathComponent(entry.name))
            defer { try? fm.removeItem(at: compiledURL) }
            let destination = compiled(name)
            if fm.fileExists(atPath: destination.path) { try fm.removeItem(at: destination) }
            try fm.copyItem(at: compiledURL, to: destination)
            revisions[name] = revision
        }
        try JSONEncoder().encode(revisions).write(to: root.appendingPathComponent("installed.json"), options: .atomic)
    }

    private static func validate(_ response: URLResponse, config: PCServerConfig) throws {
        guard let http = response as? HTTPURLResponse else { throw PCServerError.badResponse }
        guard http.statusCode == 200 else { throw PCServerError.http(http.statusCode, "Model download failed") }
        guard response.url?.host == config.baseURL.host else { throw PCServerError.badResponse }
    }
}

/// Foundation has no public unzip API. Accept precisely the server's ZIP_STORED subset:
/// no descriptors, encryption, Zip64, links, duplicate paths, or traversal; CRC verified.
enum StoredModelZIP {
    struct File { let relative: String; let url: URL }
    private struct Record {
        let name: String
        let size: Int
        let crc: UInt32
        let flags: Int
    }
    private static let crcTable: [UInt32] = (0..<256).map { value in
        var c = UInt32(value)
        for _ in 0..<8 { c = c & 1 == 0 ? c >> 1 : (c >> 1) ^ 0xedb88320 }
        return c
    }
    static func extract(_ archive: URL, to folder: URL, package: String, limit: Int) throws -> [File] {
        let data = try Data(contentsOf: archive, options: .mappedIfSafe)
        func u16(_ i: Int) -> Int { Int(data[i]) | Int(data[i + 1]) << 8 }
        func u32(_ i: Int) -> UInt32 { UInt32(u16(i)) | UInt32(u16(i + 2)) << 16 }
        var offset = 0, total = 0
        var seen = Set<String>(), files: [File] = []
        var records: [Int: Record] = [:]
        while offset + 4 <= data.count, u32(offset) == 0x04034b50 {
            guard offset + 30 <= data.count else { throw LiveModelError.invalid("Truncated model ZIP") }
            let flags = u16(offset + 6), method = u16(offset + 8)
            let crc = u32(offset + 14), size = Int(u32(offset + 18))
            let nameCount = u16(offset + 26), extraCount = u16(offset + 28)
            let start = offset + 30 + nameCount + extraCount
            guard flags & ~0x800 == 0, method == 0, size == Int(u32(offset + 22)),
                  size != Int(UInt32.max), start <= data.count, size <= data.count - start,
                  size <= limit - total, files.count < 4096,
                  let name = String(data: data[(offset + 30)..<(offset + 30 + nameCount)], encoding: .utf8),
                  name.hasPrefix(package + "/"), !name.contains("\\"), !name.contains(":"), !name.contains("\0"),
                  !name.split(separator: "/", omittingEmptySubsequences: false).contains(where: { $0 == ".." || $0 == "." || $0.isEmpty }),
                  seen.insert(name.lowercased()).inserted else { throw LiveModelError.invalid("Unsupported or unsafe model ZIP") }
            let bytes = data[start..<(start + size)]
            var check: UInt32 = 0xffffffff
            for byte in bytes { check = crcTable[Int((check ^ UInt32(byte)) & 255)] ^ (check >> 8) }
            guard (check ^ 0xffffffff) == crc else { throw LiveModelError.invalid("Model ZIP checksum failed") }
            let url = folder.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(bytes).write(to: url)
            files.append(File(relative: String(name.dropFirst(package.count + 1)), url: url))
            records[offset] = Record(name: name, size: size, crc: crc, flags: flags)
            total += size; offset = start + size
        }
        guard total == limit, !files.isEmpty, offset + 4 <= data.count, u32(offset) == 0x02014b50,
              files.contains(where: { $0.relative == "Manifest.json" }) else {
            throw LiveModelError.invalid("Incomplete model ZIP")
        }
        // Local headers alone do not identify links or prove that the ZIP was completed.
        // Require a matching central record for every file and a complete single-disk EOCD.
        let centralStart = offset
        var centralOffsets = Set<Int>()
        while offset + 4 <= data.count, u32(offset) == 0x02014b50 {
            guard offset + 46 <= data.count else { throw LiveModelError.invalid("Truncated ZIP directory") }
            let nameCount = u16(offset + 28), extraCount = u16(offset + 30), commentCount = u16(offset + 32)
            let end = offset + 46 + nameCount + extraCount + commentCount
            let localOffset = Int(u32(offset + 42))
            let fileType = (u32(offset + 38) >> 16) & 0xf000
            guard end <= data.count, u16(offset + 34) == 0,
                  fileType == 0 || fileType == 0x8000,
                  let record = records[localOffset], centralOffsets.insert(localOffset).inserted,
                  u16(offset + 8) == record.flags, u16(offset + 10) == 0,
                  u32(offset + 16) == record.crc,
                  Int(u32(offset + 20)) == record.size, Int(u32(offset + 24)) == record.size,
                  String(data: data[(offset + 46)..<(offset + 46 + nameCount)], encoding: .utf8) == record.name else {
                throw LiveModelError.invalid("Unsupported or inconsistent ZIP directory")
            }
            offset = end
        }
        let centralSize = offset - centralStart
        guard centralOffsets.count == records.count, offset + 22 <= data.count, u32(offset) == 0x06054b50,
              u16(offset + 4) == 0, u16(offset + 6) == 0,
              u16(offset + 8) == files.count, u16(offset + 10) == files.count,
              Int(u32(offset + 12)) == centralSize, Int(u32(offset + 16)) == centralStart,
              offset + 22 + u16(offset + 20) == data.count else {
            throw LiveModelError.invalid("Incomplete model ZIP directory")
        }
        return files
    }
}
