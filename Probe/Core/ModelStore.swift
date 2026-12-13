import Compression
import CoreML
import CoreVideo
import Foundation

/// Compute-unit settings by their short names in step arguments.
enum Units: String, CaseIterable {
    case cpu, gpu, ane, all

    init?(arg: String) {
        switch arg.lowercased() {
        case "cpu", "cpuonly": self = .cpu
        case "gpu", "cpuandgpu": self = .gpu
        case "ane", "ne", "cpuandneuralengine": self = .ane
        case "all": self = .all
        default: return nil
        }
    }

    var computeUnits: MLComputeUnits {
        switch self {
        case .cpu: return .cpuOnly
        case .gpu: return .cpuAndGPU
        case .ane: return .cpuAndNeuralEngine
        case .all: return .all
        }
    }

    /// The MLComputeUnits name, as in Apple's documentation.
    var label: String {
        switch self {
        case .cpu: return "cpuOnly"
        case .gpu: return "cpuAndGPU"
        case .ane: return "cpuAndNeuralEngine"
        case .all: return "all"
        }
    }

    static func parse(_ list: [String]) -> (units: [Units], unknown: [String]) {
        var u: [Units] = [], bad: [String] = []
        for s in list {
            if let x = Units(arg: s) { if !u.contains(x) { u.append(x) } } else { bad.append(s) }
        }
        return (u, bad)
    }
}

/// Finds a Core ML model by name, compiles it on the device when needed and keeps the
/// compiled model for later launches. Looks, in this order, for:
///
/// 1. Documents/models/<name>.mlmodelc        (compiled; used as it is)
/// 2. Documents/models/<name>.mlpackage       (folder; compiled here)
/// 3. Documents/models/<name>.mlpackage.zip   (single file, ZIP stored or deflated; unpacked, compiled)
///    also <name>.zip and <name>.mlmodel
/// 4. the app bundle: <name>.mlmodelc, <name>.mlpackage.zip (install-probe.sh --bundle-models)
///
/// Compiled models live in Application Support/ProbeModels/compiled/<name>-<key>.mlmodelc,
/// where key is made from the source's file names, sizes and dates: a new push compiles again.
final class ModelStore {
    static let shared = ModelStore()

    struct Prepared {
        let name: String
        let compiledURL: URL
        let source: String        // documents_mlmodelc, documents_mlpackage, documents_zip, bundle_zip, ...
        let sourcePath: String
        let sourceBytes: Int64
        let cacheHit: Bool
        let unpackS: Double
        let compileS: Double

        var json: [String: Any] {
            ["model": name, "source": source, "source_path": sourcePath, "source_bytes": sourceBytes,
             "cache_hit": cacheHit, "unpack_s": unpackS, "compile_s": compileS,
             "compiled_path": compiledURL.path]
        }
    }

    private let lock = NSLock()
    private var prepared: [String: Prepared] = [:]
    private let fm = FileManager.default

    private var compiledRoot: URL { Documents.cacheURL.appendingPathComponent("compiled", isDirectory: true) }
    private var unpackRoot: URL { Documents.cacheURL.appendingPathComponent("unpacked", isDirectory: true) }

    /// Candidate sources in order, with their kind.
    func candidates(_ name: String) -> [(kind: String, url: URL)] {
        let m = Documents.models
        var c: [(kind: String, url: URL)] = [
            ("documents_mlmodelc", m.appendingPathComponent(name + ".mlmodelc")),
            ("documents_mlpackage", m.appendingPathComponent(name + ".mlpackage")),
            ("documents_zip", m.appendingPathComponent(name + ".mlpackage.zip")),
            ("documents_zip", m.appendingPathComponent(name + ".zip")),
            ("documents_mlmodel", m.appendingPathComponent(name + ".mlmodel")),
        ]
        if let u = Bundle.main.url(forResource: name, withExtension: "mlmodelc") { c.append(("bundle_mlmodelc", u)) }
        if let u = Bundle.main.url(forResource: name + ".mlpackage", withExtension: "zip") { c.append(("bundle_zip", u)) }
        if let u = Bundle.main.url(forResource: name, withExtension: "zip") { c.append(("bundle_zip", u)) }
        return c
    }

    /// Finds, unpacks and compiles (or takes from the cache) the named model. Logs
    /// `model_prepare` or `model_prepare_failed`. Memoized for the launch.
    func prepare(_ name: String) throws -> Prepared {
        lock.lock()
        if let p = prepared[name] { lock.unlock(); return p }
        lock.unlock()
        do {
            let p = try prepareUncached(name)
            lock.lock(); prepared[name] = p; lock.unlock()
            ProbeLog.shared.add("model_prepare", p.json)
            return p
        } catch {
            ProbeLog.shared.add("model_prepare_failed", ["model": name, "error": StepRunner.describe(error),
                                                         "looked_in": candidates(name).map { $0.url.path }])
            throw error
        }
    }

    private func prepareUncached(_ name: String) throws -> Prepared {
        guard let found = candidates(name).first(where: { fm.fileExists(atPath: $0.url.path) }) else {
            throw ProbeError("model \(name) not found in Documents/models (as .mlmodelc, .mlpackage, .mlpackage.zip, .zip, .mlmodel) or in the app bundle")
        }
        let kind = found.kind, src = found.url
        let bytes = Self.treeBytes(src)
        if kind.hasSuffix("mlmodelc") {
            return Prepared(name: name, compiledURL: src, source: kind, sourcePath: src.path, sourceBytes: bytes,
                            cacheHit: false, unpackS: 0, compileS: 0)
        }
        try fm.createDirectory(at: compiledRoot, withIntermediateDirectories: true)
        let key = Self.sourceKey(src)
        let dest = compiledRoot.appendingPathComponent("\(name)-\(key).mlmodelc")
        if fm.fileExists(atPath: dest.appendingPathComponent("coremldata.bin").path)
            || fm.fileExists(atPath: dest.appendingPathComponent("model.mil").path) {
            return Prepared(name: name, compiledURL: dest, source: kind, sourcePath: src.path, sourceBytes: bytes,
                            cacheHit: true, unpackS: 0, compileS: 0)
        }
        // Old compiled versions of this model go: they can be large.
        if let old = try? fm.contentsOfDirectory(at: compiledRoot, includingPropertiesForKeys: nil) {
            for u in old where u.lastPathComponent.hasPrefix(name + "-") { try? fm.removeItem(at: u) }
        }
        var modelURL = src
        var unpackS = 0.0
        var staging: URL?
        defer { if let s = staging { try? fm.removeItem(at: s) } }
        if kind.hasSuffix("zip") {
            let t0 = clockNow()
            let folder = unpackRoot.appendingPathComponent(UUID().uuidString, isDirectory: true)
            try fm.createDirectory(at: folder, withIntermediateDirectories: true)
            staging = folder
            let files = try ZipReader.extract(src, to: folder)
            unpackS = clockNow() - t0
            // The archive holds <something>.mlpackage/... or the package's contents directly.
            let tops = Set(files.compactMap { $0.split(separator: "/").first.map(String.init) })
            if let pkg = tops.first(where: { $0.hasSuffix(".mlpackage") }) {
                modelURL = folder.appendingPathComponent(pkg)
            } else if tops.contains("Manifest.json") {
                let pkg = folder.appendingPathComponent(name + ".mlpackage")
                try fm.createDirectory(at: pkg, withIntermediateDirectories: true)
                for t in tops { try fm.moveItem(at: folder.appendingPathComponent(t), to: pkg.appendingPathComponent(t)) }
                modelURL = pkg
            } else if let mlm = tops.first(where: { $0.hasSuffix(".mlmodel") }) {
                modelURL = folder.appendingPathComponent(mlm)
            } else {
                throw ProbeError("archive \(src.lastPathComponent) holds no .mlpackage (top level: \(tops.sorted().joined(separator: ", ")))")
            }
        }
        let t1 = clockNow()
        let packageURL = modelURL
        let tmp = try blocking { try await MLModel.compileModel(at: packageURL) }
        let compileS = clockNow() - t1
        if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
        do { try fm.moveItem(at: tmp, to: dest) } catch { try fm.copyItem(at: tmp, to: dest); try? fm.removeItem(at: tmp) }
        return Prepared(name: name, compiledURL: dest, source: kind, sourcePath: src.path, sourceBytes: bytes,
                        cacheHit: false, unpackS: unpackS, compileS: compileS)
    }

    /// Loads a compiled model on one compute-unit setting.
    func load(_ p: Prepared, units: Units) throws -> (model: MLModel, seconds: Double) {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units.computeUnits
        let t0 = clockNow()
        let m = try MLModel(contentsOf: p.compiledURL, configuration: cfg)
        return (m, clockNow() - t0)
    }

    /// For one model and one setting: first load, second load (after releasing the first),
    /// the compute plan, and the first prediction with `input` (if given). Logs `model_load`
    /// or `model_load_failed` (with the stage that failed) and returns the loaded model.
    func loadReport(_ name: String, units: Units, label: String? = nil, plan: Bool = true,
                    input: ((MLModel) throws -> MLFeatureProvider)? = nil) -> (model: MLModel?, record: [String: Any]) {
        var rec: [String: Any] = ["model": name, "units": units.label]
        if let label { rec["label"] = label }
        var stage = "prepare"
        let mem = MemorySampler.shared.begin()
        do {
            let p = try prepare(name)
            rec["source"] = p.source
            rec["compile_s"] = p.compileS
            rec["cache_hit"] = p.cacheHit
            stage = "first load"
            do {
                // Released at the end of this scope, before the second load.
                let first = try load(p, units: units)
                rec["first_load_s"] = first.seconds
            }
            stage = "second load"
            let second = try load(p, units: units)
            rec["second_load_s"] = second.seconds
            if plan { rec["compute_plan"] = computePlan(p, units: units) }
            if let input {
                stage = "first prediction input"
                let features = try input(second.model)
                stage = "first prediction"
                let t0 = clockNow()
                _ = try second.model.prediction(from: features)
                rec["first_predict_s"] = clockNow() - t0
            }
            rec["memory"] = MemorySampler.shared.end(mem)
            ProbeLog.shared.add("model_load", rec)
            return (second.model, rec)
        } catch {
            rec["stage"] = stage
            rec["error"] = StepRunner.describe(error)
            rec["memory"] = MemorySampler.shared.end(mem)
            ProbeLog.shared.add("model_load_failed", rec)
            return (nil, rec)
        }
    }

    /// Operations per planned device and the estimated cost share per device from
    /// MLComputePlan (iOS 17.4+, macOS 14.4+). `const` operations are counted apart.
    func computePlan(_ p: Prepared, units: Units) -> [String: Any] {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units.computeUnits
        let t0 = clockNow()
        do {
            let plan = try blocking { try await MLComputePlan.load(contentsOf: p.compiledURL, configuration: cfg) }
            var r: [String: Any] = ["load_s": clockNow() - t0]
            switch plan.modelStructure {
            case .program(let program):
                var ops = [String: Int](), cost = [String: Double](), cpuOps = [String: Int]()
                var constOps = 0, total = 0
                func walk(_ block: MLModelStructure.Program.Block) {
                    for op in block.operations {
                        for b in op.blocks { walk(b) }
                        if op.operatorName == "const" { constOps += 1; continue }
                        total += 1
                        let device: String
                        if let use = plan.deviceUsage(for: op) {
                            switch use.preferred {
                            case .cpu: device = "cpu"
                            case .gpu: device = "gpu"
                            case .neuralEngine: device = "ane"
                            @unknown default: device = "other"
                            }
                        } else {
                            device = "none"
                        }
                        ops[device, default: 0] += 1
                        if let c = plan.estimatedCost(of: op) { cost[device, default: 0] += c.weight }
                        if device == "cpu" { cpuOps[op.operatorName, default: 0] += 1 }
                    }
                }
                for name in program.functions.keys.sorted() {
                    if let f = program.functions[name] { walk(f.block) }
                }
                r["structure"] = "program"
                r["functions"] = program.functions.keys.sorted()
                r["ops"] = total
                r["const_ops"] = constOps
                r["ops_by_device"] = ops
                r["cost_by_device"] = cost
                r["cpu_op_types"] = Dictionary(uniqueKeysWithValues:
                    cpuOps.sorted { $0.value > $1.value }.prefix(12).map { ($0.key, $0.value) })
            case .neuralNetwork:
                r["structure"] = "neuralNetwork (per-layer plan not read)"
            case .pipeline:
                r["structure"] = "pipeline (not read)"
            case .unsupported:
                r["structure"] = "unsupported"
            @unknown default:
                r["structure"] = "unknown"
            }
            return r
        } catch {
            return ["error": StepRunner.describe(error), "load_s": clockNow() - t0]
        }
    }

    // MARK: Helpers

    /// Total bytes of a file or a folder tree.
    static func treeBytes(_ url: URL) -> Int64 {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue {
            return ((try? fm.attributesOfItem(atPath: url.path)[.size]) as? NSNumber)?.int64Value ?? 0
        }
        var total: Int64 = 0
        if let e = fm.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey]) {
            for case let f as URL in e {
                total += Int64((try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
            }
        }
        return total
    }

    /// A short key from the names, sizes and modification dates of the source's files.
    static func sourceKey(_ url: URL) -> String {
        var h: UInt64 = 0xcbf29ce484222325
        func mix(_ s: String) { for b in s.utf8 { h = (h ^ UInt64(b)) &* 0x100000001b3 } }
        let fm = FileManager.default
        var isDir: ObjCBool = false
        _ = fm.fileExists(atPath: url.path, isDirectory: &isDir)
        let keys: [URLResourceKey] = [.fileSizeKey, .contentModificationDateKey]
        var files: [URL] = [url]
        if isDir.boolValue, let e = fm.enumerator(at: url, includingPropertiesForKeys: keys) {
            files = e.compactMap { $0 as? URL }.sorted { $0.path < $1.path }
        }
        for f in files {
            let v = try? f.resourceValues(forKeys: Set(keys))
            mix(f.path.replacingOccurrences(of: url.path, with: ""))
            mix("\(v?.fileSize ?? 0)")
            mix("\(v?.contentModificationDate?.timeIntervalSince1970 ?? 0)")
        }
        return String(format: "%016llx", h)
    }
}

// MARK: - Async bridge

private final class AsyncBox<T>: @unchecked Sendable {
    var result: Result<T, Error>?
}

/// Runs an async Core ML call from a plain background thread and waits for it. Never call
/// it on the main thread.
func blocking<T>(_ op: @escaping () async throws -> T) throws -> T {
    let box = AsyncBox<T>()
    let done = DispatchSemaphore(value: 0)
    Task.detached {
        do { box.result = .success(try await op()) } catch { box.result = .failure(error) }
        done.signal()
    }
    done.wait()
    return try box.result!.get()
}

// MARK: - ZIP

/// Unpacks a ZIP file (stored or deflated entries, no Zip64, no encryption) using its
/// central directory. Rejects absolute paths, "..", links. Checks CRC-32.
enum ZipReader {
    private static let crcTable: [UInt32] = (0..<256).map { value in
        var c = UInt32(value)
        for _ in 0..<8 { c = c & 1 == 0 ? c >> 1 : (c >> 1) ^ 0xedb88320 }
        return c
    }

    static func crc32(_ bytes: UnsafeRawBufferPointer) -> UInt32 {
        var c: UInt32 = 0xffffffff
        for b in bytes { c = crcTable[Int((c ^ UInt32(b)) & 255)] ^ (c >> 8) }
        return c ^ 0xffffffff
    }

    /// Returns the relative paths of the files written.
    @discardableResult
    static func extract(_ archive: URL, to folder: URL) throws -> [String] {
        let data = try Data(contentsOf: archive, options: .alwaysMapped)
        let n = data.count
        func u16(_ i: Int) throws -> Int {
            guard i >= 0, i + 2 <= n else { throw ProbeError("ZIP truncated at \(i)") }
            return Int(data[data.startIndex + i]) | Int(data[data.startIndex + i + 1]) << 8
        }
        func u32(_ i: Int) throws -> UInt32 {
            let lo = try u16(i)
            let hi = try u16(i + 2)
            return UInt32(lo) | UInt32(hi) << 16
        }
        // End of central directory: the last 22..65557 bytes.
        var eocd = -1
        var i = n - 22
        while i >= max(0, n - 65_557) {
            if try u32(i) == 0x06054b50 { eocd = i; break }
            i -= 1
        }
        guard eocd >= 0 else { throw ProbeError("\(archive.lastPathComponent) is not a ZIP file (no end record)") }
        let entries = try u16(eocd + 10)
        let cdOffset = Int(try u32(eocd + 16))
        guard cdOffset != 0xffffffff, entries != 0xffff else { throw ProbeError("Zip64 archives are not supported") }
        var p = cdOffset
        var written: [String] = []
        let fm = FileManager.default
        for _ in 0..<entries {
            guard try u32(p) == 0x02014b50 else { throw ProbeError("bad ZIP central directory at \(p)") }
            let flags = try u16(p + 8), method = try u16(p + 10)
            let crc = try u32(p + 16)
            let csize = Int(try u32(p + 20)), usize = Int(try u32(p + 24))
            let nameLen = try u16(p + 28), extraLen = try u16(p + 30), commentLen = try u16(p + 32)
            let attrs = try u32(p + 38)
            let local = Int(try u32(p + 42))
            guard p + 46 + nameLen <= n else { throw ProbeError("ZIP truncated") }
            let nameData = data.subdata(in: (data.startIndex + p + 46)..<(data.startIndex + p + 46 + nameLen))
            guard let name = String(data: nameData, encoding: .utf8) else { throw ProbeError("ZIP entry name is not UTF-8") }
            p += 46 + nameLen + extraLen + commentLen
            if name.hasPrefix("__MACOSX/") || name.hasSuffix("/.DS_Store") || name == ".DS_Store" { continue }
            let parts = name.split(separator: "/", omittingEmptySubsequences: false)
            guard !name.hasPrefix("/"), !name.contains("\\"), !parts.contains(where: { $0 == ".." }) else {
                throw ProbeError("unsafe ZIP entry name: \(name)")
            }
            if name.hasSuffix("/") {
                try fm.createDirectory(at: folder.appendingPathComponent(name), withIntermediateDirectories: true)
                continue
            }
            let type = (attrs >> 16) & 0xf000
            guard type == 0 || type == 0x8000 else { throw ProbeError("ZIP entry is not a plain file: \(name)") }
            guard flags & 1 == 0 else { throw ProbeError("encrypted ZIP entry: \(name)") }
            guard csize != 0xffffffff, usize != 0xffffffff else { throw ProbeError("Zip64 entry: \(name)") }
            guard try u32(local) == 0x04034b50 else { throw ProbeError("bad ZIP local header for \(name)") }
            let localNameLen = try u16(local + 26)
            let localExtraLen = try u16(local + 28)
            let start = local + 30 + localNameLen + localExtraLen
            guard start >= 0, start + csize <= n else { throw ProbeError("ZIP entry out of range: \(name)") }
            let raw = data.subdata(in: (data.startIndex + start)..<(data.startIndex + start + csize))
            let out: Data
            switch method {
            case 0:
                guard csize == usize else { throw ProbeError("stored ZIP entry with two sizes: \(name)") }
                out = raw
            case 8:
                out = try inflate(raw, size: usize, name: name)
            default:
                throw ProbeError("ZIP method \(method) not supported (use stored or deflate): \(name)")
            }
            let check = out.withUnsafeBytes { crc32($0) }
            guard check == crc else { throw ProbeError("ZIP CRC mismatch: \(name)") }
            let url = folder.appendingPathComponent(name)
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try out.write(to: url)
            written.append(name)
        }
        guard !written.isEmpty else { throw ProbeError("ZIP \(archive.lastPathComponent) holds no files") }
        return written
    }

    /// Raw DEFLATE (RFC 1951), which is what COMPRESSION_ZLIB decodes.
    private static func inflate(_ src: Data, size: Int, name: String) throws -> Data {
        if size == 0 { return Data() }
        guard !src.isEmpty else { throw ProbeError("empty deflate data: \(name)") }
        var dst = Data(count: size)
        let got = dst.withUnsafeMutableBytes { d -> Int in
            src.withUnsafeBytes { s -> Int in
                compression_decode_buffer(d.bindMemory(to: UInt8.self).baseAddress!, size,
                                          s.bindMemory(to: UInt8.self).baseAddress!, src.count,
                                          nil, COMPRESSION_ZLIB)
            }
        }
        guard got == size else { throw ProbeError("ZIP inflate gave \(got) of \(size) bytes: \(name)") }
        return dst
    }
}

/// Unpacks every *.zip in Documents/data into a folder of the same name (without .zip), once
/// per archive version; `devicectl device copy to` copies single files, not folders.
enum DataStore {
    static func unpackPending() {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: Documents.data, includingPropertiesForKeys: nil) else { return }
        for zip in items where zip.pathExtension.lowercased() == "zip" {
            let dest = Documents.data.appendingPathComponent(zip.deletingPathExtension().lastPathComponent, isDirectory: true)
            let stamp = dest.appendingPathComponent(".unpacked-" + ModelStore.sourceKey(zip))
            if fm.fileExists(atPath: stamp.path) { continue }
            do {
                try? fm.removeItem(at: dest)
                try fm.createDirectory(at: dest, withIntermediateDirectories: true)
                let t0 = clockNow()
                let files = try ZipReader.extract(zip, to: dest)
                // run-probe.sh zips the folder itself (<name>/...): move its contents up so
                // they land in Documents/data/<name>/, not <name>/<name>/.
                let inner = dest.appendingPathComponent(dest.lastPathComponent, isDirectory: true)
                let top = (try? fm.contentsOfDirectory(atPath: dest.path))?.filter { $0 != ".DS_Store" } ?? []
                if top == [dest.lastPathComponent] {
                    for item in try fm.contentsOfDirectory(atPath: inner.path) {
                        try fm.moveItem(at: inner.appendingPathComponent(item), to: dest.appendingPathComponent(item))
                    }
                    try fm.removeItem(at: inner)
                }
                fm.createFile(atPath: stamp.path, contents: nil)
                ProbeLog.shared.add("data_unpacked", ["archive": zip.lastPathComponent, "files": files.count, "seconds": clockNow() - t0])
            } catch {
                ProbeLog.shared.add("data_unpack_failed", ["archive": zip.lastPathComponent, "error": StepRunner.describe(error)])
            }
        }
    }

    /// A file under Documents/data, or nil.
    static func url(_ relative: String) -> URL? {
        let u = Documents.data.appendingPathComponent(relative)
        return FileManager.default.fileExists(atPath: u.path) ? u : nil
    }
}
