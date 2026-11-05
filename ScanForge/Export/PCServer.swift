import CryptoKit
import Foundation

/// Connection to the ScanForge reconstruction server on the user's PC (reached over Tailscale).
/// Pairing = the link the server prints: https://<pc>.<tailnet>.ts.net:48765/#pair=<code>
struct PCServerConfig: Codable, Equatable {
    var baseURL: URL
    var token: String

    private static let key = "pcServerConfig"

    static func load() -> PCServerConfig? {
        guard let data = UserDefaults.standard.data(forKey: key) else { return nil }
        return try? JSONDecoder().decode(PCServerConfig.self, from: data)
    }

    func save() {
        UserDefaults.standard.set(try? JSONEncoder().encode(self), forKey: Self.key)
    }

    static func clear() {
        UserDefaults.standard.removeObject(forKey: key)
    }

    /// Parses a pairing link (or "URL + code" typed separately).
    static func parse(link: String) -> PCServerConfig? {
        let trimmed = link.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let comps = URLComponents(string: trimmed), let scheme = comps.scheme, let host = comps.host,
              scheme == "https" || scheme == "http",
              let fragment = comps.fragment, fragment.hasPrefix("pair=") else { return nil }
        let token = String(fragment.dropFirst("pair=".count)).removingPercentEncoding ?? ""
        var base = URLComponents()
        base.scheme = scheme
        base.host = host
        base.port = comps.port
        guard !token.isEmpty, let url = base.url else { return nil }
        return PCServerConfig(baseURL: url, token: token)
    }
}

enum PCServerError: LocalizedError {
    case http(Int, String)
    case badResponse

    var errorDescription: String? {
        switch self {
        case .http(let code, let message):
            return code == 401 ? "The PC rejected the pairing code. Paste the pairing link again." : "PC server error \(code): \(message)"
        case .badResponse:
            return "Unexpected answer from the PC server."
        }
    }
}

/// Uploads a capture (the "Export for PC" zip) to the server and starts reconstruction.
/// Same protocol as the web app: file fingerprint, 8 MB chunks each with a SHA-256 the server
/// verifies, resumable by re-registering.
final class PCServerClient {
    let config: PCServerConfig
    private let session: URLSession
    private let chunkSize = 8 * 1024 * 1024

    init(config: PCServerConfig, resourceTimeout: TimeInterval? = nil) {
        self.config = config
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 120
        if let resourceTimeout { cfg.timeoutIntervalForResource = resourceTimeout }
        cfg.waitsForConnectivity = true
        session = URLSession(configuration: cfg)
    }

    func checkConnection() async throws {
        _ = try await json("GET", "/api/me")
    }

    func reserveReference(project: ScanProject) async throws -> (String, Int, String) {
        guard let ref = project.reference else { throw PCServerError.badResponse }
        if let server = ref.serverURL, server != config.baseURL {
            try await verifyReference(project: project)
        }
        let job = try await json("POST", "/api/reference/captures", body: [
            "capture_id": project.id.uuidString.lowercased(), "object_id": ref.objectID.uuidString.lowercased(),
            "label": ref.label])
        guard let id = job["id"] as? String, let identity = job["reference"] as? [String: Any],
              let number = identity["number"] as? Int, let name = job["name"] as? String else {
            throw PCServerError.badResponse
        }
        return (id, number, name)
    }

    /// A changed address is accepted only when the destination already has this exact reservation.
    /// Never recreate a missing capture on an unrelated PC.
    func verifyReference(project: ScanProject) async throws {
        guard let ref = project.reference, let number = ref.number else {
            throw PCServerError.http(409, "Reconnect the original PC to recover this pending reservation.")
        }
        let job = try await json("GET", "/api/jobs/ref-\(project.id.uuidString.lowercased())")
        guard let identity = job["reference"] as? [String: Any],
              identity["capture_id"] as? String == project.id.uuidString.lowercased(),
              identity["object_id"] as? String == ref.objectID.uuidString.lowercased(),
              identity["collection_id"] as? String == "reference-v1",
              identity["number"] as? Int == number, job["quality"] as? String == "max" else {
            throw PCServerError.http(409, "This PC does not hold the original reference reservation.")
        }
        if let fingerprint = ref.upload?.fingerprint {
            guard let files = job["files"] as? [String: [String: Any]],
                  files.values.contains(where: { ($0["fingerprint"] as? String) == fingerprint }) else {
                throw PCServerError.http(409, "The reference source is missing at this PC address.")
            }
        }
    }

    func referenceStatus() async throws -> [PCReferenceRow] {
        let response = try await json("GET", "/api/reference")
        let data = try JSONSerialization.data(withJSONObject: response["captures"] ?? [])
        return try JSONDecoder().decode([PCReferenceRow].self, from: data)
    }

    func abandonReference(captureID: UUID) async throws {
        _ = try await json("POST", "/api/reference/captures/\(captureID.uuidString.lowercased())/abandon")
    }

    /// Returns the job id and the web URL where progress and the result can be viewed.
    /// `inputType` "native" = Object Capture export (reconstructed), "lab" = Sensor Lab recording
    /// (stored and verified on the PC, not reconstructed).
    func send(zip: URL, name: String, prompt: String?, inputType: String = "native",
              progress: @escaping @Sendable (Double) -> Void) async throws -> (String, URL) {
        let job = try await json("POST", "/api/jobs", body: ["name": name, "input_type": inputType,
                                                              "prompt": prompt ?? "", "auto_confirm": false])
        guard let jobID = job["id"] as? String else { throw PCServerError.badResponse }

        let size = try (FileManager.default.attributesOfItem(atPath: zip.path)[.size] as? NSNumber)?.intValue ?? 0
        let fingerprint = try Self.fingerprint(of: zip, size: size)
        let register: [String: Any] = ["name": zip.lastPathComponent, "size": size, "fingerprint": fingerprint]
        var reg = try await json("POST", "/api/jobs/\(jobID)/files", body: register)
        guard let fileID = reg["file_id"] as? String else { throw PCServerError.badResponse }
        var offset = (reg["received"] as? Int) ?? 0

        let handle = try FileHandle(forReadingFrom: zip)
        defer { try? handle.close() }
        while offset < size {
            try Task.checkCancellation()
            try handle.seek(toOffset: UInt64(offset))
            let chunk = handle.readData(ofLength: min(chunkSize, size - offset))
            let digest = SHA256.hash(data: chunk).map { String(format: "%02x", $0) }.joined()
            var attempt = 0
            while true {
                do {
                    let res = try await raw("PUT", "/api/jobs/\(jobID)/files/\(fileID)?offset=\(offset)", body: chunk,
                                            headers: ["X-Chunk-SHA256": digest, "Content-Type": "application/octet-stream"])
                    offset = (res["received"] as? Int) ?? offset + chunk.count
                    break
                } catch PCServerError.http(409, _) {
                    reg = try await json("POST", "/api/jobs/\(jobID)/files", body: register)
                    offset = (reg["received"] as? Int) ?? offset
                    break
                } catch {
                    attempt += 1
                    if attempt > 6 { throw error }
                    try await Task.sleep(for: .seconds(pow(2.0, Double(attempt))))
                }
            }
            progress(Double(offset) / Double(max(size, 1)))
        }
        _ = try await json("POST", "/api/jobs/\(jobID)/files/\(fileID)/complete")
        _ = try await json("POST", "/api/jobs/\(jobID)/start")
        var web = URLComponents(url: config.baseURL, resolvingAgainstBaseURL: false)!
        // Pairs Safari too (it has its own cookie jar), then opens the job page.
        web.fragment = "pair=\(config.token)&next=/job/\(jobID)"
        return (jobID, web.url ?? config.baseURL)
    }

    /// Foreground handheld upload. The awaited throwing callback durably saves identity
    /// before any bytes are sent. Re-registration is authoritative for the received offset.
    func sendHandheld(zip: URL, name: String, prompt: String?, resume: HandheldUploadState,
                      reference: ReferenceInfo? = nil,
                      persist: @escaping @MainActor (HandheldUploadState) throws -> Void) async throws -> (String, URL) {
        let attributes = try FileManager.default.attributesOfItem(atPath: zip.path)
        let size = (attributes[.size] as? NSNumber)?.intValue ?? 0
        guard size > 0 else { throw PCServerError.badResponse }
        let fingerprint = try Self.fingerprint(of: zip, size: size)
        var state = resume
        let referenceSHA: String?
        if reference != nil { referenceSHA = try await PCExporter.archiveDigest(zip) }
        else { referenceSHA = nil }
        if reference != nil {
            guard state.jobID != nil, state.serverURL == config.baseURL,
                  state.fingerprint == nil || state.fingerprint == fingerprint else {
                throw PCServerError.http(409, "Reference upload identity changed; reconnect its original PC and keep the original archive.")
            }
        }
        // Never use an old server file ID for different bytes.
        if state.fingerprint != nil && state.fingerprint != fingerprint { state = HandheldUploadState() }
        if let server = state.serverURL, server != config.baseURL { state = HandheldUploadState() }
        state.serverURL = config.baseURL
        state.fingerprint = fingerprint
        state.size = Int64(size)
        state.archiveSHA256 = referenceSHA
        if state.jobID == nil {
            let job = try await json("POST", "/api/jobs", body: ["name": name, "input_type": "handheld",
                                                                 "prompt": prompt ?? "", "auto_confirm": false])
            guard let id = job["id"] as? String else { throw PCServerError.badResponse }
            state.jobID = id
            try await persist(state)
        }
        guard let jobID = state.jobID else { throw PCServerError.badResponse }
        guard let resultURL = URL(string: "/job/\(jobID)", relativeTo: config.baseURL)?.absoluteURL else { throw PCServerError.badResponse }
        // /start may have succeeded before the app lost its response. The server no longer
        // accepts registration after that; recover the existing job instead of duplicating it.
        let job = try await json("GET", "/api/jobs/\(jobID)")
        if let status = job["status"] as? String, status != "uploading" {
            if reference != nil, let files = job["files"] as? [String: [String: Any]],
               files.values.contains(where: { ($0["fingerprint"] as? String) == fingerprint &&
                   ($0["size"] as? Int) == size && ($0["complete"] as? Bool) == true }) {
                guard files.values.contains(where: { ($0["sha256"] as? String) == referenceSHA }) else {
                    throw PCServerError.http(409, "PC archive checksum does not match the retained local source.")
                }
                try await persist(state)
                return (jobID, resultURL)
            }
            if reference == nil && state.fileID != nil && state.bytesSent == state.size {
                return (jobID, resultURL)
            }
            throw PCServerError.http(409, "This upload's job is no longer accepting files. Open the PC job to inspect it.")
        }
        let registration: [String: Any] = ["name": zip.lastPathComponent, "size": size, "fingerprint": fingerprint]
        let reg = try await json("POST", "/api/jobs/\(jobID)/files", body: registration)
        guard let fileID = reg["file_id"] as? String, let received = reg["received"] as? Int,
              received >= 0, received <= size else { throw PCServerError.badResponse }
        state.fileID = fileID
        state.bytesSent = Int64(received)
        try await persist(state) // MUST finish before the first PUT (including after relaunch).
        let handle = try FileHandle(forReadingFrom: zip)
        defer { try? handle.close() }
        var offset = received
        var retries = 0
        while offset < size {
            try Task.checkCancellation()
            try handle.seek(toOffset: UInt64(offset))
            let chunk = try handle.read(upToCount: min(chunkSize, size - offset)) ?? Data()
            guard !chunk.isEmpty else { throw PCServerError.badResponse }
            let digest = SHA256.hash(data: chunk).map { String(format: "%02x", $0) }.joined()
            do {
                let response = try await raw("PUT", "/api/jobs/\(jobID)/files/\(fileID)?offset=\(offset)", body: chunk,
                                             headers: ["X-Chunk-SHA256": digest, "Content-Type": "application/octet-stream"])
                guard let next = response["received"] as? Int, next > offset, next <= size else { throw PCServerError.badResponse }
                offset = next
                retries = 0
            } catch {
                try Task.checkCancellation()
                retries += 1
                guard retries <= 6 else { throw error }
                try await Task.sleep(nanoseconds: UInt64(min(16, pow(2.0, Double(retries))) * 1_000_000_000))
                // A request can reach the PC even when its response is lost. Ask before retrying.
                let reg = try await json("POST", "/api/jobs/\(jobID)/files", body: registration)
                guard reg["file_id"] as? String == fileID, let next = reg["received"] as? Int,
                      next >= 0, next <= size else { throw PCServerError.badResponse }
                offset = next
            }
            state.bytesSent = Int64(offset)
            try await persist(state)
        }
        try Task.checkCancellation()
        _ = try await json("POST", "/api/jobs/\(jobID)/files/\(fileID)/complete")
        if reference != nil {
            let verified = try await json("GET", "/api/jobs/\(jobID)")
            guard let files = verified["files"] as? [String: [String: Any]],
                  let sha = files[fileID]?["sha256"] as? String,
                  sha == referenceSHA else {
                throw PCServerError.http(409, "PC archive checksum does not match. Keep the local source and inspect this capture.")
            }
        }
        try Task.checkCancellation()
        _ = try await json("POST", "/api/jobs/\(jobID)/start")
        return (jobID, resultURL) // Persist a plain result URL, never the pairing secret.
    }

    /// Safari has its own cookie jar. Add pairing only at open time, for this PC's origin.
    func pairedResultURL(_ result: URL) -> URL {
        guard result.host == config.baseURL.host, result.port == config.baseURL.port,
              result.scheme == config.baseURL.scheme,
              var components = URLComponents(url: config.baseURL, resolvingAgainstBaseURL: false) else { return result }
        components.fragment = "pair=\(config.token)&next=\(result.path)"
        return components.url ?? result
    }

    // MARK: - HTTP

    private func json(_ method: String, _ path: String, body: [String: Any]? = nil) async throws -> [String: Any] {
        let data = try body.map { try JSONSerialization.data(withJSONObject: $0) }
        return try await raw(method, path, body: data, headers: ["Content-Type": "application/json"])
    }

    private func raw(_ method: String, _ path: String, body: Data?, headers: [String: String]) async throws -> [String: Any] {
        guard let url = URL(string: path, relativeTo: config.baseURL) else { throw PCServerError.badResponse }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.httpBody = body
        request.setValue("Bearer \(config.token)", forHTTPHeaderField: "Authorization")
        for (k, v) in headers { request.setValue(v, forHTTPHeaderField: k) }
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else { throw PCServerError.badResponse }
        let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        guard (200..<300).contains(http.statusCode) else {
            throw PCServerError.http(http.statusCode, (object["detail"] as? String) ?? HTTPURLResponse.localizedString(forStatusCode: http.statusCode))
        }
        return object
    }

    /// SHA-256 of the first and last MiB plus the size (matches the web app's scheme).
    static func fingerprint(of url: URL, size: Int) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let mib = 1 << 20
        var data = handle.readData(ofLength: mib)
        try handle.seek(toOffset: UInt64(max(0, size - mib)))
        data.append(handle.readData(ofLength: mib))
        data.append(Data("|\(size)".utf8))
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

struct PCReferenceRow: Decodable, Identifiable {
    var id: String
    var number: Int
    var name: String
    var status: String
    var stage_text: String?
    var progress: Double
    var error: String?
    var warnings: [String]
    var source_sha256: String?
}
