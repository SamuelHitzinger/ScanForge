import CryptoKit
import Foundation

/// Connection to the ScanForge preparation server on the user's PC (reached over Tailscale).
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

/// Uploads a handheld recording archive and starts v2 observation preparation.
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

    func sendHandheld(zip: URL, name: String, prompt: String?, resume: HandheldUploadState,
                      persist: @escaping @MainActor (HandheldUploadState) throws -> Void) async throws -> (String, URL) {
        let attributes = try FileManager.default.attributesOfItem(atPath: zip.path)
        let size = (attributes[.size] as? NSNumber)?.intValue ?? 0
        guard size > 0 else { throw PCServerError.badResponse }
        let fingerprint = try Self.fingerprint(of: zip, size: size)
        var state = resume
        // Never use an old server file ID for different bytes.
        if state.fingerprint != nil && state.fingerprint != fingerprint { state = HandheldUploadState() }
        if let server = state.serverURL, server != config.baseURL { state = HandheldUploadState() }
        state.serverURL = config.baseURL
        state.fingerprint = fingerprint
        state.size = Int64(size)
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
        if job["read_only"] as? Bool == true {
            throw PCServerError.http(409, "This saved job is read-only. Use Prepare as a new v2 job; the old result is retained.")
        }
        if let status = job["status"] as? String, status != "uploading" {
            if state.fileID != nil && state.bytesSent == state.size {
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
