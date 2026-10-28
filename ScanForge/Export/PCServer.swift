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

    init(config: PCServerConfig) {
        self.config = config
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 120
        cfg.waitsForConnectivity = true
        session = URLSession(configuration: cfg)
    }

    func checkConnection() async throws {
        _ = try await json("GET", "/api/me")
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
