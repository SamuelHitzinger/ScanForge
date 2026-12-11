import Foundation

/// All measurements of one app launch, written as JSON to Documents (visible in the Files app).
final class ProbeLog {
    static let shared = ProbeLog()

    let url: URL
    private let lock = NSLock()
    private var events: [[String: Any]] = []
    private let startUptime = ProcessInfo.processInfo.systemUptime
    private let iso = ISO8601DateFormatter()

    private init() {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        f.locale = Locale(identifier: "en_US_POSIX")
        let tag = (Bundle.main.bundleIdentifier ?? "probe").hasSuffix(".big") ? "probe-big" : "probe"
        url = Documents.url.appendingPathComponent("\(tag)-\(f.string(from: Date())).json")
    }

    func add(_ event: String, _ fields: [String: Any] = [:]) {
        var e = fields.mapValues(Self.clean)
        e["event"] = event
        e["time"] = iso.string(from: Date())
        e["t_s"] = ProcessInfo.processInfo.systemUptime - startUptime
        lock.lock()
        events.append(e)
        lock.unlock()
    }

    func save() {
        lock.lock()
        let obj: [String: Any] = [
            "bundle_id": Bundle.main.bundleIdentifier ?? "",
            "events": events,
        ]
        lock.unlock()
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys])
        else { return }
        try? data.write(to: url, options: .atomic)
    }

    /// JSONSerialization refuses NaN and infinity; replace them with null.
    private static func clean(_ v: Any) -> Any {
        if let d = v as? Double { return d.isFinite ? d : NSNull() }
        if let f = v as? Float { return f.isFinite ? Double(f) : NSNull() }
        if let a = v as? [Any] { return a.map(clean) }
        if let m = v as? [String: Any] { return m.mapValues(clean) }
        return v
    }
}

enum Documents {
    static var url: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }
}

func fmt(_ v: Double, _ digits: Int = 1) -> String {
    v.isFinite ? String(format: "%.\(digits)f", v) : "-"
}

func thermalName(_ s: ProcessInfo.ThermalState) -> String {
    switch s {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown(\(s.rawValue))"
    }
}
