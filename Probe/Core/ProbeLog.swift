import Foundation

/// All measurements of one app launch, written as JSON to Documents (visible in the Files app).
/// Shared by the iOS app and the macOS command-line dry run (Probe/CLI): no UIKit here.
final class ProbeLog {
    static let shared = ProbeLog()

    let url: URL
    /// Written into every event, so that logs of one run can be told apart. Given at launch
    /// (`-runid <id>` or PROBE_RUNID) or made up from the time.
    let runID: String
    private let lock = NSLock()
    private var events: [[String: Any]] = []
    private let startUptime = ProcessInfo.processInfo.systemUptime
    /// Seconds since this log was made (the app's launch).
    var sinceLaunch: Double { ProcessInfo.processInfo.systemUptime - startUptime }
    private let iso = ISO8601DateFormatter()
    /// The step running now (StepRunner); written into every event while it is set.
    private var step: (index: Int, name: String)?

    private init() {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        f.locale = Locale(identifier: "en_US_POSIX")
        let stamp = f.string(from: Date())
        let given = UserDefaults.standard.string(forKey: "runid") ?? ProcessInfo.processInfo.environment["PROBE_RUNID"]
        var givenOK = false
        if let g = given?.trimmingCharacters(in: .whitespaces), !g.isEmpty, g.count <= 80,
           g.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }) {
            runID = g
            givenOK = true
        } else {
            runID = stamp + "-" + String(format: "%04x", UInt16.random(in: 0...UInt16.max))
        }
        let bundle = Bundle.main.bundleIdentifier ?? ""
        let tag = bundle.isEmpty ? "probe-cli" : (bundle.hasSuffix(".big") ? "probe-big" : "probe")
        // With a run id from the Mac the file name is known in advance (<tag>-<run id>.json), so
        // scripts/run-probe.sh can copy just this file while it waits.
        url = Documents.url.appendingPathComponent(givenOK ? "\(tag)-\(runID).json" : "\(tag)-\(stamp).json")
    }

    func setStep(_ index: Int?, _ name: String?) {
        lock.lock()
        if let index, let name { step = (index, name) } else { step = nil }
        lock.unlock()
    }

    func add(_ event: String, _ fields: [String: Any] = [:]) {
        var e = fields.mapValues(Self.clean)
        e["event"] = event
        e["time"] = iso.string(from: Date())
        e["t_s"] = ProcessInfo.processInfo.systemUptime - startUptime
        e["run_id"] = runID
        lock.lock()
        if let s = step, e["step_index"] == nil {
            e["step_index"] = s.index
            e["step_name"] = s.name
        }
        events.append(e)
        lock.unlock()
        if Documents.echo { print("[\(event)] " + Self.brief(fields)) }
    }

    func save() {
        lock.lock()
        let obj: [String: Any] = [
            "bundle_id": Bundle.main.bundleIdentifier ?? "",
            "run_id": runID,
            "events": events,
        ]
        lock.unlock()
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys])
        else { return }
        try? data.write(to: url, options: .atomic)
    }

    /// JSONSerialization refuses NaN and infinity; replace them with null.
    static func clean(_ v: Any) -> Any {
        if let d = v as? Double { return d.isFinite ? d : NSNull() }
        if let f = v as? Float { return f.isFinite ? Double(f) : NSNull() }
        if let a = v as? [Any] { return a.map(clean) }
        if let m = v as? [String: Any] { return m.mapValues(clean) }
        return v
    }

    /// One line for the command-line dry run's console.
    private static func brief(_ fields: [String: Any]) -> String {
        fields.keys.sorted().map { k -> String in
            let v = fields[k]!
            if let d = v as? Double { return "\(k)=\(fmt(d, 3))" }
            if v is [Any] || v is [String: Any] { return "\(k)={...}" }
            let s = "\(v)"
            return "\(k)=\(s.count > 120 ? String(s.prefix(120)) + "..." : s)"
        }.joined(separator: " ")
    }
}

enum Documents {
    /// The app's Documents folder; the command-line dry run sets PROBE_DOCUMENTS instead.
    static var url: URL {
        if let p = ProcessInfo.processInfo.environment["PROBE_DOCUMENTS"], !p.isEmpty {
            return URL(fileURLWithPath: p, isDirectory: true)
        }
        return FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    /// Where compiled models are kept between launches (not in Documents, so a pull of
    /// Documents does not copy them back to the Mac).
    static var cacheURL: URL {
        if let p = ProcessInfo.processInfo.environment["PROBE_CACHE"], !p.isEmpty {
            return URL(fileURLWithPath: p, isDirectory: true)
        }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("ProbeModels", isDirectory: true)
    }

    static var models: URL { url.appendingPathComponent("models", isDirectory: true) }
    static var data: URL { url.appendingPathComponent("data", isDirectory: true) }
    /// Result files of one run: Documents/out/<run id>/.
    static var out: URL { url.appendingPathComponent("out", isDirectory: true).appendingPathComponent(ProbeLog.shared.runID, isDirectory: true) }

    /// Print every event to stdout (the command-line dry run).
    static var echo = false

    static func makeFolders() {
        for u in [models, data, out, cacheURL] {
            try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        }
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

/// Monotonic seconds (mach absolute time), for timing.
@inline(__always) func clockNow() -> Double {
    Double(DispatchTime.now().uptimeNanoseconds) / 1e9
}
