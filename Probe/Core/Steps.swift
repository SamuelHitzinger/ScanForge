import Foundation

/// Why a run must end early. Set from any thread (Stop button, app leaving the foreground,
/// a failed command buffer, a step's time limit); the first reason is kept. Read by loops.
final class StopToken: @unchecked Sendable {
    private let lock = NSLock()
    private var value: String?

    var reason: String? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    var isSet: Bool { reason != nil }

    func set(_ why: String) {
        lock.lock()
        if value == nil { value = why }
        lock.unlock()
    }

    func clear() {
        lock.lock()
        value = nil
        lock.unlock()
    }
}

/// One step given at launch. Syntax (Probe/README.md):
///
///     steps    = step ("," step)*
///     step     = name (":" key "=" value)*        e.g.  edgetam:units=gpu+all:iters=50
///     value    = text without "," or ":"; lists are joined with "+"   (units=gpu+all+ane)
///
/// A bare `key` without `=` means `key=1`. The name is lower-cased, keys too, values are kept
/// as given (model names are case-sensitive). Every step takes `limit=<seconds>` to override
/// its time limit.
struct StepSpec {
    let raw: String
    let name: String
    let args: [String: String]

    static func parse(_ text: String) -> [StepSpec] {
        text.split(separator: ",").compactMap { part -> StepSpec? in
            let raw = part.trimmingCharacters(in: .whitespaces)
            guard !raw.isEmpty else { return nil }
            let pieces = raw.split(separator: ":", omittingEmptySubsequences: true).map {
                $0.trimmingCharacters(in: .whitespaces)
            }
            guard let first = pieces.first, !first.isEmpty else { return nil }
            var args: [String: String] = [:]
            for p in pieces.dropFirst() where !p.isEmpty {
                if let eq = p.firstIndex(of: "=") {
                    args[p[..<eq].lowercased()] = String(p[p.index(after: eq)...])
                } else {
                    args[p.lowercased()] = "1"
                }
            }
            return StepSpec(raw: raw, name: first.lowercased(), args: args)
        }
    }

    func string(_ key: String) -> String? { args[key] }
    func string(_ key: String, _ def: String) -> String { args[key] ?? def }
    func int(_ key: String, _ def: Int) -> Int { args[key].flatMap { Int($0) } ?? def }
    func double(_ key: String, _ def: Double) -> Double { args[key].flatMap { Double($0) } ?? def }
    func flag(_ key: String, _ def: Bool) -> Bool {
        guard let v = args[key]?.lowercased() else { return def }
        return !(v == "0" || v == "no" || v == "false" || v == "off")
    }
    func list(_ key: String, _ def: [String]) -> [String] {
        guard let v = args[key] else { return def }
        return v.split(separator: "+").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }
}

/// What a step reports when it returns. `failures` counts parts of the step that failed and
/// were skipped (a model that did not load on one setting): the step then ends "partial".
struct StepResult {
    var message: String
    var failures = 0
    var fields: [String: Any] = [:]
}

struct ProbeError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

/// Handed to a running step.
final class StepContext {
    let spec: StepSpec
    let index: Int
    let stop: StopToken
    let limitS: Double
    let startT = clockNow()
    let status: (String) -> Void
    let live: (String) -> Void

    init(spec: StepSpec, index: Int, stop: StopToken, limitS: Double,
         status: @escaping (String) -> Void, live: @escaping (String) -> Void) {
        self.spec = spec
        self.index = index
        self.stop = stop
        self.limitS = limitS
        self.status = status
        self.live = live
    }

    var elapsed: Double { clockNow() - startT }
    var stopped: Bool { stop.isSet }

    /// Result files of this run: Documents/out/<run id>/<name>.
    func outFile(_ name: String) -> URL {
        try? FileManager.default.createDirectory(at: Documents.out, withIntermediateDirectories: true)
        return Documents.out.appendingPathComponent(name)
    }

    func writeJSON(_ obj: Any, to name: String) {
        let clean = ProbeLog.clean(obj)
        guard JSONSerialization.isValidJSONObject(clean),
              let data = try? JSONSerialization.data(withJSONObject: clean, options: [.prettyPrinted, .sortedKeys])
        else {
            ProbeLog.shared.add("out_file_failed", ["file": name, "error": "not valid JSON"])
            return
        }
        do {
            try data.write(to: outFile(name), options: .atomic)
            ProbeLog.shared.add("out_file", ["file": "out/\(ProbeLog.shared.runID)/\(name)", "bytes": data.count])
        } catch {
            ProbeLog.shared.add("out_file_failed", ["file": name, "error": "\(error)"])
        }
    }
}

struct StepDef {
    let name: String
    /// Default time limit in seconds for this spec (`limit=` overrides it).
    let limit: (StepSpec) -> Double
    let run: (StepContext) throws -> StepResult
}

private final class ResultBox: @unchecked Sendable {
    private let lock = NSLock()
    private var _result: Result<StepResult, Error>?
    private var _timeLimited = false

    var result: Result<StepResult, Error>? {
        lock.lock(); defer { lock.unlock() }
        return _result
    }

    func finish(_ r: Result<StepResult, Error>) {
        lock.lock(); _result = r; lock.unlock()
    }

    /// Called at the time limit: true if the step was still running then.
    func markTimeLimited() -> Bool {
        lock.lock(); defer { lock.unlock() }
        if _result == nil { _timeLimited = true }
        return _timeLimited
    }

    var timeLimited: Bool {
        lock.lock(); defer { lock.unlock() }
        return _timeLimited
    }
}

/// Runs launch steps one after the other. Every step logs `autorun_step`, its own events and
/// `autorun_step_end` with a status; a thrown error becomes a status, not a crash. Each step
/// has a time limit: at the limit its stop token is set (loops end and the step is marked
/// "time_limit"); if it has still not returned `graceS` later, the runner gives up on it
/// ("abandoned"), goes on with the next step and marks every later step NOT VALID, because
/// the abandoned work may still be running beside it.
final class StepRunner {
    static let graceS = 60.0

    private var defs: [String: StepDef] = [:]
    let stop: StopToken
    var status: (String) -> Void = { _ in }
    var live: (String) -> Void = { _ in }
    var willRun: (StepSpec, Int, Int) -> Void = { _, _, _ in }
    var didRun: (StepSpec, [String: Any]) -> Void = { _, _ in }

    private let lock = NSLock()
    private var invalidReasons: [String] = []
    private var abandonedEarlier = false

    init(defs: [StepDef], stop: StopToken) {
        self.stop = stop
        for d in defs { self.defs[d.name] = d }
    }

    var names: [String] { defs.keys.sorted() }

    /// Marks the running step NOT VALID (for example: the app left the foreground) and stops it.
    func invalidate(_ reason: String) {
        lock.lock()
        if !invalidReasons.contains(reason) { invalidReasons.append(reason) }
        lock.unlock()
        stop.set(reason)
    }

    /// Runs the steps on the calling thread (blocks until all have ended). Returns the
    /// `autorun_step_end` records.
    @discardableResult
    func run(_ specs: [StepSpec]) -> [[String: Any]] {
        Documents.makeFolders()
        MemorySampler.shared.start()
        let log = ProbeLog.shared
        var ends: [[String: Any]] = []
        for (i, spec) in specs.enumerated() {
            stop.clear()
            lock.lock()
            invalidReasons = abandonedEarlier ? ["an earlier step was abandoned and may still be running"] : []
            lock.unlock()
            let def = defs[spec.name]
            let limit = spec.double("limit", def?.limit(spec) ?? 10)
            log.setStep(i, spec.raw)
            log.add("autorun_step", ["step": spec.raw, "name": spec.name, "args": spec.args, "index": i,
                                     "count": specs.count, "limit_s": limit])
            log.save()
            willRun(spec, i, specs.count)
            status("Step \(i + 1)/\(specs.count): \(spec.raw)")

            let mem = MemorySampler.shared.begin()
            let t0 = clockNow()
            let box = ResultBox()
            var abandoned = false
            if let def {
                let ctx = StepContext(spec: spec, index: i, stop: stop, limitS: limit, status: status, live: live)
                let done = DispatchSemaphore(value: 0)
                DispatchQueue.global(qos: .userInitiated).async {
                    do {
                        let r = try autoreleasepool { try def.run(ctx) }
                        box.finish(.success(r))
                    } catch {
                        box.finish(.failure(error))
                    }
                    done.signal()
                }
                let stopToken = stop
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + limit) {
                    if box.markTimeLimited() {
                        stopToken.set("time limit of \(Int(limit)) s reached")
                        log.add("step_time_limit", ["step": spec.raw, "limit_s": limit])
                    }
                }
                if done.wait(timeout: .now() + limit + Self.graceS) == .timedOut {
                    abandoned = true
                    abandonedEarlier = true
                }
            } else {
                box.finish(.failure(ProbeError("unknown step '\(spec.name)'; known: \(names.joined(separator: ", "))")))
            }
            let seconds = clockNow() - t0
            let memory = MemorySampler.shared.end(mem)

            var statusText: String
            var message: String
            var failures = 0
            var extra: [String: Any] = [:]
            if abandoned {
                statusText = "abandoned"
                message = "did not end within \(Int(Self.graceS)) s after its time limit of \(Int(limit)) s; left running"
            } else {
                switch box.result {
                case .success(let r)?:
                    message = r.message
                    failures = r.failures
                    extra = r.fields
                    if box.timeLimited { statusText = "time_limit" }
                    else if stop.isSet { statusText = "stopped" }
                    else if r.failures > 0 { statusText = "partial" }
                    else { statusText = "ok" }
                case .failure(let e)?:
                    statusText = def == nil ? "unknown_step" : (box.timeLimited ? "time_limit" : "error")
                    message = "error: \(Self.describe(e))"
                case nil:
                    statusText = "error"
                    message = "no result"
                }
            }
            lock.lock()
            let invalid = invalidReasons
            lock.unlock()
            let valid = statusText == "ok" && invalid.isEmpty
            var outcome = message
            if !valid && !outcome.contains("NOT VALID") {
                let why = invalid.first ?? stop.reason ?? statusText
                outcome += " | NOT VALID (\(why))"
            }
            var end: [String: Any] = ["step": spec.raw, "name": spec.name, "index": i, "outcome": outcome,
                                      "status": statusText, "valid": valid, "invalid_reasons": invalid,
                                      "stop_reason": stop.reason ?? NSNull(), "failures": failures,
                                      "seconds": seconds, "limit_s": limit, "memory": memory]
            for (k, v) in extra where end[k] == nil { end[k] = v }
            log.add("autorun_step_end", end)
            log.setStep(nil, nil)
            log.save()
            ends.append(end)
            didRun(spec, end)
            // A short pause between steps, as before (lets a GPU queue drain, the log settle).
            if i < specs.count - 1 { Thread.sleep(forTimeInterval: 2) }
        }
        let validCount = ends.filter { ($0["valid"] as? Bool) == true }.count
        log.add("autorun_done", ["steps": ends.count, "valid_steps": validCount,
                                 "statuses": ends.map { "\($0["name"] ?? "?"): \($0["status"] ?? "?")" }])
        log.save()
        return ends
    }

    static func describe(_ e: Error) -> String {
        let ns = e as NSError
        var s = e.localizedDescription
        if ns.domain != NSCocoaErrorDomain || ns.code != 0 { s += " [\(ns.domain) \(ns.code)]" }
        if let u = ns.userInfo[NSUnderlyingErrorKey] as? NSError { s += " (underlying: \(u.localizedDescription))" }
        return s
    }
}

/// Steps that both the app and the command-line dry run know.
enum CommonSteps {
    static func defs() -> [StepDef] {
        [
            StepDef(name: "idle", limit: { _ in 10 }) { _ in StepResult(message: "idle") },
            // sleep:s=<seconds>: waits, e.g. to let the phone cool between steps.
            StepDef(name: "sleep", limit: { $0.double("s", 60) + 10 }) { ctx in
                let s = ctx.spec.double("s", 60)
                while ctx.elapsed < s && !ctx.stopped {
                    ctx.live("sleep: \(fmt(s - ctx.elapsed, 0)) s left, thermal \(thermalName(ProcessInfo.processInfo.thermalState))")
                    Thread.sleep(forTimeInterval: 0.5)
                }
                return StepResult(message: "slept \(fmt(ctx.elapsed, 0)) s", fields: ["thermal": thermalName(ProcessInfo.processInfo.thermalState)])
            },
            // fail: throws at once; checks that an error is logged and the next step still runs.
            StepDef(name: "fail", limit: { _ in 10 }) { _ in throw ProbeError("deliberate failure (step 'fail')") },
            ModelsStep.def(),
            ReplayStep.def(),
            EdgeTAMBench.def(),
        ]
    }
}
