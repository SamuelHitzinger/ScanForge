import SwiftUI
import UIKit

@main
struct ProbeApp: App {
    @StateObject private var model = ProbeModel()

    var body: some Scene {
        WindowGroup {
            ContentView().environmentObject(model)
        }
    }
}

struct BurstLine {
    var label: String
    var gpuRate: Double
    var wallRate: Double
    var errors = 0
    var invalid: String?
}

struct ProbeSummary {
    var physicalMB = 0.0
    var limitEstimateMB = Double.nan
    var testedMaxMB: Double?
    var peakFootprintMB: Double?
    var memWarnings = 0
    var bursts: [BurstLine] = []
    var samplingGTaps: Double?
    /// Plan's matching estimate per reference view: object pixels x 8 hypotheses x 5 sources x
    /// 4 iterations (docs/IPHONE-PIPELINE-PLAN.md 5.5; 8 candidates per pixel per iteration is
    /// an assumption, checkerboard-style).
    var evalsPerView = Double.nan
    var rounds: [RunResult] = []
    var worstThermal = ProcessInfo.ThermalState.nominal

    var lines: [String] {
        var l: [String] = []
        l.append("Memory: physical \(fmt(physicalMB, 0)) MB, limit estimate \(fmt(limitEstimateMB, 0)) MB")
        if let t = testedMaxMB {
            l.append("Tested: allocated \(fmt(t, 0)) MB, peak footprint \(fmt(peakFootprintMB ?? .nan, 0)) MB, warnings \(memWarnings)")
        }
        for b in bursts {
            var s = "\(b.label): \(fmt(b.gpuRate / 1e6, 0)) M eval/s GPU, \(fmt(b.wallRate / 1e6, 0)) wall"
            if b.errors > 0 { s += ", \(b.errors) FAILED buffers" }
            if let why = b.invalid { s += " NOT VALID (\(why))" }
            l.append(s)
        }
        if let s = samplingGTaps { l.append("Pure sampling: \(fmt(s, 2)) G bilinear taps/s GPU") }
        for (i, r) in rounds.enumerated() {
            var s = "Sustained \(i + 1): first30 \(fmt(r.first30Wall / 1e6, 0)), last30 \(fmt(r.last30Wall / 1e6, 0)), min window \(fmt(r.minWindowWall / 1e6, 0)) M/s wall; GPU \(fmt(r.first30Gpu / 1e6, 0))->\(fmt(r.last30Gpu / 1e6, 0)); \(thermalName(r.worstThermal))"
            if r.errors > 0 { s += ", \(r.errors) FAILED buffers" }
            if let why = r.stopReason { s += " NOT VALID (\(why))" }
            l.append(s)
        }
        if evalsPerView.isFinite,
           let b = bursts.last(where: { $0.label == "H=8 36 taps" && $0.invalid == nil && $0.errors == 0 }) {
            var s = "Per view (\(fmt(evalsPerView / 1e6, 0)) M evals = 8 hyp x 5 src x 4 iter): burst \(fmt(evalsPerView / b.wallRate, 2)) s"
            let worst = rounds.filter { $0.stopReason == nil && $0.errors == 0 }.map { $0.minWindowWall }.filter { $0.isFinite }.min()
            if let w = worst { s += ", sustained worst \(fmt(evalsPerView / w, 2)) s" }
            l.append(s)
        }
        l.append("Worst thermal state: \(thermalName(worstThermal))")
        return l
    }
}

/// State and actions of the one screen. Work runs on a background thread; every published
/// change is made on the main thread.
final class ProbeModel: ObservableObject {
    @Published var infoLines: [String] = []
    @Published var previousRun: String?
    @Published var status = "Ready"
    @Published var live = ""
    @Published var busy = false
    @Published var summary = ProbeSummary()

    private let memTest = MemoryTest()
    private let stopToken = StopToken()
    private var gpu: GPUProbe?
    private var observers: [NSObjectProtocol] = []
    private let work = DispatchQueue(label: "probe.work", qos: .userInitiated)

    init() {
        let log = ProbeLog.shared
        let avail = Double(Mem.available()) / Mem.mb
        let fp = Double(Mem.footprint()) / Mem.mb
        let phys = Double(ProcessInfo.processInfo.physicalMemory) / Mem.mb
        let model = Mem.modelIdentifier()
        let os = Mem.osVersion()
        let bundle = Bundle.main.bundleIdentifier ?? "?"
        summary.physicalMB = phys
        summary.limitEstimateMB = avail + fp
        summary.worstThermal = ProcessInfo.processInfo.thermalState
        infoLines = [
            "\(bundle)",
            "Device \(model), iOS \(os), physical \(fmt(phys, 0)) MB",
            "Available \(fmt(avail, 0)) MB + footprint \(fmt(fp, 0)) MB = limit estimate \(fmt(avail + fp, 0)) MB",
        ]
        log.add("launch", ["bundle_id": bundle, "model": model, "ios": os, "physical_mb": phys,
                           "available_mb": avail, "footprint_mb": fp, "limit_estimate_mb": avail + fp,
                           "thermal": thermalName(ProcessInfo.processInfo.thermalState)])
        if let prev = MemoryTest.previousUnfinishedRun() {
            previousRun = prev.message
            log.add("previous_memtest_unfinished", ["message": prev.message, "log": prev.text])
        }
        log.save()

        let memTest = self.memTest
        observers.append(NotificationCenter.default.addObserver(
            forName: Notification.Name("UIApplicationDidReceiveMemoryWarningNotification"), object: nil, queue: .main
        ) { [weak self] _ in
            let avail = Double(Mem.available()) / Mem.mb
            let fp = Double(Mem.footprint()) / Mem.mb
            memTest.note("memory_warning avail_mb=\(fmt(avail)) footprint_mb=\(fmt(fp))")
            ProbeLog.shared.add("memory_warning", ["available_mb": avail, "footprint_mb": fp])
            self?.summary.memWarnings += 1
        })
        observers.append(NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main
        ) { [weak self] _ in
            let s = ProcessInfo.processInfo.thermalState
            ProbeLog.shared.add("thermal_change", ["thermal": thermalName(s)])
            if let self, s.rawValue > self.summary.worstThermal.rawValue { self.summary.worstThermal = s }
        })
        // GPU work is not allowed in the background and a suspended app stops the clock of a
        // run: leaving the foreground ends the running trial as not valid. The events are
        // logged either way.
        let stopToken = self.stopToken
        observers.append(NotificationCenter.default.addObserver(
            forName: Notification.Name("UIApplicationDidEnterBackgroundNotification"), object: nil, queue: .main
        ) { _ in
            stopToken.set("the app left the foreground")
            ProbeLog.shared.add("app_background")
            ProbeLog.shared.save()
        })
        observers.append(NotificationCenter.default.addObserver(
            forName: Notification.Name("UIApplicationWillResignActiveNotification"), object: nil, queue: .main
        ) { _ in ProbeLog.shared.add("app_resign_active") })
        observers.append(NotificationCenter.default.addObserver(
            forName: Notification.Name("UIApplicationDidBecomeActiveNotification"), object: nil, queue: .main
        ) { _ in ProbeLog.shared.add("app_active") })
    }

    private func onMain(_ f: @escaping () -> Void) { DispatchQueue.main.async(execute: f) }

    private func setScreenAwake(_ on: Bool) {
        onMain {
            MainActor.assumeIsolated { UIApplication.shared.isIdleTimerDisabled = on }
        }
    }

    private func begin(_ what: String) -> Bool {
        guard !busy else { return false }
        busy = true
        status = what
        live = ""
        stopToken.clear()
        setScreenAwake(true)
        return true
    }

    private func end(_ what: String) {
        ProbeLog.shared.save()
        setScreenAwake(false)
        onMain {
            self.busy = false
            self.status = what
        }
    }

    func stop() { stopToken.set("stopped by the user") }

    // MARK: Memory

    func testMemory() {
        guard begin("Memory test running (do not leave the app)") else { return }
        let test = memTest
        work.async {
            let r = test.run { line in self.onMain { self.live = line } }
            self.onMain {
                self.summary.testedMaxMB = r.allocatedMB
                self.summary.peakFootprintMB = r.peakFootprintMB
            }
            self.end("Memory test finished: \(fmt(r.allocatedMB, 0)) MB allocated and freed (\(r.stopReason))")
        }
    }

    // MARK: GPU

    private func gpuProbe() throws -> GPUProbe {
        if let g = gpu { return g }
        do {
            let g = try GPUProbe()
            gpu = g
            ProbeLog.shared.add("gpu_init", ["device": g.device.name, "width": GPUProbe.width, "height": GPUProbe.height,
                                             "sources": GPUProbe.numSources, "masked_pixels": g.maskedPixels,
                                             "masked_fraction": Double(g.maskedPixels) / Double(GPUProbe.width * GPUProbe.height)])
            let perView = Double(g.maskedPixels * 8 * GPUProbe.numSources * 4)
            onMain { self.summary.evalsPerView = perView }
            return g
        } catch {
            ProbeLog.shared.add("gpu_init_failed", ["error": "\(error)"])
            throw error
        }
    }

    private func liveTick(_ label: String, _ total: Double) -> (Double, [String: Any]) -> Void {
        return { t, s in
            // Every sample goes to disk at once, so an interrupted run keeps what it measured.
            var e = s
            e["label"] = label
            ProbeLog.shared.add("sample", e)
            ProbeLog.shared.save()
            let wall = (s["wall_rate_per_s"] as? Double) ?? .nan
            let gpu = (s["gpu_rate_per_s"] as? Double) ?? .nan
            let th = (s["thermal"] as? String) ?? "?"
            let text = "\(label): \(fmt(t, 0))/\(fmt(total, 0)) s  \(fmt(wall / 1e6, 0)) M/s wall, \(fmt(gpu / 1e6, 0)) GPU, \(th)"
            self.onMain { self.live = text }
        }
    }

    private func stereoRun(_ g: GPUProbe, label: String, hypotheses: Int, step: Int32, seconds: Double,
                           sampleInterval: Double) -> RunResult {
        let taps = g.taps(step: step)
        // Bands of rows sized so that one command buffer takes about 0.15 s of GPU time.
        let cal = g.calibrateRows(hypotheses: hypotheses, step: step)
        let cursor = BandCursor(top: g.maskTop, bottom: g.maskBottom, rows: cal.rows)
        ProbeLog.shared.add("stereo_run_start", ["label": label, "hypotheses": hypotheses, "taps": taps, "seconds": seconds,
                                                 "rows_per_buffer": cal.rows, "calibration_gpu_s_32_rows": cal.probeSeconds,
                                                 "thermal": thermalName(ProcessInfo.processInfo.thermalState)])
        ProbeLog.shared.save()
        let r = g.run(label: label, seconds: seconds, sampleInterval: sampleInterval, stop: stopToken,
                      tick: liveTick(label, seconds)) { cb, it in
            let band = cursor.next()
            g.encodeStereo(cb, hypotheses: hypotheses, step: step, iteration: it,
                           originY: band.originY, rows: band.rows)
            return Double(g.maskedPixels(originY: band.originY, rows: band.rows) * hypotheses * GPUProbe.numSources)
        }
        var j = r.json
        j["hypotheses"] = hypotheses
        j["taps"] = taps
        j["rows_per_buffer"] = cal.rows
        j["calibration_gpu_s_32_rows"] = cal.probeSeconds
        j["gpu_taps_per_s"] = r.gpuRate * Double(taps)
        ProbeLog.shared.add("stereo_run", j)
        ProbeLog.shared.save()
        onMain {
            if r.worstThermal.rawValue > self.summary.worstThermal.rawValue { self.summary.worstThermal = r.worstThermal }
        }
        return r
    }

    func runBurst() {
        guard begin("GPU burst running (about 45 s)") else { return }
        summary.bursts = []          // a new burst replaces the last one in the summary
        summary.samplingGTaps = nil
        let stop = stopToken
        work.async {
            var outcome = "Burst finished"
            defer { self.end(outcome) }
            let g: GPUProbe
            do { g = try self.gpuProbe() } catch {
                outcome = "GPU init failed: \(error)"
                return
            }
            let warm = self.stereoRun(g, label: "warm-up H=8 36 taps", hypotheses: 8, step: 2, seconds: 2, sampleInterval: 1)
            if let why = warm.stopReason {
                outcome = "Burst NOT VALID: \(why)"
                return
            }
            let runs: [(String, Int, Int32)] = [("H=1 36 taps", 1, 2), ("H=8 36 taps", 8, 2), ("H=8 121 taps", 8, 1)]
            for (label, h, step) in runs {
                let r = self.stereoRun(g, label: label, hypotheses: h, step: step, seconds: 10, sampleInterval: 1)
                self.onMain {
                    self.summary.bursts.append(BurstLine(label: label, gpuRate: r.gpuRate, wallRate: r.wallRate,
                                                         errors: r.errors, invalid: r.stopReason))
                }
                if let why = r.stopReason {
                    outcome = "Burst NOT VALID: \(why)"
                    return
                }
            }
            // Reference point: pure bilinear sampling, full image, 5 sources x 36 taps per pixel.
            let tapsPerBuffer = Double(GPUProbe.width * GPUProbe.height * GPUProbe.numSources * g.taps(step: 2))
            let r = g.run(label: "pure sampling", seconds: 10, sampleInterval: 1, stop: stop,
                          tick: self.liveTick("pure sampling (taps)", 10)) { cb, _ in
                g.encodeSampling(cb)
                return tapsPerBuffer
            }
            var j = r.json
            j["unit"] = "bilinear taps"
            ProbeLog.shared.add("sampling_run", j)
            if let why = r.stopReason {
                outcome = "Burst NOT VALID: \(why)"
                return
            }
            self.onMain { self.summary.samplingGTaps = r.gpuRate / 1e9 }
        }
    }

    func runSustained() {
        guard begin("Sustained run: 3 x (6 min + 1 min pause), about 21 min") else { return }
        summary.rounds = []          // a new sustained run replaces the last one in the summary
        let stop = stopToken
        work.async {
            var outcome = "Sustained run finished"
            defer { self.end(outcome) }
            let g: GPUProbe
            do { g = try self.gpuProbe() } catch {
                outcome = "GPU init failed: \(error)"
                return
            }
            for round in 1...3 {
                let label = "Sustained round \(round)/3 H=8 36 taps"
                let r = self.stereoRun(g, label: label, hypotheses: 8, step: 2, seconds: 360, sampleInterval: 5)
                self.onMain { self.summary.rounds.append(r) }
                ProbeLog.shared.save()
                if let why = r.stopReason {
                    outcome = "Sustained run NOT VALID in round \(round): \(why)"
                    return
                }
                if round == 3 { break }
                for k in 0..<12 where !stop.isSet {
                    let th = thermalName(ProcessInfo.processInfo.thermalState)
                    ProbeLog.shared.add("pause", ["round": round, "pause_s": Double(k * 5), "thermal": th])
                    self.onMain { self.live = "Pause after round \(round): \(60 - k * 5) s left, thermal \(th)" }
                    Thread.sleep(forTimeInterval: 5)
                }
                if let why = stop.reason {
                    outcome = "Sustained run NOT VALID after round \(round): \(why)"
                    return
                }
            }
        }
    }
}

struct ContentView: View {
    @EnvironmentObject var model: ProbeModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                Text("SF Probe").font(.title2.bold())
                ForEach(model.infoLines, id: \.self) { Text($0) }
                if let prev = model.previousRun {
                    Text(prev).foregroundStyle(.red)
                }
                HStack {
                    Button("Test memory") { model.testMemory() }
                    Button("GPU burst") { model.runBurst() }
                    Button("Sustained") { model.runSustained() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.busy)
                HStack {
                    if model.busy { Button("Stop GPU run") { model.stop() }.buttonStyle(.bordered) }
                    ShareLink("Share log", item: ProbeLog.shared.url).buttonStyle(.bordered)
                }
                Text(model.status).bold()
                Text(model.live).foregroundStyle(.secondary)
                Divider()
                Text("Summary").bold()
                ForEach(Array(model.summary.lines.enumerated()), id: \.offset) { _, line in
                    Text(line)
                }
            }
            .font(.system(size: 12, design: .monospaced))
            .padding()
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
