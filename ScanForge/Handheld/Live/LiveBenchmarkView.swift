import AVFoundation
import Observation
import SwiftUI
import UIKit

/// A real 180-second capture + recording + segmentation + ICP run, not a replay or FPS
/// estimate. Saves a normal Sensor Lab bundle plus benchmark.json and uploads as `lab`.
@MainActor
@Observable
final class LiveBenchmarkModel {
    private(set) var live = LabLive()
    private(set) var guidance = LiveGuidance.Snapshot()
    private(set) var running = false
    private(set) var finishing = false
    private(set) var starting = false
    private(set) var selected = false
    private(set) var elapsed = 0.0
    private(set) var message = "Three-minute sustained pipeline test. Tap the object after capture starts."
    private(set) var savedFolder: URL?
    private(set) var resultURL: URL?
    private(set) var uploading = false
    private var source: LabCaptureSource?
    private var pipeline: LiveGuidance?
    private var timer: Task<Void, Never>?
    private var startTask: Task<Void, Never>?
    private var recordingID: UUID?
    private var startTime = 0.0
    private var trackingStart: Double?
    private var lastLiveAt = 0.0
    private var samples: [[String: Any]] = []
    private var previousCounts = (capture: 0, segmentation: 0, icp: 0)
    private var previousTime = 0.0
    private var batteryWasEnabled = false
    private var activeFolder: URL?
    private var lab: LabStore?
    private let duration = 180.0

    init(lab: LabStore?) { self.lab = lab }

    func start() {
        guard !running, !starting, !finishing, !uploading else { return }
        starting = true
        startTask = Task { [weak self] in
            let allowed = await AVCaptureDevice.requestAccess(for: .video)
            guard let self, !Task.isCancelled, self.starting else { return }
            self.starting = false
            guard allowed else { self.message = "Camera permission is required."; return }
            self.begin()
        }
    }
    private func begin() {
        guard let camera = LabMode.rearLiDAR.captureDevice(),
              let format = HandheldConfig.pickFormat(LabFormat.avFormats(for: camera), arkit: false) else {
            message = "Rear LiDAR is unavailable."; return
        }
        let estimate = HandheldConfig.sizeEstimate(for: format, arkit: false)
        let needed = Int64(Double(estimate.bytesPerSecond) * (duration + 30)) * 2 + 300_000_000
        guard HandheldFiles.freeBytes() >= needed else { message = "Free storage for a three-minute recording and its upload ZIP first."; return }
        // View construction may repeat while @State retains the original model. Creating
        // a throwaway LabStore there would run recovery against our active recording.
        let lab = self.lab ?? LabStore()
        self.lab = lab
        let folder = LabStore.root.appendingPathComponent("live-benchmark-" + UUID().uuidString, isDirectory: true)
        let manifest: [String: Any] = ["format": "scanforge-rgbd", "version": 1, "capture_mode": "lab", "mode": LabMode.rearLiDAR.rawValue,
                                      "clock_domain": "host_uptime_s", "created": ISO8601DateFormatter().string(from: Date()),
                                      "device": LabCapabilities.deviceInfo(), "app": HandheldConfig.appInfo,
                                      "tags": ["target": "Sustained live benchmark", "duration_s": duration],
                                      "orientation": ["sensor": "landscape_native", "mirrored": false, "interface": "portrait", "camera_position": "back"]]
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: LabCapabilities.report(), options: [.sortedKeys])
                .write(to: folder.appendingPathComponent("capabilities.json"), options: .atomic)
            let writer = try RGBDRecordingWriter(folder: folder, manifest: manifest, fps: HandheldConfig.fps(for: format, arkit: false))
            let source = AVFLabSource(mode: .rearLiDAR, format: format, filtered: false)
            source.profile = .handheld
            let pipeline = LiveGuidance()
            let feedback = HandheldFeedback(queue: source.queue)
            feedback.liveGuidance = pipeline; source.feedback = feedback
            pipeline.onUpdate = { [weak self, weak pipeline] snapshot in Task { @MainActor in
                guard let self, let pipeline, self.pipeline === pipeline, self.running else { return }; self.guidance = snapshot
            } }
            source.onLive = { [weak self, weak source] live in Task { @MainActor in
                guard let self, let source, self.source === source, self.running else { return }
                self.live = live; self.lastLiveAt = HostClock.now()
            } }
            let stopSource: (String) -> Void = { [weak self, weak source] reason in
                Task { @MainActor in
                    guard let self, let source, self.source === source else { return }
                    self.stop(reason: reason)
                }
            }
            source.onError = stopSource
            source.onInterrupted = { stopSource("interrupted") }
            source.onWriteFailure = stopSource
            source.onTimeLimit = { stopSource("time_limit") }
            self.source = source; self.pipeline = pipeline; self.activeFolder = folder; lab.activeFolder = folder
            recordingID = writer.recordingID; live = LabLive(); guidance = LiveGuidance.Snapshot()
            savedFolder = nil; resultURL = nil; selected = false; trackingStart = nil; elapsed = 0
            samples = []; previousCounts = (0, 0, 0)
            startTime = HostClock.now(); previousTime = startTime; lastLiveAt = startTime
            batteryWasEnabled = UIDevice.current.isBatteryMonitoringEnabled
            UIDevice.current.isBatteryMonitoringEnabled = true
            UIApplication.shared.isIdleTimerDisabled = true
            running = true
            message = LiveModelStore.installed ? "Tap the object to begin 180 seconds of tracking." : "EdgeTAM not installed: this run measures capture + ROI + ICP only."
            source.beginRecording(writer); source.setRecordingDeadline(startTime + 240); source.start()
            timer = Task { [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 1_000_000_000)
                    guard !Task.isCancelled, let self, self.running else { return }
                    self.sample()
                }
            }
        } catch { message = error.localizedDescription; lab.activeFolder = nil }
    }
    func select(_ point: CGPoint, frame: LabSeedFrame) {
        guard running, !selected, frame.recordingID == recordingID, let source else { return }
        selected = true
        source.focus(at: point)
        source.selectSeed(frame, point: point, prompt: "benchmark") { [weak self, weak source] in
            Task { @MainActor in
                guard let self, let source, self.running, self.source === source else { return }
                self.trackingStart = HostClock.now()
                source.setRecordingDeadline(HostClock.now() + self.duration)
                try? await Task.sleep(nanoseconds: 2_000_000_000)
                guard self.running, self.source === source else { return }
                source.lockForCapture { locks in source.setManifestValue("benchmark_camera_locks", locks) }
            }
        }
    }
    private func sample() {
        guard let pipeline else { return }
        let now = HostClock.now(), value = pipeline.snapshot(), dt = max(0.001, now - previousTime)
        elapsed = trackingStart.map { now - $0 } ?? 0
        var row: [String: Any] = ["t_s": now - startTime, "phase": trackingStart == nil ? "seed" : "tracking",
                                 "capture_fps": Double(value.captureFrames - previousCounts.capture) / dt,
                                 "segmentation_fps": Double(value.segmentation.frames - previousCounts.segmentation) / dt,
                                 "icp_fps": Double(value.icpFrames - previousCounts.icp) / dt,
                                 "capture_rgb_fps": live.rgbFPS, "capture_depth_fps": live.depthFPS,
                                 "capture_delivery_ms": value.captureDeliveryMS,
                                 "encoder_ms": value.segmentation.encoderMS, "propagation_memory_ms": value.segmentation.propagationMS,
                                 "segmentation_ms": value.segmentation.latencyMS, "icp_ms": value.icp.latencyMS,
                                 "segmentation_dropped": value.segmentation.dropped, "icp_dropped": value.icpDropped,
                                 "capture_rgb_dropped": live.droppedRGB, "capture_depth_dropped": live.droppedDepth,
                                 "tracking": value.icp.tracking, "segmentation_status": value.segmentation.status,
                                 "thermal": ProcessInfo.processInfo.thermalState.rawValue,
                                 "battery_level": UIDevice.current.batteryLevel, "battery_state": UIDevice.current.batteryState.rawValue]
        if let mask = value.segmentation.mask { row["mask_age_ms"] = max(0, now - mask.time) * 1000 }
        samples.append(row)
        previousCounts = (value.captureFrames, value.segmentation.frames, value.icpFrames); previousTime = now
        if elapsed >= duration { stop(reason: "duration_complete") }
        else if ProcessInfo.processInfo.thermalState == .critical { stop(reason: "thermal_critical") }
        else if HandheldFiles.freeBytes() < HandheldConfig.minFreeWhileRecording { stop(reason: "storage") }
        else if now - lastLiveAt > 5 { stop(reason: "camera_timeout") }
        else if trackingStart == nil && now - startTime > 30 { stop(reason: "seed_timeout") }
    }
    func stop(reason: String = "user") {
        starting = false
        startTask?.cancel(); startTask = nil
        guard running, let source, let folder = activeFolder else { return }
        running = false; finishing = true; timer?.cancel(); pipeline?.stop()
        recordingID = nil; live.seedFrame = nil
        elapsed = trackingStart.map { max(0, HostClock.now() - $0) } ?? 0
        let ages = samples.compactMap { $0["mask_age_ms"] as? Double }.sorted()
        func percentile(_ p: Double) -> Double? { ages.isEmpty ? nil : ages[min(ages.count - 1, Int(Double(ages.count - 1) * p))] }
        var report: [String: Any] = ["format": "scanforge-live-benchmark", "version": 1,
                                    "duration_target_s": duration, "duration_tracking_s": elapsed,
                                    "stop_reason": reason, "model_installed": LiveModelStore.installed,
                                    "model_compute_units": "cpuAndGPU", "device": LabCapabilities.deviceInfo(),
                                    "samples": samples, "sampling_interval_s": 1,
                                    "samples_with_segmentation": samples.filter { ($0["segmentation_fps"] as? Double ?? 0) > 0 }.count,
                                    "samples_with_icp_tracking": samples.filter { $0["tracking"] as? Bool == true }.count,
                                    "notes": ["One-second wall-clock samples; stage latency is the latest completed frame.",
                                              "No hardware FPS claim. Includes RGBD writing and preview.",
                                              "Masks and point clouds are feedback only; no reconstruction truth."]]
        if let p50 = percentile(0.5), let p95 = percentile(0.95), let maximum = ages.last {
            report["mask_age_ms"] = ["p50": p50, "p95": p95, "max": maximum, "samples": Double(ages.count)]
        }
        if let revisions = try? Data(contentsOf: LiveModelStore.root.appendingPathComponent("installed.json")),
           let object = try? JSONSerialization.jsonObject(with: revisions) { report["models"] = object }
        source.setManifestValue("live_benchmark", report)
        let reportData = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        let status = reason == "interrupted" ? "interrupted" : (["duration_complete", "time_limit", "user"].contains(reason) ? "complete" : "failed")
        source.endRecording(status: status, stopReason: reason) { [self] failure in
            Task { @MainActor in
                do {
                    if let reportData { try reportData.write(to: folder.appendingPathComponent("benchmark.json"), options: .atomic) }
                    self.savedFolder = folder
                    self.message = failure ?? "Saved to Sensor Lab (\(reason))."
                } catch { self.message = error.localizedDescription }
                self.finishing = false; self.source = nil; self.pipeline = nil; self.lab?.activeFolder = nil; self.lab?.reload()
            }
        }
        source.stop()
        UIApplication.shared.isIdleTimerDisabled = false
        UIDevice.current.isBatteryMonitoringEnabled = batteryWasEnabled
    }
    func upload() {
        guard !uploading, let folder = savedFolder, let config = PCServerConfig.load() else { message = "Pair the PC first."; return }
        uploading = true
        Task {
            do {
                let zip = try await Task.detached { try LabStore.zip(folder) }.value
                defer { try? FileManager.default.removeItem(at: zip) }
                let (_, url) = try await PCServerClient(config: config).send(zip: zip, name: "Sustained live benchmark", prompt: nil, inputType: "lab", progress: { _ in })
                resultURL = url; message = "Uploaded as a Sensor Lab job."
            } catch { message = error.localizedDescription }
            uploading = false
        }
    }
}

struct LiveBenchmarkView: View {
    @State private var model: LiveBenchmarkModel
    @Environment(\.scenePhase) private var scenePhase

    init(store: LabStore? = nil) {
        _model = State(initialValue: LiveBenchmarkModel(lab: store))
    }
    var body: some View {
        ScrollView {
            VStack(spacing: 12) {
                Text(model.message).font(.callout)
                if model.running {
                    HandheldPreview(live: model.live, onSelect: { point, frame in model.select(point, frame: frame) })
                        .frame(height: 280)
                    LiveGuidanceView(snapshot: model.guidance)
                    Text(String(format: "%.0f / 180 s · RGB %.1f FPS · depth %.1f FPS", model.elapsed, model.live.rgbFPS, model.live.depthFPS))
                    Button("Stop and save partial benchmark") { model.stop() }
                } else if model.finishing { ProgressView("Saving benchmark…") }
                else {
                    Button(model.starting ? "Starting…" : "Start three-minute benchmark") { model.start() }.disabled(model.starting || model.uploading)
                    if let folder = model.savedFolder {
                        Text(folder.lastPathComponent).font(.caption)
                        ShareLink("Share benchmark JSON", item: folder.appendingPathComponent("benchmark.json"))
                        Button(model.uploading ? "Uploading…" : "Upload to paired PC as Lab job") { model.upload() }.disabled(model.uploading)
                    }
                    if let url = model.resultURL { Link("Open PC Lab job", destination: url) }
                }
            }.padding()
        }
        .navigationTitle("Sustained live benchmark")
        .onChange(of: scenePhase) { _, phase in if phase != .active { model.stop(reason: "interrupted") } }
        .onDisappear { model.stop(reason: "interrupted") }
    }
}
