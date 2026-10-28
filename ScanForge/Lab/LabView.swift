import AudioToolbox
import SwiftUI

/// Sensor Lab: Phase 0 of the handheld scan (docs/HANDHELD-PLAN.md §6). Records synchronized
/// RGB + depth with full metadata so the PC can compare sensors and test pose estimation.
struct LabView: View {
    @State private var store = LabStore()
    @State private var showRecorder = false
    @State private var selected: LabRecording?

    var body: some View {
        List {
            Section {
                Text("Records colour video + depth with timestamps, calibration and motion, for testing handheld scanning on the PC. Not a scan: nothing is reconstructed here.")
                    .font(.callout).foregroundStyle(.secondary)
                Button {
                    showRecorder = true
                } label: {
                    Label("New recording", systemImage: "record.circle")
                }
                NavigationLink {
                    LabReportView()
                } label: {
                    Label("Device report (cameras and depth formats)", systemImage: "list.bullet.rectangle")
                }
                NavigationLink {
                    LabProtocolView()
                } label: {
                    Label("Test protocol", systemImage: "checklist")
                }
                NavigationLink {
                    LiveBenchmarkView(store: store)
                } label: {
                    Label("Sustained live benchmark", systemImage: "speedometer")
                }
            }
            Section("Recordings") {
                if store.recordings.isEmpty {
                    Text("No recordings yet").foregroundStyle(.secondary)
                }
                ForEach(store.recordings) { rec in
                    Button { selected = rec } label: { LabRecordingRow(recording: rec) }
                        .foregroundStyle(.primary)
                }
                .onDelete { offsets in
                    for rec in offsets.map({ store.recordings[$0] }) { store.delete(rec) }
                }
            }
        }
        .navigationTitle("Sensor Lab")
        .onAppear { store.reload() }
        .refreshable { store.reload() }
        .fullScreenCover(isPresented: $showRecorder, onDismiss: { store.reload() }) {
            LabRecordView(store: store)
        }
        .sheet(item: $selected, onDismiss: { store.reload() }) { rec in
            NavigationStack { LabRecordingDetail(recording: rec, store: store) }
        }
    }
}

private struct LabRecordingRow: View {
    let recording: LabRecording

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(recording.title).font(.headline)
            Text("\(recording.mode) · \(String(format: "%.1f", recording.duration)) s · \(ByteCountFormatter.string(fromByteCount: recording.sizeBytes, countStyle: .file)) · \(recording.status)")
                .font(.caption).foregroundStyle(recording.status == "complete" ? Color.secondary : Color.orange)
            Text(recording.id).font(.caption2).foregroundStyle(.tertiary)
        }
    }
}

// MARK: - Recorder

@MainActor
@Observable
final class LabRecorderModel {
    enum Target: String, CaseIterable, Identifiable {
        case flat = "flat target", objectA = "object A", objectB = "object B", handheld = "handheld", other = "other"
        var id: String { rawValue }
    }

    var mode: LabMode = .rearLiDAR { didSet { reloadFormats(); restart() } }
    private(set) var formats: [LabFormat] = []
    var format: LabFormat? { didSet { if oldValue != format && !reloading { restart() } } }
    var filtered = false { didSet { restart() } }
    /// The camera only starts once the view appears (and not again while formats reload).
    private var reloading = false
    private var started = false
    var lockCamera = true
    var target: Target = .flat
    var distanceCM = 30
    var angleDeg = 0
    var note = ""
    var maxSeconds = 30

    private(set) var live = LabLive()
    private(set) var isRecording = false
    private(set) var hasSeed = false
    private(set) var countdown: Int?
    private(set) var cameraStatus = ""
    private(set) var message: String?
    var error: String?

    private var source: LabCaptureSource?
    private var recordingID: UUID?
    private var stopTask: Task<Void, Never>?
    private var countdownTask: Task<Void, Never>?
    private let store: LabStore

    init(store: LabStore) {
        self.store = store
        reloadFormats()
    }

    func reloadFormats() {
        reloading = true
        defer { reloading = false }
        switch mode {
        case .arkitSceneDepth:
            formats = LabFormat.arFormats()
            format = formats.first { $0.fps == 30 && $0.width == 1920 } ?? formats.first
        default:
            formats = mode.captureDevice().map(LabFormat.avFormats(for:)) ?? []
            // Default: the largest colour format that still runs at 30 fps.
            format = formats.filter { $0.fps >= 30 }.max { $0.width * $0.height < $1.width * $1.height } ?? formats.first
        }
    }

    func appear() {
        started = true
        restart()
    }

    func restart() {
        guard started, !isRecording else { return }
        source?.stop()
        source = nil
        live = LabLive()
        guard let format else {
            error = "\(mode.title) has no depth formats on this device."
            return
        }
        let s: LabCaptureSource = mode == .arkitSceneDepth
            ? ARKitLabSource(mode: mode, format: format, filtered: filtered)
            : AVFLabSource(mode: mode, format: format, filtered: filtered)
        s.onLive = { [weak self] live in
            Task { @MainActor in self?.apply(live) }
        }
        s.onError = { [weak self] message in
            Task { @MainActor in self?.error = message }
        }
        s.onInterrupted = { [weak self] in
            Task { @MainActor in
                self?.cancelCountdown()
                self?.stop(status: "interrupted")
            }
        }
        s.onWriteFailure = { [weak self] message in
            Task { @MainActor in
                self?.error = message
                self?.stop(status: "failed")
            }
        }
        source = s
        s.start()
    }

    func shutdown() {
        started = false
        cancelCountdown()
        if isRecording { stop(status: "interrupted") }
        source?.stop()
        source = nil
    }

    private func apply(_ live: LabLive) {
        self.live = live
        guard isRecording else { return }
        if live.thermal == .critical {
            message = "Stopped: the phone is too hot."
            stop(status: "complete")
        } else if live.thermal == .serious {
            message = "The phone is getting hot."
        }
    }

    // MARK: Recording

    /// Bytes per second this recording will need (video + depth, before depth compression).
    private var estimatedRate: Double {
        guard let format else { return 0 }
        let fps = HandheldConfig.fps(for: format, arkit: mode == .arkitSceneDepth)
        let video = Double(format.width * format.height) * fps * 0.25 / 8
        let depthPixels = format.depthWidth > 0 ? format.depthWidth * format.depthHeight : 256 * 192
        return video + Double(depthPixels * 5) * fps
    }

    func record() {
        guard !isRecording, countdown == nil, let source, let format else { return }
        let needed = Int64(estimatedRate * Double(maxSeconds) * 1.5) + 300_000_000
        guard LabStore.freeBytes() > needed else {
            error = "Not enough free space: about \(ByteCountFormatter.string(fromByteCount: needed, countStyle: .file)) needed."
            return
        }
        message = nil
        let lockWanted = lockCamera
        countdown = 3
        countdownTask = Task { [weak self] in
            if lockWanted {
                let status = await withCheckedContinuation { cont in
                    source.setCameraLocked(true) { cont.resume(returning: $0) }
                }
                self?.cameraStatus = status
            }
            for n in stride(from: 3, through: 1, by: -1) {
                guard let self, !Task.isCancelled else { return }
                self.countdown = n
                AudioServicesPlaySystemSound(1103)
                try? await Task.sleep(for: .seconds(1))
            }
            // Dismissed, backgrounded or the camera changed during the countdown: don't start.
            guard let self, !Task.isCancelled, self.started, self.source === source else { return }
            self.countdown = nil
            self.countdownTask = nil
            AudioServicesPlaySystemSound(1113)
            self.begin(source: source, format: format)
        }
    }

    func cancelCountdown() {
        guard let task = countdownTask else { return }
        task.cancel()
        countdownTask = nil
        countdown = nil
        // The countdown may already have locked the camera; unlock it again (runs on the capture
        // queue after any pending lock, so the order is kept).
        if lockCamera, let source {
            source.setCameraLocked(false) { [weak self] status in
                Task { @MainActor in self?.cameraStatus = status }
            }
        }
    }

    private func begin(source: LabCaptureSource, format: LabFormat) {
        let stamp = Self.stampFormatter.string(from: Date())
        let folder = LabStore.root.appendingPathComponent("\(stamp)-\(mode.rawValue)", isDirectory: true)
        var manifest: [String: Any] = [
            "format": "scanforge-rgbd",
            "version": 1,
            "capture_mode": "lab",
            "orientation": ["sensor": "landscape_native", "mirrored": false, "interface": "portrait",
                            "camera_position": mode.isFront ? "front" : "back"],
            "mode": mode.rawValue,
            "created": ISO8601DateFormatter().string(from: Date()),
            "device": LabCapabilities.deviceInfo(),
            "clock": "host_uptime_s (AVFoundation PTS, ARFrame.timestamp and CMDeviceMotion.timestamp share it)",
            "tags": ["target": target.rawValue, "distance_cm": distanceCM, "angle_deg": angleDeg, "note": note],
            "settings": ["camera_locked": lockCamera, "camera_status": cameraStatus, "filtered": filtered,
                         "max_seconds": maxSeconds],
            "video": ["codec": "hevc", "container": "mov, fragmented every 1 s, ~5 s segments, no frame reordering",
                      "orientation": "sensor native (landscape), not rotated", "mirrored": false,
                      "stabilization": "off", "colour_format": format.label],
        ]
        if mode == .arkitSceneDepth { manifest["video"] = (manifest["video"] as! [String: Any]).merging(["stabilization": "ARKit default"]) { $1 } }
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let report = LabCapabilities.report()
            let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: folder.appendingPathComponent("capabilities.json"))
            let fps = HandheldConfig.fps(for: format, arkit: mode == .arkitSceneDepth)
            let writer = try RGBDRecordingWriter(folder: folder, manifest: manifest, fps: fps)
            recordingID = writer.recordingID
            store.activeFolder = folder
            source.beginRecording(writer)
            isRecording = true
            hasSeed = false
            live.seedFrame = nil // The displayed frame may still belong to the previous recording.
            UIApplication.shared.isIdleTimerDisabled = true
            let limit = maxSeconds
            stopTask = Task { [weak self] in
                try? await Task.sleep(for: .seconds(limit))
                guard !Task.isCancelled else { return }
                self?.stop(status: "complete")
            }
        } catch {
            self.error = "Couldn't start recording: \(error.localizedDescription)"
        }
    }

    func selectSeed(point: CGPoint, frame: LabSeedFrame) {
        guard isRecording, !hasSeed, frame.recordingID == recordingID, let source else { return }
        hasSeed = true
        source.selectSeed(frame, point: point, prompt: note) {}
        message = "Object selected on recorded frame \(frame.id)."
    }

    func stop(status: String = "complete") {
        guard isRecording, let source else { return }
        isRecording = false
        stopTask?.cancel()
        AudioServicesPlaySystemSound(1114)
        message = "Saving…"
        source.endRecording(status: status) { [weak self] failure in
            guard let self else { return }
            self.store.activeFolder = nil
            self.store.reload()
            if let failure {
                self.message = "Not saved completely."
                self.error = failure
            } else {
                self.message = status == "complete" ? "Saved." : "Saved (\(status))."
            }
            UIApplication.shared.isIdleTimerDisabled = false
        }
        if lockCamera {
            source.setCameraLocked(false) { [weak self] status in
                Task { @MainActor in self?.cameraStatus = status }
            }
        }
    }

    private static let stampFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        return f
    }()
}

struct LabRecordView: View {
    let store: LabStore
    @State private var model: LabRecorderModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase

    init(store: LabStore) {
        self.store = store
        _model = State(initialValue: LabRecorderModel(store: store))
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                preview
                Form {
                    if model.isRecording || model.countdown != nil {
                        recordingSection
                    } else {
                        setupSections
                    }
                }
            }
            .navigationTitle("Lab recording")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") {
                        model.shutdown()
                        dismiss()
                    }
                    .disabled(model.isRecording)
                }
            }
            .safeAreaInset(edge: .bottom) { recordButton }
        }
        .onAppear { model.appear() }
        .onDisappear { model.shutdown() }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active {
                model.cancelCountdown()
                if model.isRecording { model.stop(status: "interrupted") }
            }
        }
        .alert("Sensor Lab", isPresented: Binding(get: { model.error != nil }, set: { if !$0 { model.error = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(model.error ?? "")
        }
    }

    private var preview: some View {
        let orientation: Image.Orientation = model.mode.isFront ? .rightMirrored : .right
        return HStack(spacing: 4) {
            HandheldPreview(live: model.live, front: model.mode.isFront, aspectFill: false,
                            onSelect: { point, frame in model.selectSeed(point: point, frame: frame) })
            Group {
                if let depth = model.live.depth {
                    Image(decorative: depth, scale: 1, orientation: orientation).resizable().interpolation(.none).scaledToFit()
                } else {
                    Color.black
                }
            }
        }
        .frame(height: 260)
        .overlay {
            // Centre box = where the live centre depth is measured.
            Rectangle().stroke(.white.opacity(0.8), lineWidth: 1).frame(width: 20, height: 20)
        }
        .overlay(alignment: .center) {
            if let n = model.countdown {
                Text("\(n)").font(.system(size: 96, weight: .bold)).foregroundStyle(.white).shadow(radius: 8)
            }
        }
        .background(.black)
    }

    private var stats: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let d = model.live.centerDepth {
                Text(String(format: "Centre: %.3f m", d) +
                     (model.live.centerJitter.map { String(format: " ±%.1f mm", $0 * 1000) } ?? "") +
                     (model.live.centerValid.map { String(format: " · %.0f%% valid", $0 * 100) } ?? ""))
                    .monospacedDigit()
            } else {
                Text("Centre: no valid depth").foregroundStyle(.orange)
            }
            Text(String(format: "RGB %.0f fps · depth %.0f fps · dropped %d / %d", model.live.rgbFPS, model.live.depthFPS,
                        model.live.droppedRGB, model.live.droppedDepth))
                .monospacedDigit().font(.caption)
            if let tracking = model.live.tracking { Text("ARKit tracking: \(tracking)").font(.caption) }
            if model.live.thermal.rawValue >= ProcessInfo.ThermalState.serious.rawValue {
                Text("Phone is hot").font(.caption).foregroundStyle(.red)
            }
            if !model.cameraStatus.isEmpty { Text(model.cameraStatus).font(.caption).foregroundStyle(.secondary) }
            if let message = model.message { Text(message).font(.caption).foregroundStyle(.secondary) }
        }
    }

    @ViewBuilder
    private var setupSections: some View {
        Section { stats }
        Section("Sensor") {
            Picker("Camera", selection: $model.mode) {
                ForEach(LabMode.allCases) { Text($0.title).tag($0) }
            }
            Picker("Format", selection: $model.format) {
                ForEach(model.formats) { Text($0.label).tag(Optional($0)) }
            }
            Toggle(model.mode == .arkitSceneDepth ? "Smoothed depth (smoothedSceneDepth)" : "Depth filtering", isOn: $model.filtered)
            Toggle("Lock focus, exposure, white balance at start", isOn: $model.lockCamera)
        }
        Section("What you're recording") {
            Picker("Target", selection: $model.target) {
                ForEach(LabRecorderModel.Target.allCases) { Text($0.rawValue).tag($0) }
            }
            Stepper("Distance: \(model.distanceCM) cm", value: $model.distanceCM, in: 10...150, step: 5)
            Picker("Angle", selection: $model.angleDeg) {
                Text("0°").tag(0)
                Text("45°").tag(45)
            }
            .pickerStyle(.segmented)
            TextField("Note (object, light, …)", text: $model.note)
            Picker("Length", selection: $model.maxSeconds) {
                Text("10 s").tag(10)
                Text("30 s").tag(30)
                Text("60 s").tag(60)
            }
            .pickerStyle(.segmented)
        }
    }

    @ViewBuilder
    private var recordingSection: some View {
        Section {
            stats
            Text(model.hasSeed ? "Identity seed saved." : "Optional: tap an object in the colour preview to save its identity seed.")
                .font(.caption).foregroundStyle(.secondary)
            Text(String(format: "%.1f s of %d s · %d frames · depth %@", model.live.seconds, model.maxSeconds, model.live.frames,
                        ByteCountFormatter.string(fromByteCount: model.live.depthBytes, countStyle: .file)))
                .monospacedDigit()
        }
    }

    private var recordButton: some View {
        Button {
            if model.isRecording { model.stop() } else { model.record() }
        } label: {
            Label(model.isRecording ? "Stop" : (model.countdown != nil ? "Starting…" : "Record"),
                  systemImage: model.isRecording ? "stop.circle.fill" : "record.circle")
                .frame(maxWidth: .infinity)
        }
        .buttonStyle(.borderedProminent)
        .tint(model.isRecording ? Color.red : Color.accentColor)
        .controlSize(.large)
        .disabled(model.countdown != nil || model.format == nil)
        .padding()
        .background(.bar)
    }
}

// MARK: - Recording detail

struct LabRecordingDetail: View {
    let recording: LabRecording
    let store: LabStore
    @Environment(\.dismiss) private var dismiss
    @Environment(\.openURL) private var openURL
    @State private var pcConfig: PCServerConfig? = PCServerConfig.load()
    @State private var showPCSetup = false
    @State private var busy: String?
    @State private var shareItem: ShareItem?
    @State private var error: String?
    @State private var sentURL: URL?
    @State private var task: Task<Void, Never>?

    var body: some View {
        Form {
            Section {
                LabeledContent("Status", value: recording.status)
                LabeledContent("Mode", value: recording.mode)
                LabeledContent("Duration", value: String(format: "%.1f s", recording.duration))
                LabeledContent("Size", value: ByteCountFormatter.string(fromByteCount: recording.sizeBytes, countStyle: .file))
                LabeledContent("Frames", value: "\(recording.stats["frames"] ?? "?") (RGB \(recording.stats["rgb_frames"] ?? "?"), depth \(recording.stats["depth_frames"] ?? "?"))")
                LabeledContent("Dropped", value: "RGB \(recording.stats["rgb_source_dropped"] ?? 0)+\(recording.stats["rgb_writer_dropped"] ?? 0), depth \(recording.stats["depth_source_dropped"] ?? 0)")
            }
            Section {
                if let pcConfig {
                    Button {
                        send(pcConfig)
                    } label: {
                        Label("Send to my PC", systemImage: "desktopcomputer")
                    }
                    .disabled(busy != nil)
                } else {
                    Button("Connect your PC…") { showPCSetup = true }
                }
                Button {
                    share()
                } label: {
                    Label("Share as zip", systemImage: "square.and.arrow.up")
                }
                .disabled(busy != nil)
                if let busy { Text(busy).font(.caption).foregroundStyle(.secondary) }
                if let sentURL {
                    Button("Open on PC server") { openURL(sentURL) }
                }
            }
            Section("Manifest") {
                Text(LabCapabilities.text(recording.manifest)).font(.caption2.monospaced()).textSelection(.enabled)
            }
        }
        .navigationTitle(recording.title)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .cancellationAction) {
                Button("Done") {
                    task?.cancel()
                    dismiss()
                }
            }
        }
        .sheet(isPresented: $showPCSetup) { PCServerSetupView(config: $pcConfig) }
        .sheet(item: $shareItem) { item in ActivityView(items: [item.url]).ignoresSafeArea() }
        .alert("Error", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(error ?? "")
        }
    }

    private func share() {
        busy = "Packing…"
        let folder = recording.url
        task = Task {
            do {
                let zip = try await Task.detached { try LabStore.zip(folder) }.value
                busy = nil
                shareItem = ShareItem(url: zip)
            } catch {
                busy = nil
                self.error = error.localizedDescription
            }
        }
    }

    private func send(_ config: PCServerConfig) {
        busy = "Packing…"
        let folder = recording.url
        let name = "Lab \(recording.id)"
        task = Task {
            do {
                let zip = try await Task.detached { try LabStore.zip(folder) }.value
                let (_, url) = try await PCServerClient(config: config).send(zip: zip, name: name, prompt: nil,
                                                                             inputType: "lab") { fraction in
                    Task { @MainActor in busy = "Sending to your PC… \(Int(fraction * 100))%" }
                }
                try? FileManager.default.removeItem(at: zip)
                busy = "Sent. The PC checked the recording; see the job page."
                sentURL = url
            } catch is CancellationError {
                busy = nil
            } catch {
                busy = nil
                self.error = error.localizedDescription
            }
        }
    }
}

// MARK: - Device report + protocol

struct LabReportView: View {
    @State private var text = "Collecting…"
    @State private var shareItem: ShareItem?

    var body: some View {
        ScrollView {
            Text(text).font(.caption.monospaced()).textSelection(.enabled).padding()
        }
        .navigationTitle("Device report")
        .toolbar {
            Button {
                let url = FileManager.default.temporaryDirectory.appendingPathComponent("scanforge-capabilities.json")
                try? Data(text.utf8).write(to: url)
                shareItem = ShareItem(url: url)
            } label: {
                Image(systemName: "square.and.arrow.up")
            }
        }
        .sheet(item: $shareItem) { item in ActivityView(items: [item.url]).ignoresSafeArea() }
        .task { text = LabCapabilities.text(LabCapabilities.report()) }
    }
}

struct LabProtocolView: View {
    var body: some View {
        List {
            Section("E0: compare the depth sensors") {
                Text("1. Tape a matte, flat board (or a printed scale sheet on cardboard) to a wall. Put the phone on a stand facing it straight on.")
                Text("2. For each camera (rear LiDAR AVFoundation, rear ARKit, front TrueDepth): record 10 s at 20, 30, 40 and 50 cm (measure with a tape from the board to the phone's camera), target \"flat target\", angle 0°.")
                Text("3. Repeat 30 and 40 cm with the board turned about 45°.")
                Text("4. Record 10 s of two small objects (target \"object A\" / \"object B\") at 30 cm, and note their caliper sizes in the note field.")
                Text("5. Keep depth filtering off (that is the baseline). Lock focus/exposure stays on.")
                Text("6. Send each recording to your PC. The PC checks it; the analysis runs there (server/README.md, Sensor Lab).")
            }
            Section("Good to know") {
                Text("The small white box in the preview marks where the live centre depth is measured. ±mm is how much it jitters over the last second.")
                Text("The rear main camera can't focus closer than about 20 cm; a blurry 20 cm recording is an expected result, not a failure.")
            }
        }
        .navigationTitle("Test protocol")
    }
}
