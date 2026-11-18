import SwiftUI

struct HandheldCaptureView: View {
    @State private var model: HandheldCaptureModel
    @Environment(\.scenePhase) private var scenePhase
    let onFinish: () -> Void

    init(projectID: UUID, store: ProjectStore, onFinish: @escaping () -> Void) {
        _model = State(initialValue: HandheldCaptureModel(projectID: projectID, store: store))
        self.onFinish = onFinish
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                switch model.state {
                case .intro:
                    intro
                case .tapSeed, .countdown, .upright, .scanning:
                    capture
                case .finishing:
                    ProgressView("Saving recording…")
                case .done:
                    ScrollView {
                        VStack(alignment: .leading, spacing: 20) {
                            Text("Recording saved").font(.title2)
                            if let error = model.error { Text(error).foregroundStyle(.orange) }
                            HandheldProjectActions(projectID: model.projectID)
                            Button("Keep for later", action: onFinish).buttonStyle(.borderedProminent)
                            Button("Record flip pass (turn the object over)") { model.recordFlipPass() }
                            Text("Turn the object upside down where it stands and record it again. Both passes stay in this scan; each is sent and processed on its own.")
                                .font(.caption).foregroundStyle(.secondary)
                            Button("Retake this pass") { model.retake() }
                        }.padding()
                    }
                case .failed:
                    Text(model.error ?? "Couldn't record this scan.").foregroundStyle(.red).padding()
                    Button("Retake") { model.retake() }
                    Button("Keep for later", action: onFinish)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .navigationTitle("Handheld scan")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    if model.state == .intro {
                        Button("Close") { model.shutdown(); onFinish() }.disabled(model.starting)
                    }
                }
            }
        }
        .interactiveDismissDisabled(model.isRecording || model.state == .finishing)
        .onChange(of: scenePhase) { _, phase in if phase != .active { model.shutdown() } }
        .onDisappear { model.shutdown() }
    }

    private var intro: some View {
        Form {
            if model.passRole != .first {
                Section(model.passRole == .flip ? "Flip pass" : "Retake") {
                    Text(model.passRole == .flip
                         ? "Turn the object over (upside down) so the side it stood on faces up, put it back in the same place, then record it like the first pass."
                         : "This recording replaces the latest pass. The earlier recording stays on this iPhone.")
                }
            }
            Section {
                Text(HandheldCaptureModel.introCopy).font(.headline)
                Text("For rigid, matte, textured objects, 5–30 cm across. Glossy, transparent, symmetric or deformable objects may not reconstruct reliably. Show an asymmetric feature, add removable texture, or use static Object Capture.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
            Section("Optional extra evidence") {
                TextField("Object name (optional)", text: $model.prompt)
            }
            Section("Capture") {
                Picker("Workflow", selection: $model.workflow) {
                    ForEach(CaptureWorkflow.allCases) { Text($0.title).tag($0) }
                }
                Text("If you flip or reposition a stationary object, stop and start a new pass. Passes are linked for organization; alignment is separate.")
                    .font(.footnote).foregroundStyle(.secondary)
                if model.sensor == .avfLiDAR {
                    Picker("Resolution", selection: $model.resolution) {
                        ForEach(CaptureResolution.allCases) { Text($0.title).tag($0) }
                    }
                    Text("4032 × 3024 is an A/B trial: the same LiDAR depth, 2.1× the pixels across, about 4× the file size. Record each print both ways in a random order.")
                        .font(.footnote).foregroundStyle(.secondary)
                    Picker("Exposure", selection: $model.exposurePolicy) {
                        ForEach(CaptureExposurePolicy.allCases) { Text($0.title).tag($0) }
                    }
                    Text("Shorter exposure may reduce motion blur and increase noise. Experimental ceilings need device comparison.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
            }
            Section("Depth source") {
                Picker("Sensor", selection: $model.sensor) {
                    ForEach(HandheldSensor.allCases.filter {
                        ($0 != .arkitSceneDepth || model.experimentalARKit) && ($0 != .frontTrueDepth || model.experimentalSelfie)
                    }) { Text($0.title).tag($0) }
                }
                Toggle("Experimental — stabilisation can't be turned off with ARKit; pending sensor test (E0)", isOn: $model.experimentalARKit)
                Toggle("Experimental — pending sensor test (E0)", isOn: $model.experimentalSelfie)
                Text("Enables front TrueDepth with a mirrored preview. Sensor pixels remain unmirrored.").font(.caption)
                Text("Cross-sensor validation is incomplete. ARKit controls its own stabilization; rear AVFoundation LiDAR is the default.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Live guidance") {
                Toggle("Segmentation, depth preview and heuristic directions", isOn: $model.liveGuidanceEnabled)
                Text(model.modelStatus).font(.caption)
                Button(model.installingModels ? "Installing…" : "Install EdgeTAM from paired PC") { model.installLiveModels() }
                    .disabled(model.installingModels)
            }
            if let error = model.error { Text(error).foregroundStyle(.red) }
            Button(model.starting ? "Starting…" : "Continue") { model.start() }
                .disabled(model.starting || model.installingModels)
        }
    }

    private var capture: some View {
        VStack(spacing: 12) {
            HandheldPreview(live: model.live, front: model.sensor == .frontTrueDepth, onSelect: { point, frame in model.select(point: point, frame: frame) })
                .overlay {
                    if let number = model.countdown {
                        Text("\(number)").font(.system(size: 96, weight: .bold)).foregroundStyle(.white).shadow(radius: 8)
                    }
                }
                .accessibilityLabel(model.state == .tapSeed ? HandheldCaptureModel.tapCopy : "Camera preview")
            VStack(spacing: 10) {
                Text(instruction).font(.headline).multilineTextAlignment(.center)
                if model.state == .tapSeed {
                    Text("Recording is running. Tap the object in the preview.").font(.caption).foregroundStyle(.secondary)
                }
                Text(model.feedbackText).font(.footnote).multilineTextAlignment(.center)
                if model.liveGuidanceEnabled { LiveGuidanceView(snapshot: model.guidance) }
                TimelineView(.periodic(from: .now, by: 0.05)) { _ in
                    let now = HostClock.now()
                    if let feedback = model.live.feedback, let distance = feedback.freshDistance(at: now) {
                        let age = feedback.distanceExpiresAt.map { now - ($0 - CalibratedDistance.displaySeconds) } ?? 0
                        Text(String(format: "Object distance: %.0f cm (%@)", distance * 100,
                                    age > 0.05 ? "recent estimate" : "approximate")).font(.caption)
                    } else {
                        Text("Object distance: unavailable").font(.caption)
                    }
                }
                if model.state == .scanning {
                    Text(String(format: "%.0f / 60 s", model.scanElapsed)).monospacedDigit()
                }
                Text(model.captureLabel).font(.caption2).foregroundStyle(.secondary)
                Text(model.liveGuidanceEnabled ? "Live guidance is heuristic, not a reconstruction or completeness measurement." : "Feedback is approximate. It does not measure how many sides have been seen.")
                    .font(.caption).foregroundStyle(.secondary)
                Button("Stop and keep recording") { model.stop() }.buttonStyle(.borderedProminent)
                if model.preparationRetry {
                    Text(model.error ?? "Camera preparation timed out.").foregroundStyle(.orange)
                    Button("Retry camera preparation") { model.retryPreparation() }.buttonStyle(.bordered)
                }
            }.padding(.horizontal).padding(.bottom)
        }
    }

    private var instruction: String {
        switch model.state {
        case .tapSeed: return HandheldCaptureModel.tapCopy
        case .countdown: return model.countdown == nil ? "Hold still while the camera settles." : "Get ready"
        case .upright: return HandheldCaptureModel.uprightCopy
        case .scanning: return HandheldCaptureModel.scanCopy
        default: return ""
        }
    }
}

/// Displays only native, unmirrored images. Rendering and gestures use the same explicit
/// rotation/mirror/scale, including the Lab front-camera preview and aspect-fit letterboxes.
struct HandheldPreview: View {
    let live: LabLive
    var front = false
    var aspectFill = true
    var onSelect: ((CGPoint, LabSeedFrame) -> Void)?

    var body: some View {
        GeometryReader { geometry in
            if let image = live.rgb {
                let native = CGSize(width: image.width, height: image.height)
                let rotation: HandheldCoordinates.Rotation = front ? .counterclockwise : .clockwise
                let rotated = HandheldCoordinates.displaySize(native, rotation: rotation)
                let frame = live.seedFrame
                // rightMirrored means counterclockwise, THEN horizontal mirror (EXIF 7).
                Image(decorative: image, scale: 1, orientation: front ? .rightMirrored : .right)
                    .resizable()
                    .aspectRatio(rotated.width / rotated.height, contentMode: aspectFill ? .fill : .fit)
                    .frame(width: geometry.size.width, height: geometry.size.height)
                    .overlay {
                        if let feedback = live.feedback, feedback.tracking, let roi = feedback.roi {
                            let box = HandheldCoordinates.previewBox(roi, view: geometry.size, native: native,
                                                                      rotation: rotation, mirrored: front, aspectFill: aspectFill)
                            Rectangle().stroke(.yellow, lineWidth: 2)
                                .frame(width: box.width, height: box.height)
                                .position(x: box.midX, y: box.midY)
                        }
                    }
                    .contentShape(Rectangle())
                    .gesture(SpatialTapGesture().onEnded { tap in
                        if let frame, let point = HandheldCoordinates.previewTap(tap.location, view: geometry.size,
                                                                                 native: native, rotation: rotation,
                                                                                 mirrored: front, aspectFill: aspectFill) {
                            onSelect?(point, frame)
                        }
                    })
                    .clipped()
            } else {
                Color.black.overlay(ProgressView().tint(.white))
            }
        }
        .background(.black)
    }
}
