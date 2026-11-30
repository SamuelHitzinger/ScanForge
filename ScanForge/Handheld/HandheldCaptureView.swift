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
                case .tapSeed, .countdown, .ready, .upright, .scanning:
                    capture
                case .finishing:
                    ProgressView("Saving recording…")
                case .done:
                    ScrollView {
                        VStack(alignment: .leading, spacing: 20) {
                            Text("Recording saved").font(.title2)
                            if let error = model.error { Text(error).foregroundStyle(.orange) }
                            if model.usesSurfaceViewMap {
                                SurfaceCoverageSummary(snapshot: model.surfaceCoverage)
                            }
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
        .interactiveDismissDisabled(model.isCapturing || model.state == .finishing)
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
                Text("Use daylight from a window or a bright room. Avoid direct sun and spotlights. Keep the flashlight off.")
                    .font(.footnote).foregroundStyle(.secondary)
                Text("For rigid, matte, textured objects, 5–30 cm across. Glossy, transparent, symmetric or deformable objects may not reconstruct reliably. Show an asymmetric feature, add removable texture, or use static Object Capture.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
            Section("Optional extra evidence") {
                TextField("Object name (optional)", text: $model.prompt)
            }
            Section("Capture") {
                Picker("Scan", selection: $model.scanMode) {
                    ForEach(CaptureScanMode.allCases) { Text($0.title).tag($0) }
                }
                if let advice = model.scanMode.advice {
                    Text(advice).font(.footnote).foregroundStyle(.secondary)
                }
                Picker("Workflow", selection: $model.workflow) {
                    ForEach(CaptureWorkflow.allCases) { Text($0.title).tag($0) }
                }
                .disabled(model.scanMode == .surface || model.scanMode == .scene)
                Text("If you flip or reposition a stationary object, stop and start a new pass. Passes are linked for organization; alignment is separate.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
            if model.sensor == .avfLiDAR {
                DisclosureGroup("Advanced") {
                    Picker("Resolution", selection: $model.resolution) {
                        ForEach(CaptureResolution.allCases) { Text($0.title).tag($0) }
                    }
                    Picker("Exposure", selection: $model.exposurePolicy) {
                        ForEach(CaptureExposurePolicy.allCases) { Text($0.title).tag($0) }
                    }
                    Toggle("Global tone mapping (test)", isOn: $model.globalToneMappingEnabled)
                    if model.fullResolutionSuspension != nil {
                        Text("Automatic resolution is using 1920 × 1440 after a full-resolution recording had delivery or heat issues.")
                            .font(.footnote).foregroundStyle(.secondary)
                        Button("Retry full resolution automatically") { model.resetAutomaticResolution() }
                    }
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
            if HandheldCaptureModel.experimentalLiveCoverageAvailable {
                experimentalLiveCoverageControls
            }
            if let error = model.error { Text(error).foregroundStyle(.red) }
            Button(model.starting ? "Starting…" : "Continue") { model.start() }
                .disabled(model.starting || model.installingModels)
        }
    }

    // Kept outside the normal capture form while live coverage is suspended.
    private var experimentalLiveCoverageControls: some View {
        Section("Experimental live coverage") {
            if model.sensor == .avfLiDAR {
                Toggle("Experimental surface view map", isOn: $model.surfaceCoverageEnabled)
                Text("Shows view diversity on measured depth samples in both workflows. In-hand tracking requires EdgeTAM.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Toggle("Heuristic depth preview and directions", isOn: $model.liveGuidanceEnabled)
                .disabled(model.usesSurfaceViewMap)
            if model.usesSurfaceViewMap {
                Text("Heuristic directions are available when the surface view map is off.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text(model.modelStatus).font(.caption)
            Button(model.installingModels ? "Installing…" : "Install EdgeTAM from paired PC") { model.installLiveModels() }
                .disabled(model.installingModels)
        }
    }

    private var capture: some View {
        VStack(spacing: 12) {
            HandheldPreview(live: model.live, front: model.sensor == .frontTrueDepth,
                            onSelect: { point, frame in model.select(point: point, frame: frame) },
                            onDragRegion: model.scanMode == .surface && model.state == .tapSeed
                                ? { corners, frame in model.selectRegion(corners: corners, frame: frame) } : nil,
                            region: model.surfaceCorners,
                            onLasso: model.drawingPart ? { path in model.addPart(path: path) } : nil,
                            parts: model.partOutlines)
                .overlay {
                    if let number = model.countdown {
                        Text("\(number)").font(.system(size: 96, weight: .bold)).foregroundStyle(.white).shadow(radius: 8)
                    }
                }
                .accessibilityLabel(model.state == .tapSeed ? model.selectionCopy : "Camera preview")
            VStack(spacing: 10) {
                Text(instruction).font(.headline).multilineTextAlignment(.center)
                if !model.isRecording {
                    Text("Preview only — nothing is recording.").font(.caption).foregroundStyle(.secondary)
                }
                Text(model.lightAdvice ?? model.feedbackText).font(.footnote).multilineTextAlignment(.center)
                if model.usesLegacyLiveGuidance { LiveGuidanceView(snapshot: model.guidance) }
                if model.usesSurfaceViewMap && model.isRecording {
                    SurfaceCoverageSummary(snapshot: model.surfaceCoverage)
                } else if model.usesSurfaceViewMap && model.workflow == .inHand {
                    Text(model.guidance.segmentation.status).font(.caption)
                }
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
                if model.usesSurfaceViewMap {
                    Text("Surface detail comes from LiDAR. Recording stays at the selected camera resolution.")
                        .font(.caption).foregroundStyle(.secondary)
                } else if model.usesLegacyLiveGuidance {
                    Text("Approximate depth and viewing directions.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if model.state == .ready {
                    Button("Start recording") { model.startRecording() }
                        .buttonStyle(.borderedProminent).disabled(!model.readyToRecord)
                    if let number = model.lostObjectNumber {
                        Text("Object \(number) was lost. Tap its red box to remove it, or choose the objects again.")
                            .font(.caption).foregroundStyle(.orange)
                    } else if !model.readyToRecord {
                        Text("Keep the selected object in view while tracking becomes ready.").font(.caption)
                    }
                    if model.canSelectParts || model.drawingPart || !model.partRelative.isEmpty {
                        HStack {
                            Button(model.drawingPart ? "Cancel part" : "Select a part") { model.togglePartDrawing() }
                                .disabled(!model.canSelectParts && !model.drawingPart)
                            if !model.partRelative.isEmpty {
                                Button("Whole object again") { model.clearParts() }
                            }
                        }.buttonStyle(.bordered)
                        if !model.partRelative.isEmpty {
                            Text("\(model.partRelative.count) part(s) selected: the whole object is followed, only the parts (with their backs) are kept. Experimental: the PC must have part lassos switched on.")
                                .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
                        }
                    }
                    if model.canAddObjects {
                        Text(model.objectCount > 1
                             ? "\(model.objectCount) objects, scanned as one rigid object. Tap another object to add it, or a numbered box to remove it."
                             : "Other objects that move with it? Tap each one to add it.")
                            .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
                    }
                    Button("Choose object again") { model.chooseObjectAgain() }
                }
                Button(model.isRecording ? "Stop and keep recording" : "Cancel preview") { model.stop() }
                    .buttonStyle(.bordered)
                if model.preparationRetry {
                    Text(model.error ?? "Camera preparation timed out.").foregroundStyle(.orange)
                    Button("Retry camera preparation") { model.retryPreparation() }.buttonStyle(.bordered)
                }
            }.padding(.horizontal).padding(.bottom)
        }
    }

    private var instruction: String {
        switch model.state {
        case .tapSeed: return model.selectionCopy
        case .countdown: return model.countdown == nil && model.lightAdvice == nil ? "Hold still while the camera settles." : "Get ready"
        case .ready: return "Ready when you are"
        case .upright: return HandheldCaptureModel.uprightCopy
        case .scanning: return model.scanInstruction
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
    /// Surface mode: a press-and-drag gives the region's four corners (native normalised) on the preview image.
    var onDragRegion: (([CGPoint], LabSeedFrame) -> Void)?
    /// The selected region's corners (native normalised), drawn while it is followed.
    var region: [CGPoint]?
    /// Part lasso: a press-and-drag draws a loop (native normalised points of the path).
    var onLasso: (([CGPoint]) -> Void)?
    /// Selected parts (native normalised loops), drawn while the object is followed.
    var parts: [[CGPoint]] = []
    @State private var dragStart: CGPoint?
    @State private var dragEnd: CGPoint?
    @State private var lassoPath: [CGPoint] = []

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
                        if let region, region.count >= 3 {
                            let points = region.map {
                                HandheldCoordinates.previewPoint($0, view: geometry.size, native: native, rotation: rotation,
                                                                 mirrored: front, aspectFill: aspectFill)
                            }
                            Path { path in path.addLines(points); path.closeSubpath() }
                                .stroke(.green, lineWidth: 2)
                        }
                        ForEach(Array(parts.enumerated()), id: \.offset) { _, loop in
                            let points = loop.map {
                                HandheldCoordinates.previewPoint($0, view: geometry.size, native: native, rotation: rotation,
                                                                 mirrored: front, aspectFill: aspectFill)
                            }
                            Path { path in path.addLines(points); path.closeSubpath() }
                                .stroke(.mint, lineWidth: 2)
                        }
                        if lassoPath.count > 1 {
                            Path { path in path.addLines(lassoPath) }
                                .stroke(.mint, style: StrokeStyle(lineWidth: 2, dash: [5, 3]))
                        }
                        if onLasso == nil, let dragStart, let dragEnd {
                            Rectangle().stroke(.green, style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
                                .frame(width: abs(dragEnd.x - dragStart.x), height: abs(dragEnd.y - dragStart.y))
                                .position(x: (dragStart.x + dragEnd.x) / 2, y: (dragStart.y + dragEnd.y) / 2)
                        }
                        if let companions = live.feedback?.companions, !companions.isEmpty {
                            ForEach(Array(companions.enumerated()), id: \.offset) { index, companion in
                                let box = HandheldCoordinates.previewBox(companion.roi, view: geometry.size, native: native,
                                                                          rotation: rotation, mirrored: front, aspectFill: aspectFill)
                                let colour: Color = companion.tracking ? .cyan : .red
                                Rectangle().stroke(colour, lineWidth: 2)
                                    .frame(width: box.width, height: box.height)
                                    .position(x: box.midX, y: box.midY)
                                Text("\(index + 2)").font(.caption.bold()).foregroundStyle(.white)
                                    .padding(4).background(colour, in: Circle())
                                    .position(x: box.minX + 12, y: box.minY + 12)
                            }
                        }
                    }
                    .contentShape(Rectangle())
                    .highPriorityGesture(DragGesture(minimumDistance: 8)
                        .onChanged { drag in
                            if onLasso != nil {
                                if lassoPath.isEmpty { lassoPath.append(drag.startLocation) }
                                lassoPath.append(drag.location)
                                return
                            }
                            dragStart = drag.startLocation
                            dragEnd = drag.location
                        }
                        .onEnded { drag in
                            if let onLasso {
                                let path = lassoPath.compactMap {
                                    HandheldCoordinates.previewTap($0, view: geometry.size, native: native,
                                                                   rotation: rotation, mirrored: front, aspectFill: aspectFill)
                                }
                                lassoPath = []
                                onLasso(path)
                                return
                            }
                            dragStart = nil
                            dragEnd = nil
                            guard let frame, let display = SurfaceSelection.displayCorners(
                                start: drag.startLocation, end: drag.location, viewSize: geometry.size) else { return }
                            let corners = display.compactMap {
                                HandheldCoordinates.previewTap($0, view: geometry.size, native: native, rotation: rotation,
                                                               mirrored: front, aspectFill: aspectFill)
                            }
                            if corners.count == 4 { onDragRegion?(corners, frame) }
                        }, including: onDragRegion == nil && onLasso == nil ? .subviews : .all)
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
