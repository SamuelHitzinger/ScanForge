import SwiftUI

struct HandheldCaptureView: View {
    @State private var showMacro = false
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
                    ProgressView("Saving…")
                case .done:
                    ScrollView {
                        VStack(alignment: .leading, spacing: 16) {
                            if let error = model.error { Text(error).foregroundStyle(.orange) }
                            if model.usesSurfaceViewMap {
                                SurfaceCoverageSummary(snapshot: model.surfaceCoverage)
                            }
                            HandheldProjectActions(projectID: model.projectID)
                            if model.sensor == .avfLiDAR && model.scanMode.isObject {
                                Button("Ultra-wide close-ups (experimental)") { showMacro = true }
                                    .sheet(isPresented: $showMacro) { MacroDetailView(projectID: model.projectID) }
                            }
                            HStack {
                                Button("Done", action: onFinish).buttonStyle(.borderedProminent)
                                Button("Flip pass") { model.recordFlipPass() }.buttonStyle(.bordered)
                                Button("Retake") { model.retake() }.buttonStyle(.bordered)
                            }
                        }.padding()
                    }
                case .failed:
                    Text(model.error ?? "Recording failed").foregroundStyle(.red).padding()
                    HStack {
                        Button("Retake") { model.retake() }.buttonStyle(.borderedProminent)
                        Button("Done", action: onFinish).buttonStyle(.bordered)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .navigationTitle(title)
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

    private var title: String {
        if model.state == .done { return "Saved" }
        switch model.passRole {
        case .first: return "Scan"
        case .flip: return "Flip pass"
        case .retake: return "Retake"
        }
    }

    private var intro: some View {
        Form {
            Section {
                Picker("Mode", selection: $model.scanMode) {
                    ForEach(CaptureScanMode.allCases) { Text($0.title).tag($0) }
                }
                if let pcSwitch = model.scanMode.pcSwitch {
                    Text(pcSwitch).font(.caption.monospaced()).foregroundStyle(.secondary)
                }
                if model.scanMode.isObject {
                    Picker("Workflow", selection: $model.workflow) {
                        ForEach(CaptureWorkflow.allCases) { Text($0.title).tag($0) }
                    }
                }
            }
            Section {
                DisclosureGroup("Advanced") {
                    TextField("Object name", text: $model.prompt)
                    Picker("Sensor", selection: $model.sensor) {
                        ForEach(HandheldSensor.allCases) { Text($0.title).tag($0) }
                    }
                    if model.sensor == .avfLiDAR {
                        Toggle("4K Apple Log (experimental)", isOn: $model.appleLog)
                        if model.appleLog {
                            Text("16:9 with LiDAR. Requires the updated PC decoder.").font(.caption)
                        } else {
                            Picker("Resolution", selection: $model.resolution) {
                                ForEach(CaptureResolution.allCases) { Text($0.title).tag($0) }
                            }
                        }
                        Picker("Exposure", selection: $model.exposurePolicy) {
                            ForEach(CaptureExposurePolicy.allCases) { Text($0.title).tag($0) }
                        }
                        if model.exposurePolicy == .automatic && model.scanMode != .scene {
                            Toggle("Use low torch light in very dark conditions", isOn: $model.allowTorchAssist)
                        }
                        if model.scanMode.isObject {
                            Toggle("Extend up to 30 s for more detail", isOn: $model.extendForQuality)
                            if model.exposurePolicy == .automatic {
                                Toggle("Refocus at pauses (experimental)", isOn: $model.allowRefocus)
                            }
                        }
                        if !model.appleLog { Toggle("Global tone mapping", isOn: $model.globalToneMappingEnabled) }
                        if model.fullResolutionSuspension != nil {
                            // Automatic resolution fell back to 1920 × 1440 after a full-resolution delivery or heat issue.
                            Button("Auto: retry 4032 × 3024") { model.resetAutomaticResolution() }
                        }
                    }
                }
            }
            if HandheldCaptureModel.experimentalLiveCoverageAvailable {
                experimentalLiveCoverageControls
            }
            if let error = model.error { Text(error).foregroundStyle(.red) }
            Button(model.starting ? "Starting…" : "Start") { model.start() }
                .disabled(model.starting || model.installingModels)
        }
    }

    // Kept outside the normal capture form while live coverage is suspended.
    private var experimentalLiveCoverageControls: some View {
        Section("Experimental live coverage") {
            if model.sensor == .avfLiDAR {
                Toggle("Surface view map", isOn: $model.surfaceCoverageEnabled)
            }
            Toggle("Depth preview and directions", isOn: $model.liveGuidanceEnabled)
                .disabled(model.usesSurfaceViewMap)
            Text(model.modelStatus).font(.caption)
            Button(model.installingModels ? "Installing…" : "Install EdgeTAM") { model.installLiveModels() }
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
                .overlay(alignment: .topLeading) {
                    if model.isRecording {
                        Circle().fill(.red).frame(width: 14, height: 14).padding(12).accessibilityLabel("Recording")
                    }
                }
                .accessibilityLabel(model.state == .tapSeed ? model.selectionCopy : "Camera preview")
            VStack(spacing: 10) {
                Text(instruction).font(.headline).multilineTextAlignment(.center)
                let warning = [model.feedbackText, model.lightAdvice ?? ""].filter { !$0.isEmpty }.joined(separator: " · ")
                if !warning.isEmpty { Text(warning).font(.footnote).multilineTextAlignment(.center) }
                if model.usesLegacyLiveGuidance { LiveGuidanceView(snapshot: model.guidance) }
                if model.usesSurfaceViewMap && model.isRecording {
                    SurfaceCoverageSummary(snapshot: model.surfaceCoverage)
                } else if model.usesSurfaceViewMap && model.workflow == .inHand {
                    Text(model.guidance.segmentation.status).font(.caption)
                }
                TimelineView(.periodic(from: .now, by: 0.05)) { _ in
                    Text(statusLine(now: HostClock.now())).font(.caption).monospacedDigit().foregroundStyle(.secondary)
                }
                if model.state == .ready {
                    Button("Record") { model.startRecording() }
                        .buttonStyle(.borderedProminent).disabled(!model.readyToRecord)
                    if let number = model.lostObjectNumber {
                        Text("Object \(number) lost: tap its red box or Reselect").font(.caption).foregroundStyle(.orange)
                    }
                    if model.canAddObjects {
                        Text(model.objectCount > 1 ? "\(model.objectCount) objects · tap to add, box to remove" : "Tap to add objects")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    HStack {
                        Button("Reselect") { model.chooseObjectAgain() }
                        if model.canSelectParts || model.drawingPart || !model.partRelative.isEmpty {
                            Button(model.drawingPart ? "Cancel part" : "Part") { model.togglePartDrawing() }
                                .disabled(!model.canSelectParts && !model.drawingPart)
                            if !model.partRelative.isEmpty {
                                Button("Whole") { model.clearParts() }
                            }
                        }
                    }.buttonStyle(.bordered)
                    if !model.partRelative.isEmpty {
                        Text("\(model.partRelative.count) part(s) · PC: SCANFORGE_HH_MODES=part_lasso")
                            .font(.caption.monospaced()).foregroundStyle(.secondary)
                    }
                }
                Button(model.isRecording ? "Stop" : "Cancel") { model.stop() }
                    .buttonStyle(.bordered)
                if model.preparationRetry {
                    Text(model.error ?? "Camera preparation timed out").foregroundStyle(.orange)
                    Button("Retry") { model.retryPreparation() }.buttonStyle(.bordered)
                }
            }.padding(.horizontal).padding(.bottom)
        }
    }

    /// "Flip · 4032 × 3024 · 32 cm · 12 s": pass and recorded size, live object distance ("held" when the last
    /// estimate is being kept), elapsed scan time.
    private func statusLine(now: Double) -> String {
        var parts = [model.captureLabel]
        if let feedback = model.live.feedback, let distance = feedback.freshDistance(at: now) {
            let age = feedback.distanceExpiresAt.map { now - ($0 - CalibratedDistance.displaySeconds) } ?? 0
            parts.append(String(format: "%.0f cm%@", distance * 100, age > 0.05 ? " (held)" : ""))
        } else {
            parts.append("– cm")
        }
        if model.state == .scanning {
            parts.append(String(format: "%.0f s", model.scanElapsed))
            if model.extending { parts.append("Extra detail · up to 90 s") }
        }
        return parts.joined(separator: " · ")
    }

    private var instruction: String {
        switch model.state {
        case .tapSeed: return model.selectionCopy
        case .countdown: return model.countdown == nil && model.lightAdvice == nil ? "Settling…" : "Get ready"
        case .ready: return model.readyToRecord ? "Ready" : "Waiting for tracking"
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
