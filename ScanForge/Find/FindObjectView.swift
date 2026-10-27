import ARKit
import RealityKit
import SwiftUI

/// Optional pre-capture step: say/type/tap what to scan, get guided to centre it.
struct FindObjectView: View {
    /// Called with the prompt (if any) and the matched label (if any) when the user confirms or skips.
    let onContinue: (_ prompt: String?, _ label: String?) -> Void
    let onCancel: () -> Void

    @State private var model = FindObjectModel()
    @State private var speech = SpeechPrompt()
    @FocusState private var promptFocused: Bool

    var body: some View {
        ZStack {
            GeometryReader { geo in
                ZStack {
                    ARCameraView(model: model)
                        .ignoresSafeArea()
                    candidateOverlay
                    guidanceOverlay
                }
                .contentShape(Rectangle())
                .onTapGesture { location in
                    promptFocused = false
                    model.tap(at: location)
                }
                .onAppear { model.viewSize = geo.size }
                .onChange(of: geo.size) { _, size in model.viewSize = size }
            }
            .ignoresSafeArea()

            VStack {
                topBar
                Spacer()
                bottomPanel
            }
        }
        .onChange(of: speech.transcript) { _, text in
            if !text.isEmpty { model.prompt = text }
        }
        .onDisappear { speech.stop() }
    }

    // MARK: - Overlays

    private var candidateOverlay: some View {
        ForEach(model.candidates) { candidate in
            let isSelected = candidate.id == model.selected?.id
            let isAmbiguous = model.ambiguousIDs.contains(candidate.id)
            RoundedRectangle(cornerRadius: 10)
                .stroke(isSelected ? Color.green : (isAmbiguous ? Color.orange : Color.white.opacity(0.5)),
                        style: StrokeStyle(lineWidth: isSelected ? 4 : 2, dash: isSelected ? [] : [6, 4]))
                .frame(width: max(candidate.viewRect.width, 1), height: max(candidate.viewRect.height, 1))
                .overlay(alignment: .topLeading) {
                    if let label = candidate.label {
                        Text(label)
                            .font(.caption2.bold())
                            .padding(.horizontal, 6).padding(.vertical, 2)
                            .background(.black.opacity(0.6), in: Capsule())
                            .foregroundStyle(.white)
                            .offset(y: -20)
                    }
                }
                .position(x: candidate.viewRect.midX, y: candidate.viewRect.midY)
                .allowsHitTesting(false)
        }
    }

    @ViewBuilder
    private var guidanceOverlay: some View {
        if let offset = model.centerOffset {
            if model.isCentered {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 44))
                    .foregroundStyle(.green)
                    .shadow(radius: 4)
                    .position(x: model.viewSize.width / 2, y: model.viewSize.height / 2)
                    .allowsHitTesting(false)
            } else {
                Image(systemName: "arrow.up.circle.fill")
                    .font(.system(size: 44))
                    .foregroundStyle(.yellow)
                    .shadow(radius: 4)
                    .rotationEffect(.radians(atan2(offset.width, -offset.height)))
                    .position(x: model.viewSize.width / 2, y: model.viewSize.height / 2)
                    .allowsHitTesting(false)
            }
        } else {
            Image(systemName: "plus")
                .font(.system(size: 30, weight: .light))
                .foregroundStyle(.white.opacity(0.8))
                .position(x: model.viewSize.width / 2, y: model.viewSize.height / 2)
                .allowsHitTesting(false)
        }
    }

    // MARK: - Chrome

    private var topBar: some View {
        HStack {
            Button("Cancel", action: onCancel)
                .buttonStyle(.bordered)
            Spacer()
            Button("Skip") { onContinue(nonEmptyPrompt, nil) }
                .buttonStyle(.bordered)
        }
        .tint(.white)
        .padding()
    }

    private var bottomPanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(statusText)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(statusColor)
            if let tracking = model.trackingMessage {
                Text(tracking).font(.footnote).foregroundStyle(.secondary)
            }
            if let error = speech.errorMessage {
                Text(error).font(.footnote).foregroundStyle(.orange)
            }

            if model.status == .tapped || model.status == .lost {
                Button("Clear selection") { model.clearSelection() }
                    .font(.footnote)
            }

            HStack {
                TextField("What should I scan? e.g. \"blue mug\"", text: $model.prompt)
                    .textFieldStyle(.roundedBorder)
                    .submitLabel(.done)
                    .focused($promptFocused)
                    .autocorrectionDisabled()
                Button {
                    Task { await speech.toggle() }
                } label: {
                    Image(systemName: speech.isListening ? "stop.circle.fill" : "mic.circle.fill")
                        .font(.system(size: 34))
                        .foregroundStyle(speech.isListening ? .red : .accentColor)
                }
                .disabled(!speech.isAvailable && !speech.isListening)
                .accessibilityLabel(speech.isListening ? "Stop listening" : "Speak the object name")
            }

            Button {
                speech.stop()
                onContinue(nonEmptyPrompt, model.selected?.label)
            } label: {
                Label("Confirm object & start capture", systemImage: "camera.viewfinder")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.selected == nil)

            Text("Next, Object Capture shows its own box. Confirm the same object again there.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding()
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20))
        .padding()
    }

    private var nonEmptyPrompt: String? {
        let trimmed = model.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private var statusText: String {
        if speech.isListening { return "Listening… say the object, e.g. \"the red cup\"" }
        switch model.status {
        case .searching: return "Looking for objects… or tap the one you want"
        case .auto: return model.isCentered ? "Centred. Confirm if this is the right object" : "Best guess highlighted. Move to centre it, or tap another"
        case .matched: return model.isCentered ? "Found it and centred. Confirm to continue" : "Found \"\(model.prompt)\". Move to centre it"
        case .ambiguous: return "More than one possible match (orange). Tap the one you mean"
        case .noMatch: return "No confident match for \"\(model.prompt)\". Tap the object instead"
        case .tapped: return model.isCentered ? "Selected and centred. Confirm to continue" : "Selected. Move to centre it"
        case .lost: return "Lost the selected object. Point back at it and tap it again"
        }
    }

    private var statusColor: Color {
        switch model.status {
        case .ambiguous, .noMatch, .lost: return .orange
        case .matched, .tapped: return .green
        default: return .primary
        }
    }
}

/// RealityKit ARView running world tracking + horizontal plane detection, feeding frames to the model.
private struct ARCameraView: UIViewRepresentable {
    let model: FindObjectModel

    func makeCoordinator() -> Coordinator { Coordinator(model: model) }

    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        view.renderOptions.insert(.disableMotionBlur)
        let config = ARWorldTrackingConfiguration()
        config.planeDetection = [.horizontal]
        view.session.delegate = context.coordinator
        view.session.run(config)
        model.arView = view
        return view
    }

    func updateUIView(_ uiView: ARView, context: Context) {}

    static func dismantleUIView(_ uiView: ARView, coordinator: Coordinator) {
        // Release the camera completely before Object Capture starts its own session.
        uiView.session.delegate = nil
        uiView.session.pause()
    }

    final class Coordinator: NSObject, ARSessionDelegate {
        let model: FindObjectModel
        init(model: FindObjectModel) { self.model = model }

        // ARSession delivers delegate callbacks on the main queue (no delegateQueue set).
        func session(_ session: ARSession, didUpdate frame: ARFrame) {
            MainActor.assumeIsolated {
                model.process(frame: frame)
            }
        }
    }
}
