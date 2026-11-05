import RealityKit
import SwiftUI

/// Apple's guided Object Capture UI plus ScanForge's step controls.
struct CaptureView: View {
    let project: ScanProject
    let paths: ProjectPaths
    /// Called when the session reached `.completed` and has been torn down.
    let onCompleted: () -> Void
    /// `deleteFiles` is false when the session may still be writing (user forced close).
    let onCancel: (_ deleteFiles: Bool) -> Void

    @State private var model = CaptureModel()
    @State private var showPassOptions = false
    @State private var passChoiceMade = false
    @State private var awaitingFlip = false
    @State private var confirmCancel = false
    @State private var isDiscarding = false
    @State private var discardStalled = false
    @State private var exited = false
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        ZStack {
            if let session = model.session {
                ObjectCaptureView(session: session)
                    .ignoresSafeArea()
            } else {
                Color.black.ignoresSafeArea()
                ProgressView("Starting camera…").tint(.white).foregroundStyle(.white)
            }

            VStack(spacing: 12) {
                topBar
                if !model.feedbackMessages.isEmpty {
                    VStack(spacing: 4) {
                        ForEach(model.feedbackMessages, id: \.self) { Text($0) }
                    }
                    .font(.footnote.weight(.semibold))
                    .padding(10)
                    .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
                    .foregroundStyle(.white)
                }
                Spacer()
                if awaitingFlip {
                    flipPanel
                } else if isDiscarding {
                    VStack(spacing: 10) {
                        ProgressView("Discarding…").tint(.white).foregroundStyle(.white)
                        if discardStalled {
                            hint("The camera is taking a while to stop. You can keep waiting, or close now. The partial photos are then kept so nothing is deleted while it may still be writing.")
                            Button("Close anyway") {
                                leaveOnce { model.tearDown(); onCancel(false) }
                            }
                            .buttonStyle(.bordered).tint(.white)
                        }
                    }
                } else {
                    bottomControls
                }
            }
            .padding()
        }
        .task {
            // Give the previous ARSession (Find step) a moment to release the camera.
            do {
                try await Task.sleep(for: .milliseconds(project.reference == nil ? 400 : 1000))
            } catch {
                return // view went away during the delay
            }
            guard !Task.isCancelled, !exited, !isDiscarding else { return }
            if project.reference != nil && scenePhase != .active {
                leaveOnce { model.tearDown(); onCancel(true) }
                return
            }
            model.start(imagesDirectory: paths.images, checkpointDirectory: paths.checkpoint,
                        overCapture: project.captureForPC)
        }
        .onChange(of: model.state) { _, newState in
            if isDiscarding {
                // Apple: after cancel() the session ends in .failed; only then tear down.
                switch newState {
                case .failed, .completed: exitDiscarded()
                default: break
                }
                return
            }
            if case .completed = newState {
                leaveOnce { model.tearDown(); onCompleted() }
            }
        }
        .onChange(of: model.passCompleted) { _, completed in
            if completed { presentPassOptions() }
        }
        .onChange(of: showPassOptions) { _, shown in
            // Dialog dismissed without a choice: continue the current pass.
            if !shown && !passChoiceMade { model.resume() }
        }
        .confirmationDialog("Pass \(model.passNumber) complete", isPresented: $showPassOptions,
                            titleVisibility: .visible) {
            if model.canFlip && project.reference == nil {
                Button("Flip object and scan the underside") {
                    passChoiceMade = true
                    awaitingFlip = true // stays paused while the object is moved
                }
            }
            Button("Another pass from a different height") {
                passChoiceMade = true
                model.anotherPass()
            }
            Button("Finish capture") {
                passChoiceMade = true
                model.finishCapture()
            }
        } message: {
            Text(project.reference != nil
                 ? "Leave the object fixed. Walk around it at another height. Reference captures never flip or rotate the object."
                 : model.canFlip
                 ? "For the most complete model: flip the object onto its side and do another pass. Keep it rigid and don't let it roll."
                 : "This object is hard to stitch after flipping. Do another pass higher or lower instead.")
        }
        .confirmationDialog("Discard this capture?", isPresented: $confirmCancel, titleVisibility: .visible) {
            Button("Discard", role: .destructive) { discard() }
        }
        .statusBarHidden()
        .persistentSystemOverlays(.hidden)
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
        .onChange(of: scenePhase) { _, phase in
            if project.reference != nil && phase == .background && !exited && !isDiscarding {
                // Finish commits asynchronously. Locking after Finish must not turn a completed capture into a discard.
                guard !model.finishRequested else { return }
                switch model.state {
                case .finishing, .completed: break
                default: discard()
                }
            }
        }
    }

    private var topBar: some View {
        HStack {
            Button("Cancel") { confirmCancel = true }
                .buttonStyle(.bordered)
                .tint(.white)
            Spacer()
            if let prompt = project.prompt {
                Label(prompt, systemImage: "scope")
                    .font(.footnote.weight(.semibold))
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .background(.black.opacity(0.55), in: Capsule())
                    .foregroundStyle(.white)
            }
            Spacer()
            if case .capturing = model.state {
                Text(shotCounter)
                    .font(.footnote.monospacedDigit().weight(.semibold))
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .background(.black.opacity(0.55), in: Capsule())
                    .foregroundStyle(.white)
            }
        }
    }

    private var shotCounter: String {
        let max = model.maxOnDeviceImages
        return max > 0 ? "\(model.shotsTaken)/\(max)" : "\(model.shotsTaken)"
    }

    @ViewBuilder
    private var bottomControls: some View {
        VStack(spacing: 10) {
            switch model.state {
            case .initializing:
                hint("Starting…")
            case .ready:
                hint("Put the object in the centre of the screen, about 30–60 cm away.")
                Button { model.startDetecting() } label: {
                    Label("Detect object", systemImage: "viewfinder").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
            case .detecting:
                hint("Check the box hugs only your object (drag its edges to adjust). The table is excluded automatically.")
                HStack {
                    Button("Reset box") { model.resetDetection() }
                        .buttonStyle(.bordered).tint(.white)
                    Button { model.startCapturing() } label: {
                        Label("Start capture", systemImage: "record.circle").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                }
            case .capturing:
                hint("Walk slowly all the way around. Keep the object filling much of the frame. Pass \(model.passNumber).")
                HStack {
                    Button("Pass options") { presentPassOptions() }
                        .buttonStyle(.bordered).tint(.white)
                    Button { model.finishCapture() } label: {
                        Label("Finish", systemImage: "checkmark.circle").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.shotsTaken < 20)
                }
            case .finishing:
                ProgressView("Saving images…").tint(.white).foregroundStyle(.white)
            case .completed:
                ProgressView().tint(.white)
            case .failed(let error):
                hint("Capture failed: \(error.localizedDescription)")
                Button("Close") {
                    leaveOnce { model.tearDown(); onCancel(true) }
                }
                .buttonStyle(.borderedProminent)
            @unknown default:
                EmptyView()
            }
        }
    }

    private var flipPanel: some View {
        VStack(spacing: 10) {
            hint("Capture is paused. Turn the object onto its side so the bottom is visible. Keep it in the same spot and don't squash or deform it.")
            HStack {
                Button("Back") {
                    awaitingFlip = false
                    model.resume()
                }
                .buttonStyle(.bordered).tint(.white)
                Button {
                    awaitingFlip = false
                    model.flipDone()
                } label: {
                    Label("I've flipped it", systemImage: "arrow.uturn.down.circle").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
            }
        }
    }

    // MARK: - Flow helpers

    private func presentPassOptions() {
        guard !awaitingFlip, !showPassOptions else { return }
        model.pause()
        passChoiceMade = false
        showPassOptions = true
    }

    /// Runs the exit action once (state changes and timeouts can race).
    private func leaveOnce(_ action: () -> Void) {
        guard !exited else { return }
        exited = true
        action()
    }

    private func discard() {
        isDiscarding = true
        awaitingFlip = false // discard UI takes over from the flip panel
        if model.session == nil {
            exitDiscarded()
            return
        }
        if case .failed = model.state {
            exitDiscarded()
            return
        }
        model.cancel()
        Task {
            // Never tear down on a timer (Apple: only after .failed). Just offer a way out.
            try? await Task.sleep(for: .seconds(8))
            if !exited { discardStalled = true }
        }
    }

    private func exitDiscarded() {
        leaveOnce {
            model.tearDown()
            onCancel(true)
        }
    }

    private func hint(_ text: String) -> some View {
        Text(text)
            .font(.subheadline.weight(.medium))
            .multilineTextAlignment(.center)
            .padding(12)
            .frame(maxWidth: .infinity)
            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 14))
            .foregroundStyle(.white)
    }
}
