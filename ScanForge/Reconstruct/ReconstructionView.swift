import SwiftUI

struct ReconstructionView: View {
    let project: ScanProject
    let paths: ProjectPaths
    /// Leave without building (only offered while nothing is running).
    var onLater: (() -> Void)? = nil
    let onDone: (_ project: ScanProject) -> Void

    @Environment(ProjectStore.self) private var store
    @State private var model = ReconstructionModel()
    @State private var includeOBJ = true

    var body: some View {
        VStack(spacing: 20) {
            Spacer()
            Image(systemName: "cube.transparent")
                .font(.system(size: 64))
                .foregroundStyle(.tint)
                .symbolEffect(.pulse, isActive: model.isBusy)

            Text(project.name).font(.title2.bold())
            Text("\(paths.capturedImages().count) images captured")
                .foregroundStyle(.secondary)

            switch model.phase {
            case .idle:
                Toggle("Also create OBJ (+ textures)", isOn: $includeOBJ)
                    .padding(.horizontal)
                Button {
                    start()
                } label: {
                    Label("Build 3D model on this iPhone", systemImage: "hammer").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                Text("Usually takes a few minutes. Keep ScanForge open and the phone cool. Plug in if you can.")
                    .font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
            case .running:
                ProgressView(value: model.progress) {
                    Text(model.stage)
                } currentValueLabel: {
                    Text("\(Int(model.progress * 100))%")
                }
                Button("Cancel", role: .cancel) { model.cancel() }
                Text("Don't leave the app. iOS stops GPU work in the background.")
                    .font(.footnote).foregroundStyle(.secondary)
            case .cancelling:
                ProgressView("Cancelling…")
            case .finished:
                Label("Model ready", systemImage: "checkmark.seal.fill").foregroundStyle(.green)
            case .failed(let message):
                Text(message).foregroundStyle(.red).multilineTextAlignment(.center)
                Button("Try again") { start() }.buttonStyle(.borderedProminent)
                Button("Back to library") { finish(status: .captured, error: message) }
            case .cancelled:
                Text("Cancelled.").foregroundStyle(.secondary)
                Button("Try again") { start() }.buttonStyle(.borderedProminent)
                Button("Back to library") { finish(status: .captured, error: nil) }
            }

            if !model.warnings.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(Array(model.warnings.suffix(8).enumerated()), id: \.offset) { _, warning in
                            Label(warning, systemImage: "exclamationmark.triangle")
                                .font(.caption)
                                .foregroundStyle(.orange)
                        }
                    }
                }
                .frame(maxHeight: 140)
            }
            Spacer()
        }
        .padding()
        .onChange(of: model.phase) { _, phase in
            if phase == .finished { finish(status: .ready, error: nil) }
        }
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
            if !model.isBusy { restoreStatusIfNeeded() }
        }
        .interactiveDismissDisabled(model.isBusy)
        .toolbar {
            if let onLater, !model.isBusy {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Later") {
                        restoreStatusIfNeeded()
                        onLater()
                    }
                }
            }
        }
    }

    private func start() {
        var updated = store.project(id: project.id) ?? project
        updated.status = .reconstructing
        store.update(updated)
        model.run(paths: paths, lowTexture: project.lowTexture, includeOBJ: includeOBJ)
    }

    /// Leaving without a finished run must not leave the project marked "reconstructing".
    private func restoreStatusIfNeeded() {
        guard var updated = store.project(id: project.id), updated.status == .reconstructing else { return }
        updated.status = FileManager.default.fileExists(atPath: paths.usdz.path) ? .ready : .captured
        store.update(updated)
    }

    private func finish(status: ScanProject.Status, error: String?) {
        var updated = store.project(id: project.id) ?? project
        // A failed/cancelled rebuild leaves the previous model in place.
        let keepsOldModel = status != .ready && FileManager.default.fileExists(atPath: paths.usdz.path)
        updated.status = keepsOldModel ? .ready : status
        updated.errorMessage = error
        updated.imageCount = paths.capturedImages().count
        if status == .ready {
            updated.hasOBJ = model.objReady
            updated.dimensions = ReconstructionModel.modelDimensions(usdz: paths.usdz)
            ThumbnailMaker.makeThumbnail(for: paths.usdz, to: paths.thumbnail)
        }
        store.update(updated)
        onDone(updated)
    }
}
