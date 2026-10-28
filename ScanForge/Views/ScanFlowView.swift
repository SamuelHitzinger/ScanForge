import SwiftUI

/// Find object (optional) → Object Capture → on-device reconstruction.
struct ScanFlowView: View {
    let request: ScanFlowRequest
    /// Called with the project id to open (or nil if the scan was abandoned).
    let onFinish: (_ projectID: UUID?) -> Void

    private enum Step { case find, handoff, capture, reconstruct }

    @Environment(ProjectStore.self) private var store
    @State private var step: Step

    init(request: ScanFlowRequest, onFinish: @escaping (_ projectID: UUID?) -> Void) {
        self.request = request
        self.onFinish = onFinish
        _step = State(initialValue: request.startWithFind ? .find : .handoff)
    }

    var body: some View {
        Group {
            if let project = store.project(id: request.projectID) {
                let paths = store.paths(for: project)
                if project.captureMode == .handheld {
                    HandheldCaptureView(projectID: project.id, store: store) {
                        let current = store.project(id: project.id) ?? project
                        abandon(current, allowDelete: current.handheld == nil)
                    }
                } else {
                    switch step {
                    case .find:
                        FindObjectView { prompt, label in
                            var updated = project
                            updated.prompt = prompt ?? label
                            store.update(updated)
                            step = .handoff
                        } onCancel: {
                            abandon(project)
                        }
                    case .handoff:
                        // A beat between tearing down the Find ARSession and starting Object Capture.
                        VStack(spacing: 16) {
                            ProgressView()
                            Text("Starting Object Capture…").font(.headline)
                            Text("You'll see a box around the object in the centre. Make sure it's the object you want.")
                                .font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
                        }
                        .padding()
                        .task {
                            prepareCaptureDirectories(project)
                            try? await Task.sleep(for: .milliseconds(600))
                            step = .capture
                        }
                    case .capture:
                        CaptureView(project: project, paths: paths) {
                            var updated = store.project(id: project.id) ?? project
                            updated.status = .captured
                            updated.imageCount = paths.capturedImages().count
                            store.update(updated)
                            step = .reconstruct
                        } onCancel: { deleteFiles in
                            abandon(project, allowDelete: deleteFiles)
                        }
                    case .reconstruct:
                        NavigationStack {
                            ReconstructionView(project: store.project(id: project.id) ?? project, paths: paths,
                                               onLater: { onFinish(project.id) }) { finished in
                                onFinish(finished.id)
                            }
                        }
                    }
                }
            } else {
                Button("Close") { onFinish(nil) }
            }
        }
    }

    /// Object Capture needs empty Images/ and Checkpoint/ folders.
    private func prepareCaptureDirectories(_ project: ScanProject) {
        let paths = store.paths(for: project)
        let images = paths.capturedImages()
        let checkpointContents = (try? FileManager.default.contentsOfDirectory(atPath: paths.checkpoint.path)) ?? []
        if !images.isEmpty || !checkpointContents.isEmpty {
            do {
                try store.resetCapture(project)
            } catch {
                store.lastError = "Couldn't clear old capture data: \(error.localizedDescription)"
            }
        }
    }

    private func abandon(_ project: ScanProject, allowDelete: Bool = true) {
        let current = store.project(id: project.id) ?? project
        if allowDelete && request.isNewProject && current.status == .new {
            store.delete(current)
            onFinish(nil)
        } else {
            onFinish(current.id)
        }
    }
}
