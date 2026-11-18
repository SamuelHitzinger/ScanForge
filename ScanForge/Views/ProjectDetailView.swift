import QuickLook
import SwiftUI

struct ProjectDetailView: View {
    let projectID: UUID
    let onRescan: (ScanProject) -> Void
    @Environment(ProjectStore.self) private var store
    @Environment(\.dismiss) private var dismiss
    @State private var previewURL: URL?
    @State private var confirmDelete = false
    var body: some View {
        Group {
            if let project = store.project(id: projectID) {
                List {
                    if project.captureMode == .handheld && project.reference == nil {
                        Section { HandheldProjectActions(projectID: project.id) }
                        if let error = project.errorMessage { Text(error).foregroundStyle(.orange) }
                        // Earlier passes (a flip pass keeps the pass before it): each is sent and processed on its own.
                        ForEach(project.earlierPasses.reversed(), id: \.bundleFolder) { pass in
                            Section { HandheldProjectActions(projectID: project.id, folder: pass.bundleFolder) }
                        }
                        Section {
                            Button(project.handheld?.hasRecording == true ? "Record flip pass (object turned over)" : "Record a pass") { onRescan(project) }
                            Button("Delete scan", role: .destructive) { confirmDelete = true }
                        }
                    } else {
                        Section("Saved legacy scan") {
                            Text("This scan is read-only in v2. Original files remain in Files / ScanForge / Projects.")
                            let paths = store.paths(for: project)
                            if FileManager.default.fileExists(atPath: paths.usdz.path) {
                                Button("View saved model") { previewURL = paths.usdz }
                            }
                        }
                    }
                }
                .navigationTitle(project.name)
                .confirmationDialog("Delete this scan and all its recordings?", isPresented: $confirmDelete) {
                    Button("Delete", role: .destructive) { store.delete(project); dismiss() }
                }
            } else { ContentUnavailableView("Scan deleted", systemImage: "trash") }
        }
        .quickLookPreview($previewURL)
    }
}
