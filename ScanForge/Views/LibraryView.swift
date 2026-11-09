import SwiftUI

struct LibraryView: View {
    @Environment(ProjectStore.self) private var store
    @State private var showNewScan = false
    @State private var activeScan: ScanFlowRequest?
    @State private var path: [UUID] = []

    var body: some View {
        NavigationStack(path: $path) {
            List {
                if store.projects.isEmpty {
                    Section {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("No scans yet").font(.headline)
                            Text("Tap + to record a handheld RGB-D scan. Tap the target and complete preparation before recording.")
                                .foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 8)
                    }
                }
                Section {
                    ForEach(store.projects) { project in
                        NavigationLink(value: project.id) {
                            ProjectRow(project: project, thumbnail: store.paths(for: project).thumbnail)
                        }
                    }
                    .onDelete { offsets in
                        let doomed = offsets.map { store.projects[$0] }.filter { $0.captureMode == .handheld && $0.reference == nil }
                        for project in doomed { store.delete(project) }
                    }
                }
                Section {
                    NavigationLink {
                        TipsView()
                    } label: {
                        Label("How to get the most accurate scans", systemImage: "lightbulb")
                    }
                }
            }
            .navigationTitle("ScanForge")
            .navigationDestination(for: UUID.self) { id in
                ProjectDetailView(projectID: id) { project in
                    guard project.captureMode == .handheld && project.reference == nil else { return }
                    activeScan = ScanFlowRequest(projectID: project.id, isNewProject: false)
                }
            }
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Button { showNewScan = true } label: { Image(systemName: "plus") }
                        .accessibilityLabel("New scan")
                }
            }
            .refreshable { store.reload() }
        }
        .sheet(isPresented: $showNewScan) {
            NewScanSheet { project in
                showNewScan = false
                activeScan = ScanFlowRequest(projectID: project.id, isNewProject: true)
            }
        }
        .fullScreenCover(item: $activeScan) { request in
            ScanFlowView(request: request) { finishedID in
                activeScan = nil
                if let finishedID { path = [finishedID] }
            }
        }
        .alert("Error", isPresented: Binding(get: { store.lastError != nil },
                                             set: { if !$0 { store.lastError = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(store.lastError ?? "")
        }
    }
}

struct ScanFlowRequest: Identifiable {
    let projectID: UUID
    /// Abandoning a brand-new project deletes it; re-scans of existing projects are kept.
    let isNewProject: Bool
    var id: UUID { projectID }
}

private struct ProjectRow: View {
    let project: ScanProject
    let thumbnail: URL

    var body: some View {
        HStack(spacing: 12) {
            Group {
                if let image = UIImage(contentsOfFile: thumbnail.path) {
                    Image(uiImage: image).resizable().scaledToFit()
                } else {
                    Image(systemName: "cube").font(.title2).foregroundStyle(.secondary)
                }
            }
            .frame(width: 56, height: 56)
            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))

            VStack(alignment: .leading, spacing: 2) {
                Text(project.name).font(.headline)
                Text(statusText).font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var statusText: String {
        if project.captureMode == .handheld { return "Handheld — processed on your PC" }
        let date = project.createdAt.formatted(date: .abbreviated, time: .shortened)
        switch project.status {
        case .new: return "Not captured · \(date)"
        case .captured: return "\(project.imageCount) images, model not built · \(date)"
        case .reconstructing: return "Building… · \(date)"
        case .ready: return "Model ready · \(date)"
        case .failed: return "Failed · \(date)"
        }
    }
}
