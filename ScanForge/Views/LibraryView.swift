import SwiftUI

struct LibraryView: View {
    @Environment(ProjectStore.self) private var store
    @State private var activeScan: ScanFlowRequest?
    @State private var path: [UUID] = []
    @State private var config = PCServerConfig.load()
    @State private var showSetup = false

    var body: some View {
        NavigationStack(path: $path) {
            List {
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
            .overlay { if store.projects.isEmpty { ContentUnavailableView("No scans", systemImage: "cube") } }
            .navigationTitle("ScanForge")
            .navigationDestination(for: UUID.self) { id in
                ProjectDetailView(projectID: id) { project in
                    guard project.captureMode == .handheld && project.reference == nil else { return }
                    activeScan = ScanFlowRequest(projectID: project.id, isNewProject: false)
                }
            }
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button { config = PCServerConfig.load(); showSetup = true } label: {
                        Image(systemName: config == nil ? "desktopcomputer.trianglebadge.exclamationmark" : "desktopcomputer")
                    }
                    .accessibilityLabel("PC")
                }
                ToolbarItem(placement: .primaryAction) {
                    Button(action: newScan) { Image(systemName: "plus") }
                        .accessibilityLabel("New scan")
                }
            }
            .refreshable { store.reload() }
            // Pairing can also change from a pass's Send button; reread it whenever the library shows again.
            .onAppear { config = PCServerConfig.load() }
        }
        .sheet(isPresented: $showSetup) { PCServerSetupView(config: $config) }
        .fullScreenCover(item: $activeScan, onDismiss: { config = PCServerConfig.load() }) { request in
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

    /// A new handheld scan named by date; abandoning it before recording deletes it (ScanFlowView).
    private func newScan() {
        let project = ScanProject(name: "Scan \(Date().formatted(date: .abbreviated, time: .shortened))", prompt: nil,
                                  lowTexture: false, captureForPC: false, captureMode: .handheld)
        do {
            try store.create(project)
            activeScan = ScanFlowRequest(projectID: project.id, isNewProject: true)
        } catch {
            store.lastError = "Couldn't create scan: \(error.localizedDescription)"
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
                if let status = statusText { Text(status).font(.caption).foregroundStyle(.secondary) }
            }
        }
    }

    /// Handheld: number of passes when there are several. Legacy scans keep their saved status.
    private var statusText: String? {
        if project.captureMode == .handheld {
            return project.allPasses.count > 1 ? "\(project.allPasses.count) passes" : nil
        }
        switch project.status {
        case .new: return "Legacy · not captured"
        case .captured: return "Legacy · \(project.imageCount) images"
        case .reconstructing: return "Legacy · building"
        case .ready: return "Legacy · model"
        case .failed: return "Legacy · failed"
        }
    }
}
