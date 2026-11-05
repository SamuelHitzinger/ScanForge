import RealityKit
import SwiftUI

struct LibraryView: View {
    @Environment(ProjectStore.self) private var store
    @State private var showNewScan = false
    @State private var activeScan: ScanFlowRequest?
    @State private var path: [UUID] = []

    var body: some View {
        NavigationStack(path: $path) {
            List {
                Section {
                    NavigationLink {
                        ReferenceBatchView()
                    } label: {
                        Label("Reference scans · static objects (temporary)", systemImage: "square.stack.3d.up")
                    }
                } footer: {
                    Text("Rapid numbered captures. Walk around a fixed object; original images and max-quality models stay on your PC.")
                }
                if !ObjectCaptureSession.isSupported {
                    Section {
                        Label("This device can't run Object Capture. ScanForge needs an iPhone or iPad with LiDAR (iPhone 12 Pro or newer Pro model) on iOS 18 or later.",
                              systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.orange)
                    }
                }
                if store.projects.isEmpty {
                    Section {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("No scans yet").font(.headline)
                            Text("Tap + to scan an object: put it on a table, say or tap what to scan, then walk slowly around it.")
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
                        let doomed = offsets.map { store.projects[$0] }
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
                Section {
                    NavigationLink {
                        LabView()
                    } label: {
                        Label("Sensor Lab (handheld scan experiments)", systemImage: "flask")
                    }
                } footer: {
                    Text("Records colour + depth with full metadata for testing handheld scanning on your PC.")
                }
            }
            .navigationTitle("ScanForge")
            .navigationDestination(for: UUID.self) { id in
                if store.project(id: id)?.reference != nil {
                    ReferenceBatchView()
                } else {
                ProjectDetailView(projectID: id) { project in
                    guard project.reference == nil else {
                        store.lastError = "Use Reference scans to capture the next object. Reference inputs are immutable."
                        return
                    }
                    activeScan = ScanFlowRequest(projectID: project.id, startWithFind: false, isNewProject: false)
                }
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
            NewScanSheet { project, findFirst in
                showNewScan = false
                activeScan = ScanFlowRequest(projectID: project.id, startWithFind: findFirst, isNewProject: true)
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
    let startWithFind: Bool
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
