import QuickLook
import SwiftUI

struct ProjectDetailView: View {
    let projectID: UUID
    /// Ask the library to (re)run the capture flow for this project.
    let onRescan: (ScanProject) -> Void

    @Environment(ProjectStore.self) private var store
    @Environment(\.dismiss) private var dismiss
    @State private var previewURL: URL?
    @State private var shareItem: ShareItem?
    @State private var showReconstruct = false
    @State private var busyMessage: String?
    @State private var exportError: String?
    @State private var exportNote: String?
    @State private var includeMasks = false
    @State private var includeOriginals = true
    @State private var confirmDelete = false
    @State private var confirmRescan = false
    @State private var exportTask: Task<Void, Never>?
    @State private var pcConfig: PCServerConfig? = PCServerConfig.load()
    @State private var showPCSetup = false
    @State private var sentJobURL: URL?
    @Environment(\.openURL) private var openURL

    var body: some View {
        Group {
            if let project = store.project(id: projectID) {
                if project.captureMode == .handheld { handheldContent(project) }
                else { content(project) }
            } else {
                ContentUnavailableView("Scan deleted", systemImage: "trash")
            }
        }
        .quickLookPreview($previewURL)
        .sheet(item: $shareItem) { item in
            ActivityView(items: [item.url]).ignoresSafeArea()
        }
        .overlay {
            if let busyMessage {
                ZStack {
                    Color.black.opacity(0.35).ignoresSafeArea()
                    VStack(spacing: 12) {
                        ProgressView()
                        Text(busyMessage).font(.subheadline).multilineTextAlignment(.center)
                        Button("Cancel") { exportTask?.cancel() }
                    }
                    .padding(24)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
                }
            }
        }
        .sheet(isPresented: $showPCSetup) {
            PCServerSetupView(config: $pcConfig)
        }
        .alert("Sent to your PC", isPresented: Binding(get: { sentJobURL != nil },
                                                       set: { if !$0 { sentJobURL = nil } })) {
            Button("Follow progress") {
                if let sentJobURL { openURL(sentJobURL) }
            }
            Button("OK", role: .cancel) {}
        } message: {
            Text("Your PC is building the full-detail model. You'll confirm the object and download the result in the ScanForge web app.")
        }
        .alert("Export failed", isPresented: Binding(get: { exportError != nil },
                                                     set: { if !$0 { exportError = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(exportError ?? "") }
    }

    @ViewBuilder
    private func content(_ project: ScanProject) -> some View {
        let paths = store.paths(for: project)
        let hasModel = FileManager.default.fileExists(atPath: paths.usdz.path)
        List {
            Section {
                if hasModel {
                    Button { previewURL = paths.usdz } label: {
                        HStack {
                            Thumbnail(url: paths.thumbnail)
                            VStack(alignment: .leading) {
                                Text("View in 3D / AR").font(.headline)
                                Text("AR mode places the model at real size").font(.caption).foregroundStyle(.secondary)
                            }
                        }
                    }
                } else {
                    Label(statusLine(project), systemImage: "cube.transparent")
                }
                if let prompt = project.prompt {
                    LabeledContent("Target", value: prompt)
                }
                LabeledContent("Images", value: "\(paths.capturedImages().count)")
                if let d = project.dimensions, d.count == 3 {
                    LabeledContent("Size (approx.)", value: dimensionText(d))
                }
                if let error = project.errorMessage {
                    Text(error).font(.footnote).foregroundStyle(.red)
                }
            } footer: {
                if project.dimensions != nil {
                    Text("Width × depth × height from the on-device model. Check against a real measurement before relying on it.")
                }
            }

            if !paths.capturedImages().isEmpty {
                Section("Model") {
                    Button {
                        showReconstruct = true
                    } label: {
                        Label(hasModel ? "Rebuild on this iPhone" : "Build 3D model on this iPhone", systemImage: "hammer")
                    }
                }
            }

            if hasModel {
                Section {
                    Button { shareItem = ShareItem(url: paths.usdz) } label: {
                        Label("USDZ (textured, Apple / web / Blender)", systemImage: "square.and.arrow.up")
                    }
                    if project.hasOBJ, FileManager.default.fileExists(atPath: paths.objFolder.path) {
                        Button { exportOBJ(project, paths) } label: {
                            Label("OBJ + textures (zip)", systemImage: "square.and.arrow.up")
                        }
                    }
                    ForEach(MeshExporter.Format.allCases) { format in
                        Button { exportMesh(project, paths, format) } label: {
                            Label(format.title, systemImage: "square.and.arrow.up")
                        }
                    }
                } header: {
                    Text("Download model")
                } footer: {
                    Text(exportNote ?? "STL/PLY are geometry only (no texture), in millimetres with Z up. Inspect the mesh before 3D printing.")
                }
            }

            if !paths.capturedImages().isEmpty {
                Section {
                    if let pcConfig {
                        Button { sendToPC(project, paths, pcConfig) } label: {
                            Label("Send to my PC (ScanForge server)", systemImage: "arrow.up.forward.app")
                        }
                        Button("Change PC connection") { showPCSetup = true }
                            .font(.footnote)
                    } else {
                        Button { showPCSetup = true } label: {
                            Label("Connect my PC (ScanForge server)…", systemImage: "link")
                        }
                    }
                    Toggle("Include automatic masks", isOn: $includeMasks)
                    Toggle("Include original HEIC files", isOn: $includeOriginals)
                    Button { exportForPC(project, paths) } label: {
                        Label("Export for PC (RealityScan)", systemImage: "desktopcomputer")
                    }
                } header: {
                    Text("Maximum accuracy")
                } footer: {
                    Text("The iPhone builds a simplified model (under 50k triangles). For full detail, send the photos to the ScanForge server on your PC: it isolates the object, reconstructs at full detail and uses the iPhone's tracking for real-world scale. Or export a zip for RealityScan.")
                }
            }

            Section {
                Button { confirmRescan = true } label: {
                    Label(paths.capturedImages().isEmpty ? "Capture" : "Re-scan", systemImage: "camera.viewfinder")
                }
                Button(role: .destructive) { confirmDelete = true } label: {
                    Label("Delete scan", systemImage: "trash")
                }
            }
        }
        .navigationTitle(project.name)
        .navigationBarTitleDisplayMode(.inline)
        .sheet(isPresented: $showReconstruct) {
            NavigationStack {
                ReconstructionView(project: project, paths: paths, onLater: { showReconstruct = false }) { _ in
                    showReconstruct = false
                }
            }
        }
        .confirmationDialog("Delete \"\(project.name)\"?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) {
                store.delete(project)
                dismiss()
            }
        }
        .confirmationDialog(paths.capturedImages().isEmpty ? "Start capture?" : "Re-scan replaces the existing photos and model.",
                            isPresented: $confirmRescan, titleVisibility: .visible) {
            Button(paths.capturedImages().isEmpty ? "Start" : "Re-scan", role: paths.capturedImages().isEmpty ? nil : .destructive) {
                onRescan(project)
            }
        }
    }

    private func handheldContent(_ project: ScanProject) -> some View {
        List {
            Section { HandheldProjectActions(projectID: project.id) }
            if let error = project.errorMessage { Section { Text(error).foregroundStyle(.orange) } }
            Section {
                Button("Retake") { onRescan(project) }
                Button("Delete scan", role: .destructive) { confirmDelete = true }
            }
        }
        .navigationTitle(project.name)
        .confirmationDialog("Delete this scan, all its recordings and upload archives?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) { store.delete(project); dismiss() }
        }
    }

    // MARK: - Exports

    private func exportOBJ(_ project: ScanProject, _ paths: ProjectPaths) {
        runExport("Packing OBJ…") {
            let zip = paths.exports.appendingPathComponent("\(Self.fileSafe(project.name))_OBJ.zip")
            try FileManager.default.createDirectory(at: paths.exports, withIntermediateDirectories: true)
            try PCExporter.zip(folder: paths.objFolder, to: zip)
            return zip
        }
    }

    private func exportMesh(_ project: ScanProject, _ paths: ProjectPaths, _ format: MeshExporter.Format) {
        runExport("Writing \(format.rawValue.uppercased())…") {
            let (url, size) = try MeshExporter.export(usdz: paths.usdz, format: format, to: paths.exports,
                                                      baseName: Self.fileSafe(project.name))
            await MainActor.run {
                exportNote = String(format: "Last %@ export verified: %.1f × %.1f × %.1f mm (X × Y × Z).",
                                    format.rawValue.uppercased(), size.x, size.y, size.z)
            }
            return url
        }
    }

    private func exportForPC(_ project: ScanProject, _ paths: ProjectPaths) {
        let options = PCExporter.Options(includeMasks: includeMasks, includeOriginals: includeOriginals)
        runExport("Preparing photos for PC…") {
            try await PCExporter.export(project: project, paths: paths, options: options) { fraction, message in
                await MainActor.run {
                    busyMessage = "Preparing photos for PC…\n\(message) (\(Int(fraction * 100))%)"
                }
            }
        }
    }

    private func sendToPC(_ project: ScanProject, _ paths: ProjectPaths, _ config: PCServerConfig) {
        let options = PCExporter.Options(includeMasks: false, includeOriginals: false)
        busyMessage = "Packing photos…"
        exportTask = Task {
            do {
                let zip = try await Self.runOffMain {
                    try await PCExporter.export(project: project, paths: paths, options: options) { fraction, message in
                        await MainActor.run { busyMessage = "Packing photos…\n\(message) (\(Int(fraction * 100))%)" }
                    }
                }
                let client = PCServerClient(config: config)
                let (_, url) = try await client.send(zip: zip, name: project.name, prompt: project.prompt) { fraction in
                    Task { @MainActor in busyMessage = "Sending to your PC… \(Int(fraction * 100))%" }
                }
                try? FileManager.default.removeItem(at: zip)
                busyMessage = nil
                sentJobURL = url
            } catch is CancellationError {
                busyMessage = nil
            } catch {
                busyMessage = nil
                exportError = error.localizedDescription
            }
        }
    }

    private func runExport(_ message: String, _ work: @escaping @Sendable () async throws -> URL) {
        busyMessage = message
        exportTask = Task {
            do {
                let url = try await Self.runOffMain(work)
                busyMessage = nil
                shareItem = ShareItem(url: url)
            } catch is CancellationError {
                busyMessage = nil
            } catch {
                busyMessage = nil
                exportError = error.localizedDescription
            }
        }
    }

    /// Nonisolated async: runs the export off the main actor but in the same task, so
    /// cancelling `exportTask` reaches the work (PCExporter checks for cancellation).
    nonisolated private static func runOffMain(_ work: @Sendable () async throws -> URL) async throws -> URL {
        try await work()
    }

    // MARK: - Formatting

    private func statusLine(_ project: ScanProject) -> String {
        switch project.status {
        case .new: return "Not captured yet"
        case .captured: return "Photos captured. Build the model below"
        case .reconstructing: return "Building…"
        case .ready: return "Model ready"
        case .failed: return "Reconstruction failed"
        }
    }

    private func dimensionText(_ d: [Float]) -> String {
        // USD is Y-up: x = width, z = depth, y = height.
        String(format: "%.1f × %.1f × %.1f cm", d[0] * 100, d[2] * 100, d[1] * 100)
    }

    nonisolated static func fileSafe(_ name: String) -> String {
        name.replacingOccurrences(of: "[^A-Za-z0-9_-]+", with: "_", options: .regularExpression)
    }
}

struct ShareItem: Identifiable {
    let url: URL
    var id: String { url.path }
}

private struct Thumbnail: View {
    let url: URL
    var body: some View {
        Group {
            if let image = UIImage(contentsOfFile: url.path) {
                Image(uiImage: image).resizable().scaledToFit()
            } else {
                Image(systemName: "cube.fill").font(.title).foregroundStyle(.tint)
            }
        }
        .frame(width: 72, height: 72)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }
}
