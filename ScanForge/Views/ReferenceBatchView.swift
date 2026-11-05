import RealityKit
import SwiftUI

/// Temporary section, deliberately bypasses Find and reduced on-device reconstruction.
struct ReferenceBatchView: View {
    @Environment(ProjectStore.self) private var store
    @Environment(ReferenceBatchModel.self) private var queue
    @Environment(\.openURL) private var openURL
    @Environment(\.scenePhase) private var scenePhase
    @State private var config = PCServerConfig.load()
    @State private var showSetup = false
    @State private var label = ""
    @State private var reserving = false
    @State private var capture: ScanProject?
    @State private var rows: [PCReferenceRow] = []
    @State private var serverStatus = "Checking PC…"
    @State private var error: String?
    @State private var reservationTask: Task<Void, Never>?
    @State private var incompleteToRemove: ScanProject?

    private var local: [ScanProject] { store.projects.filter { $0.reference != nil } }

    var body: some View {
        List {
            Section("Temporary reference dataset") {
                Text("Leave the object STATIC on a table. Walk around it at several heights. Do not rotate or flip it.")
                Text("Original full-resolution images → PC at max quality. No reduced iPhone build. Save, then capture the next object while uploads and PC jobs queue.")
                    .font(.footnote).foregroundStyle(.secondary)
                Button(config == nil ? "Connect PC once" : "PC connection settings") { showSetup = true }
                Text(serverStatus).font(.caption).foregroundStyle(.secondary)
            }
            Section("Next object · automatic numbering") {
                TextField("Optional label (e.g. blue mug)", text: $label)
                Button(reserving ? "Reserving object…" : "Capture next object") { start() }
                    .disabled(reserving || config == nil || queue.cameraNeedsRestart || !ObjectCaptureSession.isSupported)
                if queue.cameraNeedsRestart {
                    Text("The camera did not confirm it stopped. Quit and reopen ScanForge before the next capture. Partial files are kept.").foregroundStyle(.orange)
                }
                if reserving { Button("Cancel connection wait") { reservationTask?.cancel() } }
                if let error { Text(error).foregroundStyle(.red) }
            }
            Section {
                Text(queue.message.isEmpty ? "Uploads resume while ScanForge is open." : queue.message).font(.caption)
                Button("Retry pending uploads") { queue.retry(store: store) }
                ForEach(local) { project in
                    VStack(alignment: .leading, spacing: 5) {
                        Text(project.name).font(.headline)
                        Text(localStatus(project)).font(.caption).foregroundStyle(.secondary)
                        if let issue = project.reference?.uploadError { Text(issue).font(.caption).foregroundStyle(.red) }
                        if project.reference?.state == .reserved {
                            Button("Resume this reservation") { start(existing: project) }.disabled(reserving || queue.cameraNeedsRestart)
                        }
                        if project.reference?.state == .uploaded && queue.busyID != project.id {
                            Button("Remove verified iPhone copy", role: .destructive) { removeLocal(project) }
                        }
                        if (project.reference?.state == .cancelled || project.reference?.state == .interrupted) &&
                            project.reference?.abandonReported == true && !queue.cameraNeedsRestart {
                            Button("Remove incomplete iPhone copy", role: .destructive) { incompleteToRemove = project }
                        }
                    }
                }
            } header: {
                Text("On this iPhone · \(local.count) objects")
            } footer: {
                Text("Keep the app open for uploads. Locking or switching apps pauses work; reopening resumes it. Interrupted/cancelled captures stay local and are never uploaded as complete. Start a new numbered object to retake.")
            }
            Section("Shared PC collection · \(rows.count) objects") {
                Button("Open catalog / review / retry on PC") { openCatalog() }.disabled(config == nil)
                ForEach(rows) { row in
                    VStack(alignment: .leading, spacing: 4) {
                        Text(row.name).font(.headline)
                        Text("\(row.status) · \(Int(row.progress * 100))% · \(row.stage_text ?? "")").font(.caption)
                        if let issue = row.error { Text(issue).font(.caption).foregroundStyle(.red) }
                        ForEach(row.warnings, id: \.self) { Text($0).font(.caption).foregroundStyle(.orange) }
                    }
                }
            }
        }
        .navigationTitle("Reference scans")
        .confirmationDialog("Remove this incomplete capture from the iPhone?", isPresented: Binding(
            get: { incompleteToRemove != nil }, set: { if !$0 { incompleteToRemove = nil } }), titleVisibility: .visible) {
            Button("Remove partial photos", role: .destructive) {
                if let project = incompleteToRemove, !queue.cameraNeedsRestart,
                   store.activeReferenceProjectID != project.id, queue.busyID != project.id {
                    do {
                        try FileManager.default.removeItem(at: store.paths(for: project).root)
                        store.reload()
                    } catch { self.error = error.localizedDescription }
                }
                incompleteToRemove = nil
            }
        } message: { Text("This capture was not uploaded as a completed reference. Its partial photos will be deleted; its cancelled PC reservation and number remain.") }
        .sheet(isPresented: $showSetup, onDismiss: { config = PCServerConfig.load(); queue.resume(store: store) }) {
            PCServerSetupView(config: $config)
        }
        .fullScreenCover(item: $capture, onDismiss: { store.activeReferenceProjectID = nil }) { project in
            CaptureView(project: project, paths: store.paths(for: project)) {
                do { try queue.completeCapture(id: project.id, store: store) }
                catch { self.error = "Saving capture failed: \(error.localizedDescription). Photos are retained; reopen this section to recover completed captures." }
                capture = nil
            } onCancel: { safeToRelease in
                if !safeToRelease { queue.cameraNeedsRestart = true }
                if var current = store.project(id: project.id) {
                    current.reference?.state = .cancelled
                    do { try store.save(current) } catch { self.error = error.localizedDescription }
                }
                capture = nil // retain partial files, including when camera cancellation stalled
            }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active { reservationTask?.cancel() }
        }
        .onDisappear { reservationTask?.cancel() }
        .task {
            store.reload()
            queue.resume(store: store)
            while !Task.isCancelled {
                await refresh()
                do { try await Task.sleep(for: .seconds(5)) } catch { break }
            }
        }
    }

    private func start(existing: ScanProject? = nil) {
        guard !reserving, !queue.cameraNeedsRestart, let config else { return }
        guard ProcessInfo.processInfo.thermalState != .critical && ProcessInfo.processInfo.thermalState != .serious else {
            error = "Let the iPhone cool before the next capture."; return
        }
        guard HandheldFiles.freeBytes() > 2_000_000_000 else {
            error = "Free at least 2 GB on the iPhone before capturing."; return
        }
        reserving = true
        error = nil
        reservationTask = Task {
            defer { reserving = false; reservationTask = nil }
            do {
                var project: ScanProject
                if let existing { project = existing }
                else {
                    project = ScanProject(name: "Pending reference", prompt: nil, lowTexture: false, captureForPC: true)
                    var ref = ReferenceInfo()
                    ref.label = String(label.trimmingCharacters(in: .whitespacesAndNewlines).prefix(60))
                    ref.serverURL = config.baseURL
                    project.reference = ref
                    try store.create(project) // stable IDs survive a lost reservation response
                }
                let (jobID, number, name) = try await PCServerClient(config: config, resourceTimeout: 180).reserveReference(project: project)
                project.name = name
                project.reference?.serverURL = config.baseURL
                project.reference?.number = number
                var upload = HandheldUploadState()
                upload.jobID = jobID
                upload.serverURL = config.baseURL
                project.reference?.upload = upload
                try store.save(project)
                try Task.checkCancellation()
                guard UIApplication.shared.applicationState == .active else { throw CancellationError() }
                project.reference?.state = .capturing
                try store.save(project)
                store.activeReferenceProjectID = project.id
                label = ""
                capture = project
            } catch { self.error = "Couldn't start reference capture: \(error.localizedDescription). Resume the saved reservation to retry." }
        }
    }

    private func refresh() async {
        guard scenePhase == .active else { return }
        guard let config else { serverStatus = "Connect your PC to reserve unique object numbers."; return }
        do {
            let client = PCServerClient(config: config, resourceTimeout: 180)
            for project in local where project.reference?.abandonReported != true &&
                (project.reference?.state == .cancelled || project.reference?.state == .interrupted) {
                try Task.checkCancellation()
                if project.reference?.serverURL != config.baseURL { try await client.verifyReference(project: project) }
                try await client.abandonReference(captureID: project.id)
                if var current = store.project(id: project.id) {
                    current.reference?.abandonReported = true
                    current.reference?.serverURL = config.baseURL
                    try store.save(current)
                }
            }
            rows = try await client.referenceStatus()
            serverStatus = "PC connected · collection reference-v1 · quality max"
        } catch { serverStatus = "PC unavailable or needs the reference update: \(error.localizedDescription)" }
    }

    private func openCatalog() {
        guard let config, var url = URLComponents(url: config.baseURL, resolvingAgainstBaseURL: false) else { return }
        url.fragment = "pair=\(config.token)&next=/references"
        if let destination = url.url { openURL(destination) }
    }

    private func localStatus(_ project: ScanProject) -> String {
        guard let ref = project.reference else { return "" }
        return "\(ref.state.rawValue) · \(project.imageCount) photos" +
            (ref.upload.map { " · upload \(Int($0.fraction * 100))%" } ?? "")
    }

    private func removeLocal(_ project: ScanProject) {
        guard project.reference?.state == .uploaded, queue.busyID != project.id,
              let config else { return }
        // Recheck the PC's durable completed-file metadata before freeing the phone copy.
        Task {
            do {
                let client = PCServerClient(config: config, resourceTimeout: 180)
                try await client.verifyReference(project: project)
                let statuses = try await client.referenceStatus()
                guard let sha = project.reference?.archiveSHA256,
                      statuses.contains(where: { $0.id == project.reference?.upload?.jobID && $0.source_sha256 == sha }) else {
                    throw PCServerError.badResponse
                }
                try FileManager.default.removeItem(at: store.paths(for: project).root)
                store.reload()
            } catch { self.error = "Local copy kept: \(error.localizedDescription)" }
        }
    }
}
