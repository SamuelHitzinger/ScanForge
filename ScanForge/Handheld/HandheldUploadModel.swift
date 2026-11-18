import Foundation
import Observation

@MainActor
@Observable
final class HandheldUploadModel {
    private(set) var busy = false
    private(set) var message = ""
    var error: String?
    private var task: Task<Void, Never>?

    /// Explicitly start new processing without deleting the recording or old PC identity.
    /// `folder` names the pass (its recording folder); nil is the latest pass.
    func sendAsNewV2Job(projectID: UUID, folder: String? = nil, store: ProjectStore, config: PCServerConfig) {
        guard !busy, var project = store.project(id: projectID), var info = project.pass(folder), info.hasRecording else { return }
        info.prepareNewPCJob()
        project.setPass(info)
        do { try store.save(project) }
        catch { self.error = error.localizedDescription; return }
        send(projectID: projectID, folder: info.bundleFolder, store: store, config: config)
    }

    func send(projectID: UUID, folder: String? = nil, store: ProjectStore, config: PCServerConfig) {
        guard !busy, let project = store.project(id: projectID), let info = project.pass(folder),
              info.hasRecording else { return }
        // Every pass is its own PC job; the name says which pass it is (the server groups them by project UUID).
        let jobName = project.allPasses.count > 1 || info.passRole == "flip" ? "\(project.name) · \(info.passTitle)" : project.name
        busy = true
        error = nil
        message = "Packing recording…"
        let paths = store.paths(for: projectID)
        let recording = paths.handheldBundle(info.bundleFolder)
        let archive = paths.handheldArchive(info.bundleFolder)
        task = Task { [weak self] in
            guard let self else { return }
            defer { self.busy = false; self.task = nil }
            do {
                guard let manifest = HandheldFiles.manifest(recording), manifest["seed"] != nil else {
                    throw LabError.configuration("The recording has no committed object selection. Retake it before sending.")
                }
                try await Self.prepareArchive(folder: recording, archive: archive)
                try Task.checkCancellation()
                let client = PCServerClient(config: config)
                let (jobID, result) = try await client.sendHandheld(zip: archive, name: jobName, prompt: project.prompt,
                                                                  resume: info.upload ?? HandheldUploadState()) { state in
                    guard var current = store.project(id: projectID), var pass = current.pass(info.bundleFolder) else {
                        throw CancellationError()
                    }
                    pass.upload = state
                    current.setPass(pass)
                    try store.save(current)
                    self.message = "Sending to PC… \(Int(state.fraction * 100))%"
                }
                guard var current = store.project(id: projectID), var pass = current.pass(info.bundleFolder) else { return }
                pass.pcJobID = jobID
                pass.resultURL = result
                pass.sentAt = Date()
                current.setPass(pass)
                try store.save(current)
                self.message = "Sent to PC. Segmented scan data will publish automatically; open the result to inspect it."
            } catch is CancellationError {
                self.message = "Upload paused. Send to PC resumes it."
            } catch {
                self.error = error.localizedDescription
                self.message = "Upload paused. Send to PC retries it."
            }
        }
    }

    func pause() { task?.cancel() }

    nonisolated private static func prepareArchive(folder: URL, archive: URL) async throws {
        try Task.checkCancellation()
        if !FileManager.default.fileExists(atPath: archive.path) {
            let needed = HandheldFiles.size(of: folder) + 100_000_000
            guard HandheldFiles.freeBytes() >= needed else { throw LabError.configuration("Not enough storage to package the recording") }
            try HandheldFiles.zip(folder, to: archive)
        }
        try Task.checkCancellation()
    }
}
