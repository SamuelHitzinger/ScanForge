import Foundation
import Observation
import UIKit

/// Foreground-only durable queue. Project manifests and immutable archives survive app termination.
@MainActor @Observable
final class ReferenceBatchModel {
    private(set) var busyID: UUID?
    private(set) var message = ""
    var cameraNeedsRestart = false
    private var task: Task<Void, Never>?
    private var active = false

    func pause() { active = false; task?.cancel() }

    func resume(store: ProjectStore) {
        guard UIApplication.shared.applicationState == .active else { return }
        active = true
        guard task == nil, let config = PCServerConfig.load(), store.projects.contains(where: {
            $0.reference?.state == .queued && $0.reference?.uploadError == nil
        }) else { return }
        task = Task {
            defer {
                busyID = nil; task = nil
                if active { resume(store: store) }
            }
            while !Task.isCancelled && active {
                guard var project = store.projects.reversed().first(where: {
                    $0.reference?.state == .queued && $0.reference?.uploadError == nil
                }) else { break }
                busyID = project.id
                do {
                    let client = PCServerClient(config: config, resourceTimeout: 180)
                    if project.reference?.serverURL != config.baseURL {
                        try await client.verifyReference(project: project)
                        project.reference?.serverURL = config.baseURL
                        project.reference?.upload?.serverURL = config.baseURL
                        try store.save(project)
                    }
                    let paths = store.paths(for: project)
                    let safe = project.name.replacingOccurrences(of: "[^A-Za-z0-9_-]+", with: "_", options: .regularExpression)
                    var archive = paths.exports.appendingPathComponent("\(safe)_PC.zip")
                    if !FileManager.default.fileExists(atPath: archive.path) {
                        let bytes = try paths.capturedImages().reduce(Int64(0)) { total, url in
                            total + ((try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value ?? 0)
                        }
                        guard HandheldFiles.freeBytes() > bytes * 6 + 200_000_000 else {
                            throw PCServerError.http(507, "Not enough iPhone storage to package originals. Free space, then retry.")
                        }
                        message = "Packaging \(project.name)…"
                        archive = try await PCExporter.export(project: project, paths: paths,
                            options: .init(includeMasks: false, includeOriginals: true)) { _, _ in }
                    }
                    try Task.checkCancellation()
                    _ = try await client.sendHandheld(zip: archive, name: project.name, prompt: nil,
                        resume: project.reference?.upload ?? HandheldUploadState(), reference: project.reference) { state in
                        guard var current = store.project(id: project.id) else { throw CancellationError() }
                        current.reference?.upload = state
                        try store.save(current) // awaited before each next chunk
                        self.message = "Uploading \(project.name) · \(Int(state.fraction * 100))%"
                    }
                    guard var current = store.project(id: project.id) else { throw CancellationError() }
                    current.reference?.state = .uploaded
                    current.reference?.sentAt = Date()
                    let archiveSHA256 = current.reference?.upload?.archiveSHA256
                    current.reference?.archiveSHA256 = archiveSHA256
                    current.reference?.uploadError = nil
                    try store.save(current)
                } catch is CancellationError {
                    message = "Uploads paused. Reopen ScanForge to resume."
                    break
                } catch {
                    if Task.isCancelled { break }
                    if var current = store.project(id: project.id) {
                        current.reference?.uploadError = error.localizedDescription
                        do { try store.save(current) }
                        catch { store.lastError = error.localizedDescription; active = false; break }
                    }
                }
            }
        }
    }

    func retry(store: ProjectStore) {
        for var project in store.projects where project.reference?.state == .queued {
            project.reference?.uploadError = nil
            do { try store.save(project) } catch { store.lastError = error.localizedDescription }
        }
        resume(store: store)
    }

    func completeCapture(id: UUID, store: ProjectStore) throws {
        guard var project = store.project(id: id), project.reference != nil else { return }
        let paths = store.paths(for: project)
        let images = paths.capturedImages()
        guard images.count >= 20 else { throw PCServerError.http(409, "Too few completed photos. Capture a new object.") }
        // Written only after ObjectCaptureSession.completed and camera teardown. Recovery may queue this safely.
        try Data(id.uuidString.utf8).write(to: paths.root.appendingPathComponent("reference-completed"), options: .atomic)
        project.reference?.state = .queued
        project.status = .captured
        project.imageCount = images.count
        try store.save(project)
        resume(store: store)
    }
}
