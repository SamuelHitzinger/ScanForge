import Foundation
import Observation

@MainActor
@Observable
final class ProjectStore {
    private(set) var projects: [ScanProject] = []
    var lastError: String?

    private let rootURL: URL

    init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        rootURL = docs.appendingPathComponent("Projects", isDirectory: true)
        try? FileManager.default.createDirectory(at: rootURL, withIntermediateDirectories: true)
        reload()
    }

    func paths(for project: ScanProject) -> ProjectPaths {
        paths(for: project.id)
    }

    func paths(for id: UUID) -> ProjectPaths {
        ProjectPaths(root: rootURL.appendingPathComponent(id.uuidString, isDirectory: true))
    }

    func project(id: UUID) -> ScanProject? {
        projects.first { $0.id == id }
    }

    func reload() {
        let fm = FileManager.default
        let folders = (try? fm.contentsOfDirectory(at: rootURL, includingPropertiesForKeys: nil)) ?? []
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var loaded: [ScanProject] = []
        for folder in folders {
            let manifest = folder.appendingPathComponent("project.json")
            guard let data = try? Data(contentsOf: manifest),
                  var project = try? decoder.decode(ScanProject.self, from: data) else { continue }
            // A reconstruction cannot survive an app restart; fall back to what's on disk.
            if project.status == .reconstructing {
                let usdz = ProjectPaths(root: folder).usdz
                project.status = FileManager.default.fileExists(atPath: usdz.path) ? .ready : .captured
            }
            loaded.append(project)
        }
        projects = loaded.sorted { $0.createdAt > $1.createdAt }
    }

    /// Creates the folder structure. Images/ and Checkpoint/ must exist and be empty before
    /// ObjectCaptureSession.start (a non-empty checkpoint dir makes the session fail).
    func create(_ project: ScanProject) throws {
        let p = paths(for: project)
        let fm = FileManager.default
        for dir in [p.root, p.images, p.checkpoint, p.model, p.exports] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try save(project)
    }

    func save(_ project: ScanProject) throws {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(project)
        try data.write(to: paths(for: project).manifest, options: .atomic)
        if let index = projects.firstIndex(where: { $0.id == project.id }) {
            projects[index] = project
        } else {
            projects.insert(project, at: 0)
        }
    }

    /// Saves and records (instead of throwing) — for UI call sites.
    func update(_ project: ScanProject) {
        do {
            try save(project)
        } catch {
            lastError = "Couldn't save project: \(error.localizedDescription)"
        }
    }

    func delete(_ project: ScanProject) {
        try? FileManager.default.removeItem(at: paths(for: project).root)
        projects.removeAll { $0.id == project.id }
    }

    /// Wipes capture data so a scan can be redone with clean, empty directories.
    func resetCapture(_ project: ScanProject) throws {
        let p = paths(for: project)
        let fm = FileManager.default
        for dir in [p.images, p.checkpoint, p.model] {
            try? fm.removeItem(at: dir)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        var updated = project
        updated.status = .new
        updated.imageCount = 0
        updated.hasOBJ = false
        updated.dimensions = nil
        updated.errorMessage = nil
        try save(updated)
    }
}
