import Foundation
import Observation

@MainActor
@Observable
final class ProjectStore {
    private(set) var projects: [ScanProject] = []
    var lastError: String?
    /// Never recover the recording the current foreground capture owns.
    var activeHandheldProjectID: UUID?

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
            guard let data = try? Data(contentsOf: manifest) else { continue }
            var project: ScanProject
            do { project = try decoder.decode(ScanProject.self, from: data) }
            catch {
                // Fail closed: malformed reference metadata must never become a normal deletable/recapturable scan.
                lastError = "Couldn't read project \(folder.lastPathComponent). Its files are retained in Files → ScanForge → Projects; repair or restore project.json. \(error.localizedDescription)"
                continue
            }
            // v1 projects are retained exactly as saved; v2 never recovers or rewrites them.
            if project.captureMode != .handheld || project.reference != nil {
                loaded.append(project)
                continue
            }
            if project.captureMode == .handheld, project.id != activeHandheldProjectID {
                let paths = ProjectPaths(root: folder)
                let recordings = (try? fm.contentsOfDirectory(at: paths.handheld, includingPropertiesForKeys: nil)) ?? []
                for recording in recordings where recording.pathExtension != "zip" {
                    _ = HandheldFiles.recover(recording)
                }
                if var info = project.handheld {
                    let recording = paths.handheldBundle(info.bundleFolder)
                    if let m = HandheldFiles.manifest(recording) {
                        HandheldFiles.update(&info, from: m, folder: recording)
                    } else if info.bundleState == .recording {
                        info.bundleState = .interrupted
                        info.stopReason = "interrupted"
                    }
                    project.handheld = info
                    if project.status == .new { project.status = .captured }
                    do { try save(project) } catch { lastError = error.localizedDescription }
                }
            }
            loaded.append(project)
        }
        projects = loaded.sorted { $0.createdAt > $1.createdAt }
    }

    /// Create only the directories needed by handheld recording and upload.
    func create(_ project: ScanProject) throws {
        guard project.captureMode == .handheld && project.reference == nil else {
            throw PCServerError.http(409, "v2 creates handheld scans only.")
        }
        let p = paths(for: project)
        let fm = FileManager.default
        for dir in [p.root, p.exports, p.handheld] {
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
        if project.captureMode != .handheld || project.reference != nil {
            lastError = "Legacy captures are read-only in v2. Original files are retained."
            return
        }
        try? FileManager.default.removeItem(at: paths(for: project).root)
        projects.removeAll { $0.id == project.id }
    }


}
