import Foundation
import Observation

/// One Sensor Lab recording on disk (Documents/Lab/<name>/, also visible in the Files app).
struct LabRecording: Identifiable {
    let url: URL
    let manifest: [String: Any]
    let sizeBytes: Int64

    var id: String { url.lastPathComponent }
    var status: String { manifest["status"] as? String ?? "?" }
    var mode: String { manifest["mode"] as? String ?? "?" }
    var tags: [String: Any] { manifest["tags"] as? [String: Any] ?? [:] }
    var stats: [String: Any] { manifest["stats"] as? [String: Any] ?? [:] }
    var duration: Double { stats["duration_s"] as? Double ?? 0 }

    var title: String {
        let target = tags["target"] as? String ?? "recording"
        if let cm = tags["distance_cm"] as? Int { return "\(target) · \(cm) cm" }
        return target
    }
}

@MainActor
@Observable
final class LabStore {
    private(set) var recordings: [LabRecording] = []
    /// The folder currently being recorded (never treated as interrupted).
    var activeFolder: URL?

    static var root: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("Lab", isDirectory: true)
    }

    init() {
        try? FileManager.default.createDirectory(at: Self.root, withIntermediateDirectories: true)
        reload()
    }

    func reload() {
        let fm = FileManager.default
        let folders = (try? fm.contentsOfDirectory(at: Self.root, includingPropertiesForKeys: nil)) ?? []
        var list: [LabRecording] = []
        for folder in folders where folder.hasDirectoryPath || (try? folder.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
            let manifestURL = folder.appendingPathComponent("manifest.json")
            guard let data = try? Data(contentsOf: manifestURL),
                  var manifest = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { continue }
            // Recovery: a recording that was still "recording" when the app died is kept as
            // interrupted (everything up to its last checkpoint is readable on the PC).
            if manifest["status"] as? String == "recording", folder.standardizedFileURL != activeFolder?.standardizedFileURL {
                manifest["status"] = "interrupted"
                if let out = try? JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys]) {
                    try? out.write(to: manifestURL, options: .atomic)
                }
            }
            list.append(LabRecording(url: folder, manifest: manifest, sizeBytes: Self.size(of: folder)))
        }
        recordings = list.sorted { $0.id > $1.id }
    }

    func delete(_ recording: LabRecording) {
        try? FileManager.default.removeItem(at: recording.url)
        reload()
    }

    static func size(of folder: URL) -> Int64 {
        let fm = FileManager.default
        guard let e = fm.enumerator(at: folder, includingPropertiesForKeys: [.fileSizeKey]) else { return 0 }
        var total: Int64 = 0
        for case let url as URL in e {
            total += Int64((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        return total
    }

    static func freeBytes() -> Int64 {
        let values = try? root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage ?? 0
    }

    /// Zips a recording into the temporary folder (for the share sheet or the PC upload).
    nonisolated static func zip(_ recording: URL) throws -> URL {
        let out = FileManager.default.temporaryDirectory.appendingPathComponent(recording.lastPathComponent + ".zip")
        try PCExporter.zip(folder: recording, to: out)
        return out
    }
}
