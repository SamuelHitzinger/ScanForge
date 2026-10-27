import Foundation

/// One scan: its settings, where it is in the pipeline, and what it produced.
/// Everything lives under Documents/Projects/<id>/ so it is also visible in the Files app.
struct ScanProject: Codable, Identifiable, Hashable {
    enum Status: String, Codable {
        case new            // created, nothing captured yet
        case captured       // images on disk, no model yet
        case reconstructing
        case ready          // model.usdz exists
        case failed
    }

    var id: UUID
    var name: String
    var createdAt: Date
    var status: Status

    /// What the user said or typed in "Find object" (only used for framing guidance + labels).
    var prompt: String?
    /// Run `featureSensitivity = .high` during reconstruction (plain / low-texture objects).
    var lowTexture: Bool
    /// `isOverCaptureEnabled`: keep shooting past the on-device limit for desktop reconstruction.
    var captureForPC: Bool

    var imageCount: Int
    var hasOBJ: Bool
    /// Axis-aligned extent of the model in metres (x, y, z; y is up). Approximate.
    var dimensions: [Float]?
    var errorMessage: String?

    init(name: String, prompt: String?, lowTexture: Bool, captureForPC: Bool) {
        self.id = UUID()
        self.name = name
        self.createdAt = Date()
        self.status = .new
        self.prompt = prompt
        self.lowTexture = lowTexture
        self.captureForPC = captureForPC
        self.imageCount = 0
        self.hasOBJ = false
    }
}

/// File layout for a project.
struct ProjectPaths {
    let root: URL

    var manifest: URL { root.appendingPathComponent("project.json") }
    var images: URL { root.appendingPathComponent("Images", isDirectory: true) }
    var checkpoint: URL { root.appendingPathComponent("Checkpoint", isDirectory: true) }
    var model: URL { root.appendingPathComponent("Model", isDirectory: true) }
    var usdz: URL { model.appendingPathComponent("model.usdz") }
    var objFolder: URL { model.appendingPathComponent("OBJ", isDirectory: true) }
    var exports: URL { root.appendingPathComponent("Exports", isDirectory: true) }
    var thumbnail: URL { root.appendingPathComponent("thumbnail.png") }

    /// HEIC images written by ObjectCaptureSession, sorted by name (capture order).
    func capturedImages() -> [URL] {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: images, includingPropertiesForKeys: nil)) ?? []
        return files
            .filter { ["heic", "jpg", "jpeg", "png"].contains($0.pathExtension.lowercased()) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}
