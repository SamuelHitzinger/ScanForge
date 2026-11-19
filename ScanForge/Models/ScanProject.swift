import Foundation

/// One scan: its settings, where it is in the pipeline, and what it produced.
/// Everything lives under Documents/Projects/<id>/ so it is also visible in the Files app.
struct ScanProject: Codable, Identifiable, Hashable {
    enum Status: String, Codable {
        case new            // created, nothing captured yet
        case captured       // images (or a handheld recording) on disk, no model yet
        case reconstructing
        case ready          // model.usdz exists
        case failed
    }

    /// Object Capture on the phone, or a handheld RGB-D recording reconstructed on the PC.
    enum CaptureMode: String, Codable {
        case objectCapture
        case handheld
    }

    var id: UUID
    var name: String
    var createdAt: Date
    var status: Status
    var captureMode: CaptureMode

    /// What the user said or typed in "Find object" (only used for framing guidance + labels).
    /// Handheld: the optional typed name, extra evidence next to the tap.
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
    /// Handheld mode: the recording and its upload / PC job (the latest pass).
    var handheld: HandheldInfo?
    /// Earlier passes of the same object, oldest first (2026-11-18): a flip pass keeps the pass before it here, with
    /// its own recording, upload and PC job. Every pass is processed on its own on the PC.
    var earlierPasses: [HandheldInfo] = []
    /// Temporary reference collection: original static Object Capture, reconstructed on PC.
    var reference: ReferenceInfo?

    init(name: String, prompt: String?, lowTexture: Bool, captureForPC: Bool, captureMode: CaptureMode = .handheld) {
        self.id = UUID()
        self.name = name
        self.createdAt = Date()
        self.status = .new
        self.captureMode = captureMode
        self.prompt = prompt
        self.lowTexture = lowTexture
        self.captureForPC = captureForPC
        self.imageCount = 0
        self.hasOBJ = false
    }

    enum CodingKeys: String, CodingKey {
        case id, name, createdAt, status, captureMode, prompt, lowTexture, captureForPC, imageCount, hasOBJ
        case dimensions, errorMessage, handheld, reference, earlierPasses
    }

    /// Every pass with a recording slot, oldest first: the earlier passes, then the latest.
    var allPasses: [HandheldInfo] { earlierPasses + (handheld.map { [$0] } ?? []) }

    /// Merge at the user's Start action, after any uploads completed during preview.
    /// A different recording replacing the selected pass requires reopening capture.
    func startingHandheldPass(_ info: HandheldInfo, expectedPreviousBundle: String?,
                              preservePrevious: Bool, prompt: String) -> ScanProject? {
        guard handheld?.bundleFolder == expectedPreviousBundle else { return nil }
        var result = self
        if preservePrevious, let previous = handheld, previous.hasRecording {
            result.earlierPasses.append(previous)
        }
        result.handheld = info
        result.prompt = prompt
        result.status = .new
        result.errorMessage = nil
        return result
    }

    /// The pass recorded in `folder` (nil: the latest).
    func pass(_ folder: String?) -> HandheldInfo? {
        guard let folder else { return handheld }
        return allPasses.first { $0.bundleFolder == folder }
    }

    /// Replaces the pass with the same recording folder; false if there is none.
    @discardableResult
    mutating func setPass(_ info: HandheldInfo) -> Bool {
        if handheld?.bundleFolder == info.bundleFolder { handheld = info; return true }
        guard let index = earlierPasses.firstIndex(where: { $0.bundleFolder == info.bundleFolder }) else { return false }
        earlierPasses[index] = info
        return true
    }

    /// Backward compatible: project.json files written before handheld scans existed (no
    /// captureMode / handheld) load as Object Capture projects.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        createdAt = try c.decode(Date.self, forKey: .createdAt)
        status = try c.decode(Status.self, forKey: .status)
        captureMode = (try? c.decodeIfPresent(CaptureMode.self, forKey: .captureMode)) ?? .objectCapture
        prompt = try c.decodeIfPresent(String.self, forKey: .prompt)
        lowTexture = try c.decodeIfPresent(Bool.self, forKey: .lowTexture) ?? false
        captureForPC = try c.decodeIfPresent(Bool.self, forKey: .captureForPC) ?? false
        imageCount = try c.decodeIfPresent(Int.self, forKey: .imageCount) ?? 0
        hasOBJ = try c.decodeIfPresent(Bool.self, forKey: .hasOBJ) ?? false
        dimensions = try c.decodeIfPresent([Float].self, forKey: .dimensions)
        errorMessage = try c.decodeIfPresent(String.self, forKey: .errorMessage)
        handheld = try? c.decodeIfPresent(HandheldInfo.self, forKey: .handheld)
        reference = try c.decodeIfPresent(ReferenceInfo.self, forKey: .reference)
        earlierPasses = (try? c.decodeIfPresent([HandheldInfo].self, forKey: .earlierPasses)) ?? []
    }
}

struct ReferenceInfo: Codable, Hashable, Sendable {
    enum State: String, Codable { case reserved, capturing, interrupted, cancelled, queued, uploaded }
    var objectID = UUID()
    var number: Int?
    var label = ""
    var state: State = .reserved
    var serverURL: URL?
    var upload: HandheldUploadState?
    var uploadError: String?
    var sentAt: Date?
    var archiveSHA256: String?
    var abandonReported: Bool?

    func identity(captureID: UUID) -> [String: Any] {
        ["collection_id": "reference-v1", "capture_id": captureID.uuidString.lowercased(),
         "object_id": objectID.uuidString.lowercased(), "number": number ?? 0, "label": label,
         "capture_mode": "static_object_walkaround", "quality": "max", "source": "ios_object_capture"]
    }
}

/// A handheld recording (Documents/Projects/<id>/Handheld/<bundleFolder>/, "scanforge-rgbd" v1)
/// and what happened to it on the PC. The recording stays on the phone until the user deletes it.
struct HandheldInfo: Codable, Hashable {
    enum BundleState: String, Codable {
        case recording      // being written (or the app died: the recovery scan marks it interrupted)
        case complete
        case interrupted    // closed at the last checkpoint; can be sent as a partial recording
        case failed
        case deleted        // removed from this iPhone by the user; the PC job may still exist
    }

    var bundleFolder: String
    var bundleState: BundleState
    /// Manifest stop_reason: user, target_lost, thermal, storage, time_limit, interrupted, failed.
    var stopReason: String?
    var durationS: Double?
    var frames: Int?
    var sizeBytes: Int64?
    /// HandheldSensor raw value (depth API) used for the recording.
    var sensor: String?
    /// Resumable upload in progress (persisted before the first chunk).
    var upload: HandheldUploadState?
    /// Set once the PC accepted the upload and started the job.
    var pcJobID: String?
    /// The PC job page without the pairing code (opened paired when the PC is connected).
    var resultURL: URL?
    var sentAt: Date?
    /// Explicit new processing jobs retain every previous PC identity and result link.
    var previousPCJobs: [PreviousPCJob] = []
    /// The recording's pass identity as written to its manifest (2026-11-18; nil for older recordings).
    var passID: String?
    var passIndex: Int?
    var passRole: String?
    /// Colour resolution it was recorded at, e.g. "1920x1440".
    var resolution: String?

    /// "Pass 2 · flip · 4032x3024", for lists and PC job names.
    var passTitle: String {
        var parts = ["Pass \(passIndex ?? 1)"]
        if let passRole, passRole != "first" { parts.append(passRole == "flip" ? "flip (turned over)" : passRole) }
        if let resolution { parts.append(resolution.replacingOccurrences(of: "x", with: "×")) }
        return parts.joined(separator: " · ")
    }

    mutating func prepareNewPCJob() {
        if pcJobID != nil || resultURL != nil || upload?.jobID != nil {
            previousPCJobs.append(PreviousPCJob(jobID: pcJobID ?? upload?.jobID,
                resultURL: resultURL, sentAt: sentAt, upload: upload))
        }
        upload = nil
        pcJobID = nil
        resultURL = nil
        sentAt = nil
    }

    init(bundleFolder: String, bundleState: BundleState, sensor: String? = nil) {
        self.bundleFolder = bundleFolder
        self.bundleState = bundleState
        self.sensor = sensor
    }

    enum CodingKeys: String, CodingKey {
        case bundleFolder, bundleState, stopReason, durationS, frames, sizeBytes, sensor, upload, pcJobID, resultURL, sentAt, previousPCJobs
        case passID, passIndex, passRole, resolution
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        bundleFolder = try c.decode(String.self, forKey: .bundleFolder)
        bundleState = (try? c.decodeIfPresent(BundleState.self, forKey: .bundleState)) ?? .interrupted
        stopReason = try? c.decodeIfPresent(String.self, forKey: .stopReason)
        durationS = try? c.decodeIfPresent(Double.self, forKey: .durationS)
        frames = try? c.decodeIfPresent(Int.self, forKey: .frames)
        sizeBytes = try? c.decodeIfPresent(Int64.self, forKey: .sizeBytes)
        sensor = try? c.decodeIfPresent(String.self, forKey: .sensor)
        upload = try? c.decodeIfPresent(HandheldUploadState.self, forKey: .upload)
        pcJobID = try? c.decodeIfPresent(String.self, forKey: .pcJobID)
        resultURL = try? c.decodeIfPresent(URL.self, forKey: .resultURL)
        sentAt = try? c.decodeIfPresent(Date.self, forKey: .sentAt)
        previousPCJobs = try c.decodeIfPresent([PreviousPCJob].self, forKey: .previousPCJobs) ?? []
        passID = try? c.decodeIfPresent(String.self, forKey: .passID)
        passIndex = try? c.decodeIfPresent(Int.self, forKey: .passIndex)
        passRole = try? c.decodeIfPresent(String.self, forKey: .passRole)
        resolution = try? c.decodeIfPresent(String.self, forKey: .resolution)
    }

    var isPartial: Bool { bundleState == .interrupted }
    var hasRecording: Bool { bundleState != .recording && bundleState != .deleted }

    /// One sentence on why the recording stopped (nil for a normal stop).
    static func stopText(_ reason: String?) -> String? {
        switch reason {
        case "target_lost": return "Stopped: target tracking was lost for 5 s."
        case "thermal": return "Stopped because the phone got hot. The data so far is kept."
        case "storage": return "Stopped: the iPhone is almost out of storage. The data so far is kept."
        case "time_limit": return "Stopped at the 60 s limit."
        case "interrupted": return "The recording was interrupted. Data through the last saved checkpoint is kept: send it as a partial recording, or retake it."
        case "failed": return "Saving failed part-way. Only what was saved before the failure is kept."
        default: return nil
        }
    }
}

/// A resumable upload (same protocol as the web app): the job and file the server knows, the
/// archive's fingerprint and how far the upload got.
struct HandheldUploadState: Codable, Hashable, Sendable {
    var serverURL: URL?
    var jobID: String?
    var fileID: String?
    var fingerprint: String?
    var bytesSent: Int64 = 0
    var size: Int64 = 0
    var archiveSHA256: String?

    init() {}

    enum CodingKeys: String, CodingKey { case serverURL, jobID, fileID, fingerprint, bytesSent, size, archiveSHA256 }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        serverURL = try c.decodeIfPresent(URL.self, forKey: .serverURL)
        jobID = try? c.decodeIfPresent(String.self, forKey: .jobID)
        fileID = try? c.decodeIfPresent(String.self, forKey: .fileID)
        fingerprint = try? c.decodeIfPresent(String.self, forKey: .fingerprint)
        bytesSent = (try? c.decodeIfPresent(Int64.self, forKey: .bytesSent)) ?? 0
        size = (try? c.decodeIfPresent(Int64.self, forKey: .size)) ?? 0
        archiveSHA256 = try c.decodeIfPresent(String.self, forKey: .archiveSHA256)
    }

    var fraction: Double { size > 0 ? Double(bytesSent) / Double(size) : 0 }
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
    /// Handheld recordings and their upload archives.
    var handheld: URL { root.appendingPathComponent("Handheld", isDirectory: true) }

    func handheldBundle(_ folder: String) -> URL { handheld.appendingPathComponent(folder, isDirectory: true) }
    /// Kept after upload too, until the user deletes the project; resumes send identical bytes.
    func handheldArchive(_ folder: String) -> URL { handheld.appendingPathComponent(folder + ".zip") }

    /// HEIC images written by ObjectCaptureSession, sorted by name (capture order).
    func capturedImages() -> [URL] {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: images, includingPropertiesForKeys: nil)) ?? []
        return files
            .filter { ["heic", "jpg", "jpeg", "png"].contains($0.pathExtension.lowercased()) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}

/// Historical upload metadata only. Source recordings and server jobs stay untouched.
struct PreviousPCJob: Codable, Hashable {
    var jobID: String?
    var resultURL: URL?
    var sentAt: Date?
    var upload: HandheldUploadState?
}
