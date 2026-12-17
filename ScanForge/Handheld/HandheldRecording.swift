import AVFoundation
import Foundation

/// Which depth API a handheld recording uses (exactly one per recording). Cross-sensor
/// validation is incomplete, so this remains a setting; rear AVFoundation LiDAR is the default.
enum HandheldSensor: String, CaseIterable, Identifiable {
    case avfLiDAR = "avf-lidar"
    case arkitSceneDepth = "arkit-scenedepth"
    case frontTrueDepth = "avf-truedepth"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .avfLiDAR: return "LiDAR"
        case .arkitSceneDepth: return "LiDAR (ARKit)"
        case .frontTrueDepth: return "Front TrueDepth"
        }
    }

    var labMode: LabMode {
        switch self {
        case .avfLiDAR: return .rearLiDAR
        case .arkitSceneDepth: return .arkitSceneDepth
        case .frontTrueDepth: return .frontTrueDepth
        }
    }

    private static let key = "handheldSensor"

    static var current: HandheldSensor {
        get { UserDefaults.standard.string(forKey: key).flatMap(HandheldSensor.init(rawValue:)) ?? .avfLiDAR }
        set { UserDefaults.standard.set(newValue.rawValue, forKey: key) }
    }
}

/// Fixed numbers of the handheld flow (HANDHELD-PLAN §7).
enum HandheldConfig {
    /// The user has this long to tap the object (the recording is already running: the tapped
    /// preview frame must be part of it). Unselected recordings require a retake.
    static let tapTimeout = 30.0
    static let countdown = 3
    static let uprightSeconds = 2.0
    static let scanSeconds = 60.0
    /// Scene mode walks a room, a building or a street: a longer scan (docs/SCAN-MODES.md milestone 7; the storage
    /// check below scales with it; thermal and storage behaviour at this length is not yet verified on the phone).
    static let sceneScanSeconds = 300.0
    static let lostStopSeconds = 5.0
    static func scanSeconds(scene: Bool) -> Double { scene ? sceneScanSeconds : scanSeconds }
    /// Upper bound of one recording, for the storage check.
    static var maxRecordingSeconds: Double { maxRecordingSeconds(scene: false) }
    static func maxRecordingSeconds(scene: Bool, extend: Bool = false) -> Double {
        tapTimeout + CapturePolicy.preparationBudgetSeconds + Double(countdown) + uprightSeconds
            + scanSeconds(scene: scene) + (extend && !scene ? 30 : 0) + 5
    }
    /// Stop (and keep the data) when free space falls below this while recording.
    static let minFreeWhileRecording: Int64 = 300_000_000
    /// An automatic full-resolution suspension applies across projects until reset in Advanced.
    static let fullResolutionSuspensionKey = "handheldAutomaticFullResolutionSuspension"
    /// The experimental sensors have no estimated rear-wide focus range.
    static let experimentalFarAdviceMetres = 0.45

    static var appInfo: [String: Any] {
        let info = Bundle.main.infoDictionary ?? [:]
        return ["version": info["CFBundleShortVersionString"] as? String ?? "?",
                "build": info["CFBundleVersion"] as? String ?? "?"]
    }

    /// Colour format for the recording: 1920×1440 at 30 fps (the PC works at ≤1920 px), else the
    /// largest 4:3 format up to 1920 wide, else the largest at 30 fps. ARKit: the wide camera.
    static func pickFormat(_ formats: [LabFormat], arkit: Bool, resolution: CaptureResolution) -> LabFormat? {
        guard resolution == .full, !arkit else { return pickFormat(formats, arkit: arkit) }
        // The full readout only as itself: an exact 4032×3024 format at 30 fps with paired depth, full-range when
        // offered (as the default path prefers), else nil so the app says so instead of recording another size.
        // Exact size with paired depth at 30 fps first; only then prefer full-range among those (Sol's review).
        var pool = formats.filter { $0.avFrameDuration != nil && $0.avDepthFormat != nil
            && $0.width == resolution.width && $0.height == resolution.height && abs(fps(for: $0, arkit: false) - 30) < 0.001
            && $0.avFormat?.isVideoBinned == false }
        let fullRange = pool.filter { f in
            guard let av = f.avFormat else { return false }
            return CMFormatDescriptionGetMediaSubType(av.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        }
        if !fullRange.isEmpty { pool = fullRange }
        let choices = pool.map { CapturePolicy.FormatCandidate(index: $0.id, width: $0.width, height: $0.height,
            binned: $0.avFormat?.isVideoBinned ?? false, rate: fps(for: $0, arkit: false)) }
        guard let index = CapturePolicy.preferredFormat(choices, resolution: .full) else { return nil }
        return pool.first { $0.id == index }
    }

    static func pickFormat(_ formats: [LabFormat], arkit: Bool) -> LabFormat? {
        var pool = arkit ? formats.filter { $0.fps >= 30 } : formats.filter { $0.avFrameDuration != nil }
        if !arkit, let distance = pool.map({ abs($0.fps - 30) }).min() {
            pool = pool.filter { abs(abs($0.fps - 30) - distance) < 1e-9 }
        }
        if arkit {
            let wide = pool.filter { $0.arFormat?.captureDeviceType == .builtInWideAngleCamera }
            pool = wide
            let at30 = pool.filter { Int($0.fps.rounded()) == 30 }
            if !at30.isEmpty { pool = at30 }
        } else {
            let fullRange = pool.filter { f in
                guard let av = f.avFormat else { return false }
                return CMFormatDescriptionGetMediaSubType(av.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            }
            if !fullRange.isEmpty { pool = fullRange }
        }
        func preferred(_ candidates: [LabFormat]) -> LabFormat? {
            let choices = candidates.map { CapturePolicy.FormatCandidate(index: $0.id, width: $0.width,
                height: $0.height, binned: $0.avFormat?.isVideoBinned ?? false, rate: $0.fps) }
            guard let index = CapturePolicy.preferredFormat(choices) else { return nil }
            return candidates.first { $0.id == index }
        }
        if let exact = preferred(pool.filter { $0.width == 1920 && $0.height == 1440 }) { return exact }
        let fourThree = pool.filter { $0.width * 3 == $0.height * 4 && $0.width <= 1920 }
        return preferred(fourThree) ?? preferred(pool)
            ?? (arkit ? nil : preferred(formats))
    }

    /// Prefer 30 fps, but never manufacture a frame duration outside the selected format's
    /// supported ranges (fixed-rate and fractional-rate formats are possible).
    static func avFrameDuration(for format: AVCaptureDevice.Format) -> CMTime? {
        let ranges = format.videoSupportedFrameRateRanges
        if ranges.contains(where: { $0.minFrameRate <= 30 && $0.maxFrameRate >= 30 }) {
            return CMTime(value: 1, timescale: 30)
        }
        if let below = ranges.filter({ $0.maxFrameRate < 30 }).max(by: { $0.maxFrameRate < $1.maxFrameRate }) {
            return below.minFrameDuration
        }
        return ranges.min(by: { $0.minFrameRate < $1.minFrameRate })?.maxFrameDuration
    }

    /// Frame rate shared by configuration, manifest, encoder and storage estimate.
    static func fps(for format: LabFormat, arkit: Bool) -> Double {
        if !arkit, let duration = format.avFrameDuration, duration.seconds > 0 {
            return 1 / duration.seconds
        }
        return format.fps
    }

    /// Bytes per second before compression (plan §7: LiDAR 256×192 Float32 at 30 fps ≈ 5.9 MB/s).
    struct SizeEstimate {
        let depthRaw: Int
        let confidenceRaw: Int
        let video: Int

        var bytesPerSecond: Int { depthRaw + confidenceRaw + video }
        /// Recording plus its upload zip (about the same size again) plus a margin.
        var storageNeeded: Int64 { storageNeeded(scene: false) }
        func storageNeeded(scene: Bool, extend: Bool = false) -> Int64 {
            Int64(Double(bytesPerSecond) * HandheldConfig.maxRecordingSeconds(scene: scene, extend: extend)) * 2 + 300_000_000
        }

        var manifest: [String: Any] {
            ["bytes_per_s_raw_depth": depthRaw, "bytes_per_s_video": video, "bytes_per_s_raw_confidence": confidenceRaw,
             "seconds_max": Int(HandheldConfig.scanSeconds), "recording_seconds_max": Int(HandheldConfig.maxRecordingSeconds)]
        }
    }

    static func sizeEstimate(for format: LabFormat, arkit: Bool, fineDetail: Bool = false) -> SizeEstimate {
        let fps = fps(for: format, arkit: arkit)
        // ARKit's depth size is only known once it runs; sceneDepth is 256×192.
        let pixels = format.depthWidth > 0 ? format.depthWidth * format.depthHeight : 256 * 192
        let video = RGBDRecordingWriter.videoBitrate(width: format.width, height: format.height, fps: fps, fineDetail: fineDetail) / 8
        return SizeEstimate(depthRaw: Int(Double(pixels * 4) * fps), confidenceRaw: arkit ? Int(Double(pixels) * fps) : 0,
                            video: video)
    }
}

/// Recording folders on disk: manifest access, the relaunch recovery scan, packing.
enum HandheldFiles {
    static func manifest(_ folder: URL) -> [String: Any]? {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent("manifest.json")) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    private static func writeManifest(_ manifest: [String: Any], to folder: URL) -> Bool {
        do {
            let data = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: folder.appendingPathComponent("manifest.json"), options: .atomic)
            return true
        } catch { return false }
    }

    /// Recovery (plan §7): a recording that was still "recording" when the app died is closed
    /// as interrupted at its last checkpoint; its open phase ends at the last frame on disk.
    /// Returns the (updated) manifest, nil if there is none.
    static func recover(_ folder: URL, detail: String? = nil) -> [String: Any]? {
        guard var m = manifest(folder) else { return nil }
        guard m["status"] as? String == "recording" else { return m }
        // Legacy Lab readers do not apply a metadata-prefix limit while parsing JSONL.
        // Trim only uncommitted tails; the bytes covered by each checkpoint hash stay intact.
        if m["capture_mode"] as? String != "handheld", let metadata = m["metadata"] as? [String: Any] {
            for name in ["frames.jsonl", "motion.jsonl"] {
                if let entry = metadata[name] as? [String: Any], let bytes = entry["bytes"] as? Int, bytes >= 0 {
                    do {
                        let handle = try FileHandle(forWritingTo: folder.appendingPathComponent(name))
                        defer { try? handle.close() }
                        let length = try handle.seekToEnd()
                        if length > UInt64(bytes) { try handle.truncate(atOffset: UInt64(bytes)) }
                    } catch { return nil }
                }
            }
        }
        m["status"] = "interrupted"
        m["stop_reason"] = "interrupted"
        if let detail { m["failure_reason_detail"] = detail }
        let rows = committedFrames(folder, manifest: m)
        var stats = m["stats"] as? [String: Any] ?? [:]
        stats["frames"] = rows.count
        stats["rgb_frames"] = rows.filter { $0["seg"] != nil }.count
        stats["depth_frames"] = rows.filter { $0["chunk"] != nil }.count
        let times = rows.compactMap { ($0["t_rgb"] ?? $0["t_depth"]) as? Double }
        let first = times.first ?? 0
        let last = times.last ?? first
        stats["duration_s"] = max(0, last - first)
        m["stats"] = stats
        if let seed = m["seed"] as? [String: Any], let id = seed["frame_id"] as? Int,
           !rows.contains(where: { $0["id"] as? Int == id && $0["seg"] != nil }) {
            m.removeValue(forKey: "seed")
        }
        if let t = times.last,
           let phases = m["phases"] as? [[String: Any]] {
            m["phases"] = phases.compactMap { phase -> [String: Any]? in
                guard let start = phase["t0"] as? Double, start <= t else { return nil }
                var phase = phase
                phase["t1"] = min(phase["t1"] as? Double ?? t, t)
                return phase
            }
        }
        return writeManifest(m, to: folder) ? m : nil
    }

    /// Publish failure against the last atomic committed prefix, without hashing torn tails.
    static func recoverFailure(_ folder: URL, detail: String) -> [String: Any]? {
        guard var m = recover(folder) else { return nil }
        m["status"] = "failed"
        m["stop_reason"] = "failed"
        m["failure_reason_detail"] = detail
        m["disk_error"] = detail
        m["committed_prefix_only"] = true
        return writeManifest(m, to: folder) ? m : nil
    }

    /// Preserve only bounded capture diagnostics after the normal checkpoint recovery.
    /// This never extends metadata hashes, video segments, depth chunks or their prefix.
    static func preserveCaptureDiagnostics(_ diagnostics: [String: Any], in folder: URL) -> Bool {
        guard !diagnostics.isEmpty else { return true }
        guard var m = manifest(folder) else { return false }
        if var health = diagnostics["full_resolution_health"] as? [String: Any] {
            health["observation_scope"] = "runtime_capture_including_uncommitted_tail"
            m["full_resolution_health"] = health
        }
        if let coverage = diagnostics["coverage"] as? [String: Any] {
            m["coverage"] = CaptureRecoveryMetadata.coverage(coverage, committedFrames: committedFrames(folder, manifest: m))
        }
        return writeManifest(m, to: folder)
    }

    /// Copies status, stop reason and stats of a finished recording into `info`.
    static func update(_ info: inout HandheldInfo, from manifest: [String: Any], folder: URL) {
        switch manifest["status"] as? String {
        case "complete": info.bundleState = .complete
        case "failed": info.bundleState = .failed
        case "recording": info.bundleState = .recording
        default: info.bundleState = .interrupted
        }
        info.stopReason = manifest["stop_reason"] as? String
        let stats = manifest["stats"] as? [String: Any] ?? [:]
        info.durationS = stats["duration_s"] as? Double
        info.frames = stats["frames"] as? Int
        info.sizeBytes = size(of: folder)
    }

    static func committedFrames(_ folder: URL, manifest: [String: Any]) -> [[String: Any]] {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent("frames.jsonl")) else { return [] }
        let sums = (manifest["metadata"] ?? manifest["checksums"]) as? [String: Any]
        let prefix = sums?["frames.jsonl"] as? [String: Any]
        let count = prefix?["bytes"] as? Int ?? data.count
        let segments = Set(((manifest["video_segments"] as? [[String: Any]]) ?? []).compactMap { $0["index"] as? Int })
        let chunks = Set(((manifest["depth_chunks"] as? [[String: Any]]) ?? []).compactMap { $0["index"] as? Int })
        return data.prefix(max(0, count)).split(separator: 0x0A).compactMap { line in
            guard var row = (try? JSONSerialization.jsonObject(with: Data(line))) as? [String: Any] else { return nil }
            if let seg = row["seg"] as? Int, !segments.contains(seg) {
                for key in ["seg", "seg_frame", "t_rgb"] { row.removeValue(forKey: key) }
                row["rgb_dropped"] = true
            }
            if let chunk = row["chunk"] as? Int, !chunks.contains(chunk) {
                for key in ["chunk", "chunk_frame", "t_depth"] { row.removeValue(forKey: key) }
                row["depth_missing"] = true
            }
            guard row["seg"] != nil || row["chunk"] != nil || row["callback_id"] != nil else { return nil }
            return row
        }
    }

    static func size(of folder: URL) -> Int64 {
        guard let e = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.fileSizeKey]) else { return 0 }
        var total: Int64 = 0
        for case let url as URL in e {
            total += Int64((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        return total
    }

    static func freeBytes() -> Int64 {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let values = try? docs.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage ?? 0
    }

    /// Zips a recording folder (one top-level folder in the archive). The
    /// system's temporary zip is moved into place, so packing needs one extra copy at most.
    static func zip(_ folder: URL, to archive: URL) throws {
        let fm = FileManager.default
        let partial = archive.appendingPathExtension("part")
        var coordinatorError: NSError?
        var moveError: Error?
        NSFileCoordinator().coordinate(readingItemAt: folder, options: [.forUploading], error: &coordinatorError) { temp in
            do {
                try? fm.removeItem(at: partial)
                do {
                    try fm.moveItem(at: temp, to: partial)
                } catch {
                    try fm.copyItem(at: temp, to: partial)
                }
                try? fm.removeItem(at: archive)
                try fm.moveItem(at: partial, to: archive)
            } catch {
                moveError = error
            }
        }
        if let error = coordinatorError { throw error }
        if let error = moveError { throw error }
    }
}
