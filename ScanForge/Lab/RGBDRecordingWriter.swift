import AVFoundation
import CoreVideo
import CryptoKit
import VideoToolbox
import Foundation

/// Writes one RGB-D recording ("scanforge-rgbd" v1): Sensor Lab and handheld scans. Read on the
/// PC by server/scanforge_server/handheld/bundle.py, which documents the format in full
/// (handheld fields: docs/HANDHELD-IMPL.md §2).
///
/// Folder layout:
///   manifest.json        checkpointed atomically after chunks and segment finalisation
///   frames.jsonl         one JSON line per frame (timestamps, where its RGB and depth are, intrinsics, exposure,
///                        attitude/gravity, tracker roi, rgb_dropped/depth_missing flags)
///   motion.jsonl         CoreMotion device motion at 100 Hz
///   calibration.json     AVCameraCalibrationData of the first depth frame (AVFoundation modes) or an ARKit note
///   video/seg_NNNN.mov   HEVC, ~5 s per segment, fragmented every second, no frame reordering
///   depth/chunk_NNNN.bin raw-DEFLATE of up to 30 Float32 z-depth frames in metres (row-major, little endian)
///   conf/chunk_NNNN.bin  raw-DEFLATE of the matching UInt8 confidence maps (ARKit only)
///
/// Checksums: SHA-256 of every depth/confidence chunk file (`sha256`, `conf_sha256`, computed when
/// the chunk is published) and of every finished video segment (`sha256`); `checksums` in the
/// manifest is their union at every checkpoint, plus frames/motion prefix hashes and whole-file
/// calibration/capabilities hashes.
///
/// Crash safety: chunk files are renamed into place only when complete, and frames.jsonl lines
/// are written right after their chunk, so an interrupted recording loses at most ~1 s of depth
/// and the current unfinished video segment (up to about 5 s). Metadata prefixes are hashed.
///
/// Threading: every method except `init` must be called on the owner's capture queue. Disk
/// writes and hashing run on a private serial queue.
final class RGBDRecordingWriter {
    struct Frame {
        var pixelBuffer: CVPixelBuffer?
        var rgbTime: Double?
        var depth: Data?            // packed Float32 metres
        var depthSize: (Int, Int)?
        var confidence: Data?       // packed UInt8
        var depthTime: Double?
        var info: [String: Any]     // intrinsics, exposure, ARKit pose, roi, …
    }

    struct Stats {
        var frames = 0
        var rgbFrames = 0
        var depthFrames = 0
        var rgbWriterDropped = 0
        var firstTime: Double?
        var lastTime: Double?
    }

    let folder: URL
    /// Frame IDs restart at zero for each recording; a preview seed also needs this identity.
    let recordingID = UUID()
    private(set) var stats = Stats()
    var sourceDropped: (rgb: Int, depth: Int) = (0, 0)
    var thermalMax = 0

    private var manifest: [String: Any]
    private let io: DispatchQueue
    private let framesHandle: FileHandle
    private let motionHandle: FileHandle
    private var pendingLines = Data()
    private var pendingMotion = Data()
    // IO-queue only. Finalise copies: finalising the live state would break the next prefix.
    private var framesHash = SHA256()
    private var motionHash = SHA256()
    private var framesBytes = 0
    private var motionBytes = 0
    private var framesLines = 0
    private var motionLines = 0
    private var calibrationHash: String?
    private var capabilitiesHash: String?
    // Capture-queue only. Once written, checkpointed calibration must never change.
    private var calibrationSet = false
    // IO-queue only: the last successful atomic checkpoint, including its seed and stats.
    private var committedManifest: [String: Any]?
    private var acceptingMotion = true
    private let lock = NSLock()
    private var compressedBytes: Int64 = 0
    private var diskError: String?
    private var videoError: String?
    // Reserved once at admission; includes pending chunks/JSONL/motion and queued IO payloads.
    // Moving pending data to the IO queue does not release its reservation.
    private var payloadBudget = CapturePolicy.PayloadBudget()
    var payloadBytes: Int {
        lock.lock(); defer { lock.unlock() }
        return payloadBudget.bytes
    }

    private func reservePayload(_ count: Int) -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard diskError == nil else { return false }
        guard payloadBudget.reserve(count) else {
            diskError = "Recording payload backlog exceeded \(payloadBudget.limit) bytes (pending + queued; default 64 MiB); committed data retained."
            return false
        }
        return true
    }

    private func releasePayload(_ count: Int) {
        lock.lock(); payloadBudget.release(count); lock.unlock()
    }

    /// Bytes of compressed depth written so far (any thread).
    var depthBytesOnDisk: Int64 {
        lock.lock(); defer { lock.unlock() }
        return compressedBytes
    }

    /// First write/backlog failure (any thread). Stop recording and retain the last
    /// checkpoint with an explicit failed status and reason detail.
    var failure: String? {
        lock.lock(); defer { lock.unlock() }
        return diskError
    }

    /// The HEVC writer could not be set up or failed (capture queue). Frames then have no video.
    var videoFailure: String? { videoError }

    private func fail(_ error: Error) {
        fail(message: "Saving failed: \(error.localizedDescription)")
    }

    private func fail(message: String) {
        lock.lock()
        if diskError == nil { diskError = message }
        lock.unlock()
    }

    // video
    private let segmentSeconds = 5.0
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var segmentIndex = -1
    private var segmentStart = 0.0
    private var segmentFrames = 0
    private var segments: [[String: Any]] = []
    private let finishing = DispatchGroup()
    private let fps: Double
    private let isHandheld: Bool

    // depth
    private let framesPerChunk = 30
    private var chunkIndex = 0
    private var chunkFrames = 0
    private var chunkDepth = Data()
    private var chunkConf = Data()
    private var chunkSize: (Int, Int)?
    private var chunkFirstFrame = 0
    private var chunks: [[String: Any]] = []
    private var closed = false

    /// HEVC average bitrate (bits/s) used for a segment of this size; also the size estimate.
    static func videoBitrate(width: Int, height: Int, fps: Double, fineDetail: Bool = false) -> Int {
        Int(Double(width * height) * max(fps, 1) * (fineDetail ? 0.32 : 0.25))
    }

    #if DEBUG
    /// Test seam for a motion admission racing accepted RGB; never present in release builds.
    var onVideoAcceptedForTesting: (() -> Void)?
    #endif

    init(folder: URL, manifest: [String: Any], fps: Double,
         payloadLimit: Int = CapturePolicy.payloadLimit, ioQueue: DispatchQueue? = nil) throws {
        self.folder = folder
        io = ioQueue ?? DispatchQueue(label: "scanforge.lab.io")
        payloadBudget = CapturePolicy.PayloadBudget(limit: payloadLimit)
        self.manifest = manifest
        self.fps = fps
        isHandheld = manifest["capture_mode"] as? String == "handheld"
        let fm = FileManager.default
        for sub in ["video", "depth", "conf"] {
            try fm.createDirectory(at: folder.appendingPathComponent(sub), withIntermediateDirectories: true)
        }
        for name in ["frames.jsonl", "motion.jsonl"] {
            fm.createFile(atPath: folder.appendingPathComponent(name).path, contents: nil)
        }
        framesHandle = try FileHandle(forWritingTo: folder.appendingPathComponent("frames.jsonl"))
        motionHandle = try FileHandle(forWritingTo: folder.appendingPathComponent("motion.jsonl"))
        self.manifest["status"] = "recording"
        self.manifest["capture_mode"] = manifest["capture_mode"] ?? "lab"
        self.manifest.removeValue(forKey: "calibration_file")
        self.manifest["clock_domain"] = "host_uptime_s"
        self.manifest["app"] = HandheldConfig.appInfo
        self.manifest["motion_format"] = ["quaternion": "xyzw", "direction": "reference_to_device",
                                         "reference_frame": "xArbitraryZVertical", "clock_domain": "host_uptime_s", "hz": 100]
        io.async { [self] in
            let url = folder.appendingPathComponent("capabilities.json")
            if FileManager.default.fileExists(atPath: url.path) {
                do { capabilitiesHash = try Self.sha256(of: url) } catch { fail(error) }
            }
        }
        // No placeholder: replacing a file already hashed by a checkpoint invalidates
        // that checkpoint until the next manifest is published. Real calibration is write-once.
        writeManifest(snapshot())
    }

    // MARK: - Input

    /// Returns the frame's ID and whether its RGB image went into the video (nil once closed).
    @discardableResult
    func append(_ frame: Frame) -> (id: Int, rgbStored: Bool)? {
        guard !closed, failure == nil else { return nil }
        let id = stats.frames
        var line: [String: Any] = ["id": id]
        for (k, v) in frame.info { line[k] = v }
        // Admit the entire frame BEFORE the encoder accepts RGB. Reserve a conservative
        // envelope for the fixed writer-owned scalar keys, then return unused bytes after
        // serialisation. A motion callback cannot steal this frame's JSONL reservation.
        let metadataReservation: Int
        do { metadataReservation = try JSONSerialization.data(withJSONObject: line).count + 1024 }
        catch { fail(error); return nil }
        let hasDepth = frame.depth != nil && frame.depthSize != nil && frame.depthTime != nil
        let depthReservation = hasDepth ? (frame.depth!.count + (frame.confidence?.count ?? 0)) : 0
        guard reservePayload(metadataReservation + depthReservation) else { return nil }

        var rgbStored = false
        if let pb = frame.pixelBuffer, let t = frame.rgbTime {
            if case let (seg, index)? = appendVideo(pb, time: t) {
                line["t_rgb"] = t
                line["seg"] = seg
                line["seg_frame"] = index
                stats.rgbFrames += 1
                rgbStored = true
                #if DEBUG
                onVideoAcceptedForTesting?()
                #endif
            } else {
                stats.rgbWriterDropped += 1
                line["rgb_storage_state"] = "encoder_rejected"
            }
            if rgbStored { line["rgb_storage_state"] = "stored" }
        }
        // appendVideo may checkpoint the previous segment before this frame is added.
        stats.frames += 1
        if !rgbStored { line["rgb_dropped"] = true }
        if let depth = frame.depth, let size = frame.depthSize, let t = frame.depthTime {
            if let current = chunkSize, current != size { flushChunk() }
            // Each confidence chunk must have exactly the same number of maps as its depth
            // chunk. Split if confidence availability changes; never invent confidence.
            if chunkFrames > 0 && chunkConf.isEmpty != (frame.confidence == nil) { flushChunk() }
            chunkSize = size
            if chunkFrames == 0 { chunkFirstFrame = id }
            line["t_depth"] = t
            line["chunk"] = chunkIndex
            line["chunk_frame"] = chunkFrames
            chunkDepth.append(depth)
            if let conf = frame.confidence { chunkConf.append(conf) }
            chunkFrames += 1
            stats.depthFrames += 1
        } else {
            line["depth_missing"] = true
        }
        let t = frame.rgbTime ?? frame.depthTime
        if let t {
            if stats.firstTime == nil { stats.firstTime = t }
            stats.lastTime = t
        }
        do {
            let data = try JSONSerialization.data(withJSONObject: line)
            guard data.count + 1 <= metadataReservation else {
                fail(message: "Frame metadata exceeded its pre-encoder reservation; committed data retained.")
                return nil
            }
            releasePayload(metadataReservation - data.count - 1)
            pendingLines.append(data)
            pendingLines.append(0x0A)
        } catch { fail(error) }
        if chunkFrames >= framesPerChunk {
            flushChunk()
        } else if stats.frames % framesPerChunk == 0 {
            // Depth may have stalled mid-chunk. Publish the short chunk before its lines
            // instead of holding subsequent RGB metadata until depth resumes.
            flushChunk()
        }
        return (id, rgbStored)
    }

    /// Called from the motion queue.
    func appendMotion(_ line: [String: Any]) {
        let data: Data
        do { data = try JSONSerialization.data(withJSONObject: line) }
        catch { fail(error); return }
        guard reservePayload(data.count + 1) else { return }
        lock.lock()
        guard acceptingMotion else { lock.unlock(); releasePayload(data.count + 1); return }
        pendingMotion.append(data)
        pendingMotion.append(0x0A)
        lock.unlock()
    }

    func setCalibration(_ calibration: [String: Any]) {
        guard !closed, !calibrationSet else { return }
        calibrationSet = true
        let url = folder.appendingPathComponent("calibration.json")
        let data: Data
        do { data = try JSONSerialization.data(withJSONObject: calibration, options: [.prettyPrinted, .sortedKeys]) }
        catch { fail(error); return }
        guard reservePayload(data.count) else { return }
        io.async { [self] in
            defer { releasePayload(data.count) }
            do {
                try data.write(to: url, options: .atomic)
                // Only the first real calibration is written. Earlier checkpoints omit it;
                // later checkpoints hash these same whole-file bytes for the entire recording.
                calibrationHash = try Self.sha256(of: url)
            } catch {
                fail(error)
            }
        }
    }

    /// Adds or replaces a manifest key; it is written with the next checkpoint (capture queue).
    func setManifestValue(_ key: String, _ value: Any) { manifest[key] = value }

    /// Like `setManifestValue`, for values recovery depends on (the identity seed): publishes a
    /// checkpoint at once through the ordered chunk path, so the seed and the frame lines it
    /// points to are committed together and an interruption before the next chunk can't lose
    /// them (capture queue).
    func setManifestValueAndCheckpoint(_ key: String, _ value: Any) {
        manifest[key] = value
        guard !closed else { return }
        flushChunk()
    }

    /// Ends the recording; `completion` runs on the main queue after everything is on disk,
    /// with the first disk error if any write failed (the manifest then says "failed").
    /// `stopReason` is the manifest's `stop_reason` (user, target_lost, thermal, storage,
    /// time_limit, interrupted, failed).
    func finish(status: String = "complete", stopReason: String? = nil, completion: @escaping (String?) -> Void) {
        guard !closed else { return }
        let diagnostics = Dictionary(uniqueKeysWithValues: ["full_resolution_health", "coverage"].compactMap { key in
            manifest[key].map { (key, $0) }
        })
        lock.lock()
        acceptingMotion = false
        lock.unlock()
        // An interruption or write failure keeps the last published checkpoint. In-flight
        // IO finishes first; an open HEVC segment and pending JSONL lines are not published.
        if isHandheld && (status == "interrupted" || failure != nil || videoFailure != nil) {
            let requestedDetail = manifest["failure_reason_detail"] as? String
            closed = true
            writer?.cancelWriting()
            writer = nil
            input = nil
            adaptor = nil
            finishing.notify(queue: io) { [self] in
                try? framesHandle.close()
                try? motionHandle.close()
                let error = failure ?? videoFailure
                let recovered: [String: Any]?
                if let error { recovered = HandheldFiles.recoverFailure(folder, detail: error) }
                else { recovered = HandheldFiles.recover(folder, detail: requestedDetail) }
                if recovered == nil { fail(message: "Couldn't close the interrupted manifest.") }
                if recovered != nil, !HandheldFiles.preserveCaptureDiagnostics(diagnostics, in: folder) {
                    fail(message: "Couldn't save recovered capture diagnostics.")
                }
                let finalError = error ?? failure
                DispatchQueue.main.async { completion(finalError) }
            }
            return
        }
        flushChunk()
        closed = true
        finishSegment()
        manifest["status"] = status
        if let stopReason { manifest["stop_reason"] = stopReason }
        if let videoError { manifest["video_error"] = videoError }
        let base = snapshot()
        finishing.notify(queue: io) { [self] in
            // An asynchronous write/encoder failure may arrive after finish() was called.
            // The last atomic manifest, not partially updated hash states, is authoritative.
            if isHandheld, let error = failure {
                try? framesHandle.close()
                try? motionHandle.close()
                if HandheldFiles.recoverFailure(folder, detail: error) != nil {
                    _ = HandheldFiles.preserveCaptureDiagnostics(diagnostics, in: folder)
                }
                DispatchQueue.main.async { completion(error) }
                return
            }
            // Segment completion handlers have updated `segments` on the io queue by now, and
            // every frames/motion write queued before this block is on disk.
            var closing = base
            closing["depth_chunks"] = chunks
            closing["video_segments"] = publishedSegments
            if let failure {
                closing["status"] = "failed"
                closing["stop_reason"] = "failed"
                closing["disk_error"] = failure
            }
            try? framesHandle.synchronize()
            try? motionHandle.synchronize()
            var sums = checksums()
            // Every closed payload plus metadata (manifest cannot include its own digest).
            // Do not re-read the growing JSONL: the incremental states cover it exactly.
            if let calibrationHash { sums["calibration.json"] = calibrationHash }
            if let capabilitiesHash { sums["capabilities.json"] = capabilitiesHash }
            closing["checksums"] = sums
            do { try writeManifestNow(closing) } catch {
                fail(error)
                if isHandheld, HandheldFiles.recoverFailure(folder, detail: failure ?? "Final manifest write failed") != nil {
                    _ = HandheldFiles.preserveCaptureDiagnostics(diagnostics, in: folder)
                }
            }
            try? framesHandle.close()
            try? motionHandle.close()
            let failure = failure
            DispatchQueue.main.async { completion(failure) }
        }
    }

    // MARK: - Video

    private func appendVideo(_ pb: CVPixelBuffer, time: Double) -> (Int, Int)? {
        guard videoError == nil else { return nil }
        if let writer, writer.status == .failed || writer.status == .cancelled {
            videoError = writer.error?.localizedDescription ?? "The video encoder stopped."
            return nil
        }
        if writer == nil || time - segmentStart >= segmentSeconds {
            finishSegment()
            startSegment(width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb), time: time, pixelBuffer: pb)
        }
        guard let input, let adaptor, input.isReadyForMoreMediaData else { return nil }
        let pts = CMTime(seconds: time, preferredTimescale: 1_000_000)
        guard adaptor.append(pb, withPresentationTime: pts) else {
            if let writer, writer.status == .failed || writer.status == .cancelled {
                videoError = writer.error?.localizedDescription ?? "The video encoder rejected a frame."
            }
            return nil
        }
        let index = segmentFrames
        segmentFrames += 1
        let seg = segmentIndex
        io.async { [self] in
            if var s = segments.last, s["index"] as? Int == seg {
                s["frames"] = index + 1
                s["last_pts"] = time
                segments[segments.count - 1] = s
            }
        }
        return (segmentIndex, index)
    }

    private func startSegment(width: Int, height: Int, time: Double, pixelBuffer: CVPixelBuffer) {
        segmentIndex += 1
        segmentStart = time
        segmentFrames = 0
        let name = String(format: "video/seg_%04d.mov", segmentIndex)
        let url = folder.appendingPathComponent(name)
        let w: AVAssetWriter
        do {
            w = try AVAssetWriter(outputURL: url, fileType: .mov)
        } catch {
            videoError = "AVAssetWriter: \(error.localizedDescription)"
            return
        }
        w.movieFragmentInterval = CMTime(seconds: 1, preferredTimescale: 600)
        let capture = manifest["capture_settings"] as? [String: Any]
        let bitrate = Self.videoBitrate(width: width, height: height, fps: fps,
                                        fineDetail: capture?["fine_detail_encoding"] as? Bool == true)
        var settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: bitrate,
                AVVideoExpectedSourceFrameRateKey: Int(fps.rounded()),
                AVVideoMaxKeyFrameIntervalKey: max(1, Int(fps.rounded())),
                AVVideoAllowFrameReorderingKey: false,
            ],
        ]
        let type = CVPixelBufferGetPixelFormatType(pixelBuffer)
        if type == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || type == kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange {
            var compression = settings[AVVideoCompressionPropertiesKey] as? [String: Any] ?? [:]
            compression[AVVideoProfileLevelKey] = kVTProfileLevel_HEVC_Main10_AutoLevel
            settings[AVVideoCompressionPropertiesKey] = compression
            // The bundle declares Apple Log. Do not substitute HLG or BT.709 transfer tags.
        } else if let color = Self.colorProperties(for: pixelBuffer) { settings[AVVideoColorPropertiesKey] = color }
        guard w.canApply(outputSettings: settings, forMediaType: .video) else {
            videoError = "HEVC output settings (including supplied color tags) are unsupported"
            return
        }
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = true
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        guard w.canAdd(input) else { videoError = "HEVC \(width)x\(height) not accepted"; return }
        w.add(input)
        guard w.startWriting() else { videoError = w.error?.localizedDescription ?? "startWriting failed"; return }
        w.startSession(atSourceTime: CMTime(seconds: time, preferredTimescale: 1_000_000))
        writer = w
        self.input = input
        self.adaptor = adaptor
        let entry: [String: Any] = ["index": segmentIndex, "file": name, "width": width, "height": height,
                                    "bitrate": bitrate, "frames": 0, "first_pts": time, "last_pts": time,
                                    "complete": false]
        io.async { [self] in segments.append(entry) }
    }

    static func colorProperties(for pixelBuffer: CVPixelBuffer) -> [String: Any]? {
        var color: [String: Any] = [:]
        for (key, attachment) in [(AVVideoColorPrimariesKey, kCVImageBufferColorPrimariesKey),
                                  (AVVideoTransferFunctionKey, kCVImageBufferTransferFunctionKey),
                                  (AVVideoYCbCrMatrixKey, kCVImageBufferYCbCrMatrixKey)] {
            if let value = CVBufferCopyAttachment(pixelBuffer, attachment, nil) as? String { color[key] = value }
        }
        // AVVideoSettings.h requires the complete triple. Never invent missing tags.
        return color.count == 3 ? color : nil
    }

    private func finishSegment() {
        guard let w = writer, let input else { return }
        // Enqueue every frame in this segment (including a partial depth chunk) before
        // finishWriting can enqueue its completion checkpoint on the serial IO queue.
        // The frame that starts the next segment has not been added to pendingLines yet.
        flushChunk()
        writer = nil
        self.input = nil
        adaptor = nil
        let seg = segmentIndex
        let url = w.outputURL
        input.markAsFinished()
        finishing.enter()
        w.finishWriting { [self] in
            let ok = w.status == .completed
            io.async { [self] in
                defer { finishing.leave() }
                // The segment is final now: hash it once, before any checkpoint lists it.
                var digest: String?
                if ok {
                    do { digest = try Self.sha256(of: url) } catch { fail(error) }
                }
                if let i = segments.firstIndex(where: { $0["index"] as? Int == seg }) {
                    segments[i]["complete"] = ok
                    if let digest { segments[i]["sha256"] = digest }
                    if !ok { segments[i]["error"] = w.error?.localizedDescription ?? "unknown" }
                }
                if !ok {
                    fail(message: "Saving the video failed (segment \(seg)): \(w.error?.localizedDescription ?? "unknown error")")
                }
                if isHandheld, ok, failure == nil, var checkpoint = committedManifest {
                    // Do not wait for another depth chunk: it may never arrive. Reuse the
                    // committed capture snapshot (including the seed), never a stale snapshot
                    // from when this asynchronous finalisation started. All metadata writes,
                    // prefix hashes, chunk checkpoints and this publish share the serial IO
                    // queue, so writeManifestNow sees the current committed metadata prefix.
                    checkpoint["video_segments"] = publishedSegments
                    checkpoint["updated"] = ISO8601DateFormatter().string(from: Date())
                    do { try writeManifestNow(checkpoint) } catch { fail(error) }
                }
            }
        }
    }

    // MARK: - Depth chunks

    private func flushChunk() {
        guard chunkFrames > 0, let size = chunkSize else {
            flushLinesOnly()
            return
        }
        let index = chunkIndex
        let depth = chunkDepth
        let conf = chunkConf
        var entry: [String: Any] = ["index": index, "file": String(format: "depth/chunk_%04d.bin", index),
                                    "frames": chunkFrames, "first_frame_id": chunkFirstFrame,
                                    "width": size.0, "height": size.1, "bytes_raw": depth.count]
        if !conf.isEmpty { entry["conf_file"] = String(format: "conf/chunk_%04d.bin", index) }
        let lines = pendingLines
        chunkIndex += 1
        chunkFrames = 0
        chunkDepth = Data()
        chunkConf = Data()
        pendingLines = Data()
        let snap = snapshot()
        lock.lock()
        let motion = pendingMotion
        pendingMotion = Data()
        lock.unlock()
        io.async { [self] in
            defer { releasePayload(depth.count + conf.count + lines.count + motion.count) }
            guard failure == nil else { return }
            // Order matters for crash safety: chunk files, then the frame lines that point into
            // them, then the manifest that lists the chunk. A failure stops before publishing.
            do {
                var published = entry
                var written: Int64 = 0
                let d = try Self.writeCompressed(depth, to: folder.appendingPathComponent(entry["file"] as! String))
                published["sha256"] = d.sha256
                written += d.bytes
                if !conf.isEmpty {
                    let c = try Self.writeCompressed(conf, to: folder.appendingPathComponent(entry["conf_file"] as! String))
                    published["conf_sha256"] = c.sha256
                    written += c.bytes
                }
                try writeMetadata(lines: lines, motion: motion)
                chunks.append(published)
                var s = snap
                s["depth_chunks"] = chunks
                s["video_segments"] = publishedSegments
                s["checksums"] = checksums()
                try writeManifestNow(s)
                lock.lock()
                compressedBytes += written
                lock.unlock()
            } catch {
                fail(error)
            }
        }
    }

    /// Frames without depth (or the tail after the last chunk) still get their lines written.
    private func flushLinesOnly() {
        let lines = pendingLines
        pendingLines = Data()
        lock.lock()
        let motion = pendingMotion
        pendingMotion = Data()
        lock.unlock()
        // Even an empty boundary must checkpoint capture-side changes such as a seed
        // selected since the last full chunk; segment finalisation reuses this snapshot.
        let snap = snapshot()
        io.async { [self] in
            defer { releasePayload(lines.count + motion.count) }
            guard failure == nil else { return }
            do {
                try writeMetadata(lines: lines, motion: motion)
                var s = snap
                s["depth_chunks"] = chunks
                s["video_segments"] = publishedSegments
                try writeManifestNow(s)
            } catch {
                fail(error)
            }
        }
    }

    /// Raw DEFLATE (NSData .zlib = RFC 1951 without header; Python: zlib.decompress(b, -15)).
    /// Returns the bytes on disk and their SHA-256 (hex).
    private static func writeCompressed(_ data: Data, to url: URL) throws -> (bytes: Int64, sha256: String) {
        let packed = try (data as NSData).compressed(using: .zlib) as Data
        let tmp = url.appendingPathExtension("tmp")
        try packed.write(to: tmp)
        try? FileManager.default.removeItem(at: url)
        try FileManager.default.moveItem(at: tmp, to: url)
        return (Int64(packed.count), hex(SHA256.hash(data: packed)))
    }

    // MARK: - Checksums

    private var publishedSegments: [[String: Any]] {
        // Legacy Lab readers can recover fragmented, open video. Handheld commits only
        // finalised, hashed segments and drops the unfinished half on interrupted ingest.
        isHandheld ? segments.filter { $0["complete"] as? Bool == true && $0["sha256"] is String } : segments
    }

    private func writeMetadata(lines: Data, motion: Data) throws {
        try framesHandle.write(contentsOf: lines)
        framesHash.update(data: lines)
        framesBytes += lines.count
        framesLines += lines.reduce(0) { $0 + ($1 == 0x0A ? 1 : 0) }
        try motionHandle.write(contentsOf: motion)
        motionHash.update(data: motion)
        motionBytes += motion.count
        motionLines += motion.reduce(0) { $0 + ($1 == 0x0A ? 1 : 0) }
    }

    static func hex(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }

    /// SHA-256 (hex) of a whole file, read in 1 MiB blocks.
    static func sha256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let block = try handle.read(upToCount: 1 << 20), !block.isEmpty {
            hasher.update(data: block)
        }
        return hex(hasher.finalize())
    }

    /// Union of the published chunk and finished segment checksums (io queue).
    private func checksums() -> [String: String] {
        var out: [String: String] = [:]
        for c in chunks {
            if let file = c["file"] as? String, let sum = c["sha256"] as? String { out[file] = sum }
            if let file = c["conf_file"] as? String, let sum = c["conf_sha256"] as? String { out[file] = sum }
        }
        for s in segments {
            if let file = s["file"] as? String, let sum = s["sha256"] as? String { out[file] = sum }
        }
        return out
    }

    // MARK: - Manifest

    /// Capture-queue view of the counters; segment/chunk lists are filled in on the io queue.
    private func snapshot() -> [String: Any] {
        var m = manifest
        let duration = (stats.lastTime ?? 0) - (stats.firstTime ?? 0)
        m["stats"] = ["frames": stats.frames, "rgb_frames": stats.rgbFrames, "depth_frames": stats.depthFrames,
                      "rgb_writer_dropped": stats.rgbWriterDropped, "rgb_source_dropped": sourceDropped.rgb,
                      "depth_source_dropped": sourceDropped.depth, "duration_s": duration,
                      "thermal_max": thermalMax]
        m["updated"] = ISO8601DateFormatter().string(from: Date())
        return m
    }

    private func writeManifest(_ m: [String: Any]) {
        io.async { [self] in
            do { try writeManifestNow(m) } catch { fail(error) }
        }
    }

    private func writeManifestNow(_ m: [String: Any]) throws {
        try framesHandle.synchronize()
        try motionHandle.synchronize()
        var m = m
        var f = framesHash, motion = motionHash
        // checksums' prefix form is shared with bundle.py. `lines` also bounds JSONL parsing.
        var sums: [String: Any] = checksums().mapValues { $0 as Any }
        if let existing = m["checksums"] as? [String: Any] { sums.merge(existing) { _, new in new } }
        sums["frames.jsonl"] = ["bytes": framesBytes, "lines": framesLines, "sha256": Self.hex(f.finalize())]
        sums["motion.jsonl"] = ["bytes": motionBytes, "lines": motionLines, "sha256": Self.hex(motion.finalize())]
        if let calibrationHash {
            sums["calibration.json"] = calibrationHash
            m["calibration_file"] = "calibration.json"
        } else {
            m.removeValue(forKey: "calibration_file")
        }
        if let capabilitiesHash { sums["capabilities.json"] = capabilitiesHash }
        var metadata: [String: Any] = ["frames.jsonl": sums["frames.jsonl"]!, "motion.jsonl": sums["motion.jsonl"]!]
        // No byte limit for calibration: both entries describe the whole file, never a prefix.
        if let calibrationHash { metadata["calibration.json"] = ["sha256": calibrationHash] }
        m["metadata"] = metadata
        m["checksums"] = sums
        let data = try JSONSerialization.data(withJSONObject: m, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: folder.appendingPathComponent("manifest.json"), options: .atomic)
        committedManifest = m
    }
}
