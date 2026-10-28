import AVFoundation
import CoreVideo
import CryptoKit
import Foundation

/// Writes one RGB-D recording ("scanforge-rgbd" v1): Sensor Lab and handheld scans. Read on the
/// PC by server/scanforge_server/handheld/bundle.py, which documents the format in full
/// (handheld fields: docs/HANDHELD-IMPL.md §2).
///
/// Folder layout:
///   manifest.json        checkpointed atomically about once a second (status, segments, chunks, stats, checksums)
///   frames.jsonl         one JSON line per frame (timestamps, where its RGB and depth are, intrinsics, exposure,
///                        attitude/gravity, tracker roi, rgb_dropped/depth_missing flags)
///   motion.jsonl         CoreMotion device motion at 100 Hz
///   calibration.json     AVCameraCalibrationData of the first depth frame (AVFoundation modes) or an ARKit note
///   video/seg_NNNN.mov   HEVC, ~5 s per segment, fragmented every second, no frame reordering
///   depth/chunk_NNNN.bin raw-DEFLATE of 30 Float32 z-depth frames in metres (row-major, little endian)
///   conf/chunk_NNNN.bin  raw-DEFLATE of the matching UInt8 confidence maps (ARKit only)
///
/// Checksums: SHA-256 of every depth/confidence chunk file (`sha256`, `conf_sha256`, computed when
/// the chunk is published) and of every finished video segment (`sha256`); `checksums` in the
/// manifest is their union at every checkpoint, plus the metadata files at finish.
///
/// Crash safety: chunk files are renamed into place only when complete, and frames.jsonl lines
/// are written right after their chunk, so an interrupted recording loses at most ~1 s of depth
/// and the unfinished part of the current video fragment.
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
    private(set) var stats = Stats()
    var sourceDropped: (rgb: Int, depth: Int) = (0, 0)
    var thermalMax = 0

    private var manifest: [String: Any]
    private let io = DispatchQueue(label: "scanforge.lab.io")
    private let framesHandle: FileHandle
    private let motionHandle: FileHandle
    private var pendingLines = Data()
    private var pendingMotion = Data()
    private let lock = NSLock()
    private var compressedBytes: Int64 = 0
    private var diskError: String?
    private var videoError: String?

    /// Bytes of compressed depth written so far (any thread).
    var depthBytesOnDisk: Int64 {
        lock.lock(); defer { lock.unlock() }
        return compressedBytes
    }

    /// Set once a disk write failed (any thread). The recording should then be stopped; it is
    /// finished with status "failed" and only data written before the failure is referenced.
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
    static func videoBitrate(width: Int, height: Int, fps: Double) -> Int {
        Int(Double(width * height) * max(fps, 1) * 0.25)
    }

    init(folder: URL, manifest: [String: Any], fps: Double) throws {
        self.folder = folder
        self.manifest = manifest
        self.fps = fps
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
        writeManifest(snapshot())
    }

    // MARK: - Input

    /// Returns the frame's ID and whether its RGB image went into the video (nil once closed).
    @discardableResult
    func append(_ frame: Frame) -> (id: Int, rgbStored: Bool)? {
        guard !closed else { return nil }
        let id = stats.frames
        stats.frames += 1
        var line: [String: Any] = ["id": id]
        for (k, v) in frame.info { line[k] = v }

        var rgbStored = false
        if let pb = frame.pixelBuffer, let t = frame.rgbTime {
            line["t_rgb"] = t
            if case let (seg, index)? = appendVideo(pb, time: t) {
                line["seg"] = seg
                line["seg_frame"] = index
                stats.rgbFrames += 1
                rgbStored = true
            } else {
                stats.rgbWriterDropped += 1
            }
        }
        if !rgbStored { line["rgb_dropped"] = true }
        if let depth = frame.depth, let size = frame.depthSize, let t = frame.depthTime {
            if let current = chunkSize, current != size { flushChunk() }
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
        if let data = try? JSONSerialization.data(withJSONObject: line) {
            pendingLines.append(data)
            pendingLines.append(0x0A)
        }
        if chunkFrames >= framesPerChunk {
            flushChunk()
        } else if chunkFrames == 0 && stats.frames % framesPerChunk == 0 {
            flushLinesOnly()  // depth stream stalled: keep frames.jsonl current anyway
        }
        return (id, rgbStored)
    }

    /// Called from the motion queue.
    func appendMotion(_ line: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: line) else { return }
        lock.lock()
        pendingMotion.append(data)
        pendingMotion.append(0x0A)
        lock.unlock()
    }

    func setCalibration(_ calibration: [String: Any]) {
        manifest["calibration_file"] = "calibration.json"
        let url = folder.appendingPathComponent("calibration.json")
        io.async { [self] in
            do {
                let data = try JSONSerialization.data(withJSONObject: calibration, options: [.prettyPrinted, .sortedKeys])
                try data.write(to: url, options: .atomic)
            } catch {
                fail(error)
            }
        }
    }

    /// Adds or replaces a manifest key; it is written with the next checkpoint (capture queue).
    func setManifestValue(_ key: String, _ value: Any) { manifest[key] = value }

    /// Ends the recording; `completion` runs on the main queue after everything is on disk,
    /// with the first disk error if any write failed (the manifest then says "failed").
    /// `stopReason` is the manifest's `stop_reason` (user, target_lost, thermal, storage,
    /// time_limit, interrupted, failed).
    func finish(status: String = "complete", stopReason: String? = nil, completion: @escaping (String?) -> Void) {
        guard !closed else { return }
        flushChunk()
        closed = true
        finishSegment()
        manifest["status"] = status
        if let stopReason { manifest["stop_reason"] = stopReason }
        if let videoError { manifest["video_error"] = videoError }
        let base = snapshot()
        finishing.notify(queue: io) { [self] in
            // Segment completion handlers have updated `segments` on the io queue by now, and
            // every frames/motion write queued before this block is on disk.
            var closing = base
            closing["depth_chunks"] = chunks
            closing["video_segments"] = segments
            if let failure {
                closing["status"] = "failed"
                closing["stop_reason"] = "failed"
                closing["disk_error"] = failure
            }
            try? framesHandle.synchronize()
            try? motionHandle.synchronize()
            var sums = checksums()
            for name in ["frames.jsonl", "motion.jsonl", "calibration.json", "capabilities.json"] {
                let url = folder.appendingPathComponent(name)
                if FileManager.default.fileExists(atPath: url.path), let digest = try? Self.sha256(of: url) {
                    sums[name] = digest
                }
            }
            closing["checksums"] = sums
            do { try writeManifestNow(closing) } catch { fail(error) }
            try? framesHandle.close()
            try? motionHandle.close()
            let failure = failure
            DispatchQueue.main.async { completion(failure) }
        }
    }

    // MARK: - Video

    private func appendVideo(_ pb: CVPixelBuffer, time: Double) -> (Int, Int)? {
        guard videoError == nil else { return nil }
        if writer == nil || time - segmentStart >= segmentSeconds {
            finishSegment()
            startSegment(width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb), time: time)
        }
        guard let input, let adaptor, input.isReadyForMoreMediaData else { return nil }
        let pts = CMTime(seconds: time, preferredTimescale: 1_000_000)
        guard adaptor.append(pb, withPresentationTime: pts) else { return nil }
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

    private func startSegment(width: Int, height: Int, time: Double) {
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
        let bitrate = Self.videoBitrate(width: width, height: height, fps: fps)
        let settings: [String: Any] = [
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

    private func finishSegment() {
        guard let w = writer, let input else { return }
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
                // The segment is final now: hash it once, before any checkpoint lists it.
                var digest: String?
                if ok { digest = try? Self.sha256(of: url) }
                if let i = segments.firstIndex(where: { $0["index"] as? Int == seg }) {
                    segments[i]["complete"] = ok
                    if let digest { segments[i]["sha256"] = digest }
                    if !ok { segments[i]["error"] = w.error?.localizedDescription ?? "unknown" }
                }
                if !ok {
                    fail(message: "Saving the video failed (segment \(seg)): \(w.error?.localizedDescription ?? "unknown error")")
                }
                finishing.leave()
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
        let entry: [String: Any] = ["index": index, "file": String(format: "depth/chunk_%04d.bin", index),
                                    "conf_file": conf.isEmpty ? (NSNull() as Any) : (String(format: "conf/chunk_%04d.bin", index) as Any),
                                    "frames": chunkFrames, "first_frame_id": chunkFirstFrame,
                                    "width": size.0, "height": size.1, "bytes_raw": depth.count]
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
                try framesHandle.write(contentsOf: lines)
                try motionHandle.write(contentsOf: motion)
                chunks.append(published)
                var s = snap
                s["depth_chunks"] = chunks
                s["video_segments"] = segments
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
        guard !lines.isEmpty || !motion.isEmpty else { return }
        io.async { [self] in
            guard failure == nil else { return }
            do {
                try framesHandle.write(contentsOf: lines)
                try motionHandle.write(contentsOf: motion)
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
        let data = try JSONSerialization.data(withJSONObject: m, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: folder.appendingPathComponent("manifest.json"), options: .atomic)
    }
}
