import ARKit
import AVFoundation
import CoreImage
import CoreMedia
import CoreMotion
import UIKit

enum LabError: LocalizedError {
    case unavailable(String)
    case configuration(String)

    var errorDescription: String? {
        switch self {
        case .unavailable(let what): return "\(what) is not available on this device."
        case .configuration(let what): return "Couldn't configure the camera: \(what)"
        }
    }
}

/// The clock of every timestamp in a recording (AVFoundation PTS, ARFrame.timestamp and
/// CMDeviceMotion.timestamp all use host time): manifest `clock_domain` "host_uptime_s".
enum HostClock {
    static func now() -> Double { CMClockGetTime(CMClockGetHostTimeClock()).seconds }
}

/// Which recorder a source serves. `.handheld` (HANDHELD-PLAN §7): rear main camera only, no
/// camera switching, stabilisation off, unfiltered depth, a larger and faster preview, live
/// feedback, and video failures stop the recording.
enum CaptureProfile {
    case lab
    case handheld
}

/// What the Lab / handheld screen shows while previewing / recording.
struct LabLive {
    var rgb: CGImage?
    var depth: CGImage?
    /// Median depth (m) of the centre 10 % of the depth map, its spread over the last second
    /// (std of the per-frame medians) and the share of valid pixels there.
    var centerDepth: Double?
    var centerJitter: Double?
    var centerValid: Double?
    var rgbFPS = 0.0
    var depthFPS = 0.0
    var frames = 0
    var droppedRGB = 0
    var droppedDepth = 0
    var seconds = 0.0
    var depthBytes: Int64 = 0
    var thermal = ProcessInfo.ThermalState.nominal
    var tracking: String?
    /// Recording frame ID and RGB time of the image in `rgb`; nil when nothing is recorded or
    /// that frame's RGB wasn't stored. A tap on the preview refers to this frame.
    var frameID: Int?
    var frameTime: Double?
    var seedFrame: LabSeedFrame?
    /// Handheld feedback as of this frame (nil in the Lab).
    var feedback: HandheldFeedback.State?
}

/// A deep copy of the exact RGB frame displayed by the preview, already accepted by the
/// encoder. Retained only until selection; capture never holds camera-owned buffers for UI.
struct LabSeedFrame {
    let recordingID: UUID
    let id: Int
    let time: Double
    let pixelBuffer: CVPixelBuffer
    let depth: Data?
    let depthSize: (Int, Int)?
    let info: [String: Any]
}

/// Shared part of the AVFoundation and ARKit sources: recording hand-off, CoreMotion logging,
/// throttled preview images and live statistics. Subclasses call `deliver` on `queue`.
class LabCaptureSource: NSObject {
    let mode: LabMode
    let format: LabFormat
    /// AVFoundation: depth filtering on. ARKit: smoothedSceneDepth instead of sceneDepth.
    let filtered: Bool
    let queue = DispatchQueue(label: "scanforge.lab.capture", qos: .userInitiated)
    /// Set before `start()`.
    var profile: CaptureProfile = .lab
    /// Handheld live feedback; runs on `queue` for every frame before it is written (adds `roi`).
    var feedback: HandheldFeedback?

    /// Called on an arbitrary queue.
    var onLive: ((LabLive) -> Void)?
    var onError: ((String) -> Void)?
    var onInterrupted: (() -> Void)?
    var onTimeLimit: (() -> Void)?
    /// A disk write failed while recording; the owner should stop the recording.
    var onWriteFailure: ((String) -> Void)?
    private var reportedWriteFailure = false
    private var seedSelected = false
    private var recordingDeadline: Double?
    private var reachedDeadline = false

    private(set) var writer: RGBDRecordingWriter?
    private let motion = CMMotionManager()
    private let motionQueue: OperationQueue = {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        return q
    }()
    /// The last ~2 s of CoreMotion samples, for the per-frame attitude/gravity (any thread).
    private let motionLock = NSLock()
    private var recentMotion: [(t: Double, q: [Double], g: [Double])] = []
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private var lastPreview = 0.0
    private var centerHistory: [(t: Double, d: Double)] = []
    private var rgbTimes: [Double] = []
    private var depthTimes: [Double] = []
    private var recordStart: Double?
    var droppedRGB = 0
    var droppedDepth = 0
    var tracking: String?
    /// Set when a recording starts: the next depth frame writes depth format + calibration.
    var describeNext = false

    private var previewWidth: CGFloat { profile == .handheld ? 960 : 480 }
    private var previewInterval: Double { profile == .handheld ? 0.066 : 0.15 }

    init(mode: LabMode, format: LabFormat, filtered: Bool) {
        self.mode = mode
        self.format = format
        self.filtered = filtered
    }

    // MARK: - Overridden by subclasses

    func start() {}
    func stop() {}
    /// Locks (or unlocks) focus, exposure and white balance. Returns a status line.
    func setCameraLocked(_ locked: Bool, completion: @escaping (String) -> Void) { completion("not supported") }
    /// Focus and expose on a point of the native landscape image (normalised, y down; the
    /// coordinate space of AVCaptureDevice points of interest).
    func focus(at point: CGPoint) {}
    /// Locks focus, exposure and white balance; `completion` (capture queue) receives the
    /// rgb_format "locks" entry: which locks took, `t_locked` (host clock) and the locked values.
    func lockForCapture(completion: @escaping ([String: Any]) -> Void) {
        completion(["focus": false, "exposure": false, "white_balance": false,
                    "error": "not supported"])
    }

    // MARK: - Recording

    func beginRecording(_ writer: RGBDRecordingWriter) {
        queue.async { [self] in
            self.writer = writer
            describeNext = true
            reportedWriteFailure = false
            seedSelected = false
            recordingDeadline = nil
            reachedDeadline = false
            recordStart = nil
            droppedRGB = 0
            droppedDepth = 0
            motionLock.lock()
            recentMotion.removeAll()
            motionLock.unlock()
            startMotion(writer)
        }
    }

    /// `completion` (main queue) receives the disk error, if saving failed.
    func endRecording(status: String, stopReason: String? = nil, completion: @escaping (String?) -> Void) {
        queue.async { [self] in
            motion.stopDeviceMotionUpdates()
            guard let writer else {
                DispatchQueue.main.async { completion(nil) }
                return
            }
            self.writer = nil
            writer.sourceDropped = (droppedRGB, droppedDepth)
            writer.finish(status: status, stopReason: stopReason, completion: completion)
        }
    }

    /// Adds or replaces a manifest key of the running recording (any thread). Applied on
    /// `queue`, so it is ordered with the frames and with `endRecording`.
    func setManifestValue(_ key: String, _ value: Any) {
        queue.async { [self] in writer?.setManifestValue(key, value) }
    }

    func setRecordingDeadline(_ time: Double) {
        queue.async { [self] in recordingDeadline = time }
    }

    func selectSeed(_ frame: LabSeedFrame, point: CGPoint, prompt: String?, completion: @escaping () -> Void) {
        queue.async { [self] in
            guard let writer, writer.recordingID == frame.recordingID, !seedSelected else { return }
            seedSelected = true
            var seed = HandheldCoordinates.seed(frameID: frame.id, time: frame.time, point: point, prompt: prompt)
            writer.setManifestValueAndCheckpoint("seed", seed)
            guard let feedback else { DispatchQueue.main.async { completion() }; return }
            feedback.seed(at: point, frame: frame) { [weak self, weak writer] box in
                // Segmentation can finish after stop/retake. Never attach its result to
                // whichever writer happens to be running by then.
                guard let self, let writer, self.writer === writer else { return }
                seed["roi"] = HandheldCoordinates.roi(box)
                writer.setManifestValueAndCheckpoint("seed", seed)
                DispatchQueue.main.async { completion() }
            }
        }
    }

    private func startMotion(_ writer: RGBDRecordingWriter) {
        guard motion.isDeviceMotionAvailable else { return }
        motion.deviceMotionUpdateInterval = 0.01
        motion.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: motionQueue) { [weak self] m, _ in
            guard let m else { return }
            let q = m.attitude.quaternion
            let quaternion = [q.x, q.y, q.z, q.w]
            let gravity = [m.gravity.x, m.gravity.y, m.gravity.z]
            writer.appendMotion([
                "t": m.timestamp,
                "clock_domain": "host_uptime_s",
                "quaternion_convention": "xyzw; reference_to_device; CoreMotion CMAttitude",
                "reference_frame": "xArbitraryZVertical",
                "q": quaternion,
                "gravity": gravity,
                "rot_rate": [m.rotationRate.x, m.rotationRate.y, m.rotationRate.z],
                "user_acc": [m.userAcceleration.x, m.userAcceleration.y, m.userAcceleration.z],
            ])
            self?.remember(t: m.timestamp, q: quaternion, g: gravity)
        }
    }

    private func remember(t: Double, q: [Double], g: [Double]) {
        motionLock.lock()
        recentMotion.append((t, q, g))
        if recentMotion.count > 200 { recentMotion.removeFirst(recentMotion.count - 200) }
        motionLock.unlock()
    }

    /// The CoreMotion sample nearest to `t`, if one is within 50 ms.
    private func nearestMotion(_ t: Double) -> (q: [Double], g: [Double])? {
        motionLock.lock()
        defer { motionLock.unlock() }
        guard let best = recentMotion.min(by: { abs($0.t - t) < abs($1.t - t) }), abs(best.t - t) <= 0.05 else { return nil }
        return (best.q, best.g)
    }

    // MARK: - Frames (on `queue`)

    func deliver(_ input: RGBDRecordingWriter.Frame) {
        var frame = input
        let now = frame.rgbTime ?? frame.depthTime ?? ProcessInfo.processInfo.systemUptime
        if writer != nil, let recordingDeadline, now >= recordingDeadline {
            if !reachedDeadline { reachedDeadline = true; onTimeLimit?() }
            return
        }
        if frame.rgbTime != nil { rgbTimes.append(now) }
        if frame.depthTime != nil { depthTimes.append(now) }
        rgbTimes.removeAll { now - $0 > 1 }
        depthTimes.removeAll { now - $0 > 1 }
        let thermal = ProcessInfo.processInfo.thermalState
        feedback?.process(&frame)
        var written: (id: Int, rgbStored: Bool)?
        if let writer {
            if recordStart == nil { recordStart = now }
            writer.thermalMax = max(writer.thermalMax, thermal.rawValue)
            var f = frame
            f.info["thermal"] = thermal.rawValue
            if let m = nearestMotion(now) {
                f.info["attitude"] = m.q
                f.info["gravity"] = m.g
            }
            written = writer.append(f)
            let failure = writer.failure ?? (profile == .handheld ? writer.videoFailure : nil)
            if let failure, !reportedWriteFailure {
                reportedWriteFailure = true
                onWriteFailure?(failure)
            }
        }
        var centre: (Double, Double)?
        if let depth = frame.depth, let size = frame.depthSize {
            centre = Self.centerStats(depth, width: size.0, height: size.1)
            if let c = centre, c.0 > 0 { centerHistory.append((now, c.0)) }
            centerHistory.removeAll { now - $0.t > 1 }
        }
        guard now - lastPreview > previewInterval else { return }
        lastPreview = now

        var live = LabLive()
        if let pb = frame.pixelBuffer {
            live.rgb = previewImage(pb)
            if let written, written.rgbStored {
                live.frameID = written.id
                live.frameTime = frame.rgbTime
                if !seedSelected, let writer, let time = frame.rgbTime, let copy = Self.deepCopy(pb) {
                    live.seedFrame = LabSeedFrame(recordingID: writer.recordingID, id: written.id, time: time, pixelBuffer: copy,
                                                 depth: frame.depth, depthSize: frame.depthSize, info: frame.info)
                }
            }
        }
        if profile == .lab, let depth = frame.depth, let size = frame.depthSize {
            live.depth = Self.depthImage(depth, width: size.0, height: size.1)
        }
        if let centre {
            live.centerDepth = centre.0 > 0 ? centre.0 : nil
            live.centerValid = centre.1
        }
        if centerHistory.count >= 5 {
            let values = centerHistory.map(\.d)
            let mean = values.reduce(0, +) / Double(values.count)
            live.centerJitter = (values.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(values.count)).squareRoot()
        }
        live.rgbFPS = Double(rgbTimes.count)
        live.depthFPS = Double(depthTimes.count)
        live.droppedRGB = droppedRGB + (writer?.stats.rgbWriterDropped ?? 0)
        live.droppedDepth = droppedDepth
        live.frames = writer?.stats.frames ?? 0
        live.seconds = recordStart.map { now - $0 } ?? 0
        live.depthBytes = writer?.depthBytesOnDisk ?? 0
        live.thermal = thermal
        live.tracking = tracking
        live.feedback = feedback?.state
        onLive?(live)
    }

    private func previewImage(_ pb: CVPixelBuffer) -> CGImage? {
        let image = CIImage(cvPixelBuffer: pb)
        let scale = previewWidth / max(image.extent.width, 1)
        let small = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        return ciContext.createCGImage(small, from: small.extent)
    }

    // MARK: - Helpers

    /// Packs a pixel buffer's rows (dropping row padding) into Data.
    static func packed(_ pb: CVPixelBuffer, bytesPerPixel: Int) -> (Data, Int, Int) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return (Data(), w, h) }
        let packedRow = w * bytesPerPixel
        if rowBytes == packedRow { return (Data(bytes: base, count: packedRow * h), w, h) }
        var data = Data(count: packedRow * h)
        data.withUnsafeMutableBytes { dst in
            for y in 0..<h {
                memcpy(dst.baseAddress! + y * packedRow, base + y * rowBytes, packedRow)
            }
        }
        return (data, w, h)
    }

    /// Copies every plane of `src` into `dst` (same size and pixel format). Returns false if a
    /// base address is missing.
    static func copyPlanes(_ src: CVPixelBuffer, into dst: CVPixelBuffer) -> Bool {
        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(dst, [])
        defer {
            CVPixelBufferUnlockBaseAddress(dst, [])
            CVPixelBufferUnlockBaseAddress(src, .readOnly)
        }
        let planes = CVPixelBufferGetPlaneCount(src)
        let h = CVPixelBufferGetHeight(src)
        for plane in 0..<max(planes, 1) {
            let srcBase = planes > 0 ? CVPixelBufferGetBaseAddressOfPlane(src, plane) : CVPixelBufferGetBaseAddress(src)
            let dstBase = planes > 0 ? CVPixelBufferGetBaseAddressOfPlane(dst, plane) : CVPixelBufferGetBaseAddress(dst)
            guard let s = srcBase, let d = dstBase else { return false }
            let srcRow = planes > 0 ? CVPixelBufferGetBytesPerRowOfPlane(src, plane) : CVPixelBufferGetBytesPerRow(src)
            let dstRow = planes > 0 ? CVPixelBufferGetBytesPerRowOfPlane(dst, plane) : CVPixelBufferGetBytesPerRow(dst)
            let rows = planes > 0 ? CVPixelBufferGetHeightOfPlane(src, plane) : h
            if srcRow == dstRow {
                memcpy(d, s, srcRow * rows)
            } else {
                for r in 0..<rows { memcpy(d + r * dstRow, s + r * srcRow, min(srcRow, dstRow)) }
            }
        }
        return true
    }

    /// A one-off deep copy (for analysis that must not hold the camera's own buffer).
    static func deepCopy(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        var out: CVPixelBuffer?
        guard CVPixelBufferCreate(kCFAllocatorDefault, CVPixelBufferGetWidth(src), CVPixelBufferGetHeight(src),
                                  CVPixelBufferGetPixelFormatType(src), attrs as CFDictionary, &out) == kCVReturnSuccess,
              let dst = out, copyPlanes(src, into: dst) else { return nil }
        return dst
    }

    /// Median of valid depths in the centre 10 % box, and the valid fraction there.
    static func centerStats(_ depth: Data, width: Int, height: Int) -> (Double, Double) {
        let bw = max(8, width / 10), bh = max(8, height / 10)
        let x0 = (width - bw) / 2, y0 = (height - bh) / 2
        var values: [Float] = []
        values.reserveCapacity(bw * bh)
        depth.withUnsafeBytes { raw in
            let f = raw.bindMemory(to: Float.self)
            guard f.count >= width * height else { return }
            for y in y0..<(y0 + bh) {
                for x in x0..<(x0 + bw) {
                    let v = f[y * width + x]
                    if v.isFinite && v > 0 { values.append(v) }
                }
            }
        }
        guard !values.isEmpty else { return (0, 0) }
        values.sort()
        return (Double(values[values.count / 2]), Double(values.count) / Double(bw * bh))
    }

    /// Colour-coded depth: red = 0.1 m … blue = 1.0 m, black = invalid.
    static func depthImage(_ depth: Data, width: Int, height: Int) -> CGImage? {
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        depth.withUnsafeBytes { raw in
            let f = raw.bindMemory(to: Float.self)
            guard f.count >= width * height else { return }
            for i in 0..<(width * height) {
                let v = f[i]
                guard v.isFinite && v > 0 else { rgba[i * 4 + 3] = 255; continue }
                let t = Double(min(max((v - 0.1) / 0.9, 0), 1))
                let (r, g, b) = hueToRGB(0.7 * t)
                rgba[i * 4] = UInt8(r * 255)
                rgba[i * 4 + 1] = UInt8(g * 255)
                rgba[i * 4 + 2] = UInt8(b * 255)
                rgba[i * 4 + 3] = 255
            }
        }
        let data = Data(rgba) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }

    private static func hueToRGB(_ h: Double) -> (Double, Double, Double) {
        let x = h * 6
        let c = 1.0
        let k = c * (1 - abs(x.truncatingRemainder(dividingBy: 2) - 1))
        switch Int(x) {
        case 0: return (c, k, 0)
        case 1: return (k, c, 0)
        case 2: return (0, c, k)
        case 3: return (0, k, c)
        case 4: return (k, 0, c)
        default: return (c, 0, k)
        }
    }

    static func rowMajor(_ m: simd_float3x3) -> [Float] {
        (0..<3).flatMap { r in (0..<3).map { c in m[c][r] } }
    }

    static func rowMajor(_ m: simd_float4x4) -> [Float] {
        (0..<4).flatMap { r in (0..<4).map { c in m[c][r] } }
    }

    static func rowMajor(_ m: matrix_float4x3) -> [Float] {
        (0..<3).flatMap { r in (0..<4).map { c in m[c][r] } }
    }

    static func floats(_ data: Data?) -> [Float]? {
        guard let data else { return nil }
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    /// calibration.json `depth_to_rgb` when depth is registered to the RGB camera (row-major 4x4).
    static let identity4x4: [Double] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    /// The manifest `depth_format` entry (HANDHELD-IMPL §2). Depth is always stored as Float32
    /// z-depth in metres, registered to the RGB image.
    static func depthFormat(accuracy: String, filtered: Bool, confidence: Bool, width: Int, height: Int,
                            fps: Double) -> [String: Any] {
        var out: [String: Any] = ["units": "m", "type": "z", "dtype": "float32", "invalid": "<=0 or non-finite", "accuracy": accuracy,
         "filtered": filtered, "registered_to_rgb": true,
         "width": width, "height": height, "fps": fps]
        if confidence { out["confidence"] = "uint8 0..2" }
        return out
    }

    /// Focus and expose on `point` (continuous auto modes), for the handheld tap.
    static func applyFocus(_ device: AVCaptureDevice, at point: CGPoint) {
        do { try device.lockForConfiguration() } catch { return }
        if device.isFocusPointOfInterestSupported { device.focusPointOfInterest = point }
        if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
        if device.isExposurePointOfInterestSupported { device.exposurePointOfInterest = point }
        if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
        if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { device.whiteBalanceMode = .continuousAutoWhiteBalance }
        device.unlockForConfiguration()
    }

    /// Locks focus, exposure and white balance; returns the rgb_format "locks" entry.
    static func applyLocks(_ device: AVCaptureDevice) -> [String: Any] {
        var locks: [String: Any] = ["focus": false, "exposure": false, "white_balance": false]
        do {
            try device.lockForConfiguration()
        } catch {
            locks["error"] = error.localizedDescription
            return locks
        }
        if device.isFocusModeSupported(.locked) { device.focusMode = .locked; locks["focus"] = true }
        if device.isExposureModeSupported(.locked) { device.exposureMode = .locked; locks["exposure"] = true }
        if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked; locks["white_balance"] = true }
        device.unlockForConfiguration()
        locks["t_locked"] = HostClock.now()
        locks["lens_position"] = Double(device.lensPosition)
        locks["exposure_s"] = device.exposureDuration.seconds
        locks["iso"] = Double(device.iso)
        return locks
    }
}

// MARK: - AVFoundation (rear LiDAR or front TrueDepth)

final class AVFLabSource: LabCaptureSource, AVCaptureDataOutputSynchronizerDelegate {
    private let session = AVCaptureSession()
    private let videoOut = AVCaptureVideoDataOutput()
    private let depthOut = AVCaptureDepthDataOutput()
    private var sync: AVCaptureDataOutputSynchronizer?
    private var device: AVCaptureDevice?
    private var observers: [NSObjectProtocol] = []
    private var fps = 30.0
    /// What the handheld profile changed on the device (manifest `camera_setup`).
    private var cameraSetup: [String: Any] = [:]

    override func start() {
        queue.async { [self] in
            do {
                try configure()
                session.startRunning()
            } catch {
                onError?(error.localizedDescription)
            }
        }
        let center = NotificationCenter.default
        observers.append(center.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session,
                                            queue: nil) { [weak self] _ in self?.onInterrupted?() })
        observers.append(center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session,
                                            queue: nil) { [weak self] note in
            let error = note.userInfo?[AVCaptureSessionErrorKey] as? Error
            self?.onError?(error?.localizedDescription ?? "Camera error")
        })
    }

    override func stop() {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
        observers.removeAll()
        queue.async { [self] in
            if session.isRunning { session.stopRunning() }
        }
    }

    private func configure() throws {
        guard let device = mode.captureDevice() else { throw LabError.unavailable(mode.title) }
        if profile == .handheld {
            // Apple's LiDAR device is a virtual LiDAR + wide YUV pair, not a switchable
            // dual/triple colour camera. Reject any source containing an ultra-wide lens.
            guard device.deviceType == .builtInLiDARDepthCamera,
                  !device.constituentDevices.contains(where: { $0.deviceType == .builtInUltraWideCamera }) else {
                throw LabError.configuration("Handheld needs the rear wide camera with LiDAR")
            }
        }
        guard let videoFormat = format.avFormat, let depthFormat = format.avDepthFormat else {
            throw LabError.configuration("no format selected")
        }
        guard let duration = HandheldConfig.avFrameDuration(for: videoFormat), duration.seconds > 0 else {
            throw LabError.configuration("the selected format has no supported frame rate")
        }
        self.device = device
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .inputPriority
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw LabError.configuration("camera input") }
        session.addInput(input)
        videoOut.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        videoOut.alwaysDiscardsLateVideoFrames = true
        guard session.canAddOutput(videoOut) else { throw LabError.configuration("video output") }
        session.addOutput(videoOut)
        depthOut.isFilteringEnabled = filtered
        depthOut.alwaysDiscardsLateDepthData = true
        guard session.canAddOutput(depthOut) else { throw LabError.configuration("depth output") }
        session.addOutput(depthOut)

        try device.lockForConfiguration()
        device.activeFormat = videoFormat
        device.activeDepthDataFormat = depthFormat
        self.fps = 1 / duration.seconds
        device.activeVideoMinFrameDuration = duration
        device.activeVideoMaxFrameDuration = duration
        if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
        if device.isAutoFocusRangeRestrictionSupported { device.autoFocusRangeRestriction = .near }
        if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
        if profile == .handheld { configureHandheld(device) }
        device.unlockForConfiguration()

        for connection in [videoOut.connection(with: .video), depthOut.connection(with: .depthData)].compactMap({ $0 }) {
            // Make the native landscape pixel contract explicit; preview rotation is UI-only.
            if connection.isVideoRotationAngleSupported(0) { connection.videoRotationAngle = 0 }
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = false
            }
        }
        if let c = videoOut.connection(with: .video) {
            if c.isVideoStabilizationSupported { c.preferredVideoStabilizationMode = .off }
            if c.isCameraIntrinsicMatrixDeliverySupported { c.isCameraIntrinsicMatrixDeliveryEnabled = true }
        }
        let sync = AVCaptureDataOutputSynchronizer(dataOutputs: [videoOut, depthOut])
        sync.setDelegate(self, queue: queue)
        self.sync = sync
    }

    /// Plan §7 (device locked for configuration): the LiDAR depth camera's colour comes from the
    /// main wide camera; it must never switch to another constituent (auto macro), and the
    /// images stay as the lens delivers them (no distortion correction, no video HDR).
    private func configureHandheld(_ device: AVCaptureDevice) {
        var setup: [String: Any] = ["device_type": device.deviceType.rawValue, "virtual": device.isVirtualDevice,
                                    "constituents": device.constituentDevices.map(\.deviceType.rawValue)]
        setup["constituent_switching"] = "single wide colour camera with LiDAR; no RGB lens switching"
        device.videoZoomFactor = min(max(1, device.minAvailableVideoZoomFactor), device.maxAvailableVideoZoomFactor)
        if device.isGeometricDistortionCorrectionSupported {
            device.isGeometricDistortionCorrectionEnabled = false
            setup["geometric_distortion_correction"] = false
        } else {
            setup["geometric_distortion_correction"] = "unsupported"
        }
        if device.activeFormat.isVideoHDRSupported {
            device.automaticallyAdjustsVideoHDREnabled = false
            device.isVideoHDREnabled = false
            setup["video_hdr"] = false
        } else {
            setup["video_hdr"] = "unsupported"
        }
        setup["auto_focus_range"] = device.isAutoFocusRangeRestrictionSupported ? "near" : "unsupported"
        cameraSetup = setup
    }

    override func setCameraLocked(_ locked: Bool, completion: @escaping (String) -> Void) {
        queue.async { [self] in
            guard let device else { return completion("no camera") }
            do {
                try device.lockForConfiguration()
                if locked {
                    if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
                    if device.isExposureModeSupported(.locked) { device.exposureMode = .locked }
                    if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
                } else {
                    if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
                    if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
                    if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                        device.whiteBalanceMode = .continuousAutoWhiteBalance
                    }
                }
                device.unlockForConfiguration()
                completion(locked ? String(format: "Locked: focus %.2f, %.1f ms, ISO %.0f", device.lensPosition,
                                           device.exposureDuration.seconds * 1000, device.iso) : "Auto")
            } catch {
                completion("lock failed: \(error.localizedDescription)")
            }
        }
    }

    override func focus(at point: CGPoint) {
        queue.async { [self] in
            if let device { LabCaptureSource.applyFocus(device, at: point) }
        }
    }

    override func lockForCapture(completion: @escaping ([String: Any]) -> Void) {
        queue.async { [self] in
            guard let device else {
                return completion(["focus": false, "exposure": false, "white_balance": false,
                                   "error": "no camera"])
            }
            completion(LabCaptureSource.applyLocks(device))
        }
    }

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer,
                                didOutput collection: AVCaptureSynchronizedDataCollection) {
        var frame = RGBDRecordingWriter.Frame(info: [:])
        if let v = collection.synchronizedData(for: videoOut) as? AVCaptureSynchronizedSampleBufferData {
            if v.sampleBufferWasDropped {
                droppedRGB += 1
            } else if let pb = CMSampleBufferGetImageBuffer(v.sampleBuffer) {
                frame.pixelBuffer = pb
                frame.rgbTime = CMSampleBufferGetPresentationTimeStamp(v.sampleBuffer).seconds
                if let data = CMGetAttachment(v.sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,
                                              attachmentModeOut: nil) as? Data, data.count >= MemoryLayout<matrix_float3x3>.size {
                    let k = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
                    frame.info["K"] = Self.rowMajor(k)
                    frame.info["K_ref"] = [CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb)]
                }
            }
        }
        if let d = collection.synchronizedData(for: depthOut) as? AVCaptureSynchronizedDepthData {
            if d.depthDataWasDropped {
                droppedDepth += 1
            } else {
                handleDepth(d.depthData, time: d.timestamp.seconds, into: &frame)
            }
        }
        if let device {
            frame.info["exposure_s"] = device.exposureDuration.seconds
            frame.info["iso"] = device.iso
            frame.info["lens_position"] = device.lensPosition
        }
        guard frame.pixelBuffer != nil || frame.depth != nil else { return }
        deliver(frame)
    }

    private func handleDepth(_ source: AVDepthData, time: Double, into frame: inout RGBDRecordingWriter.Frame) {
        let sourceType = LabFormat.fourCC(source.depthDataType)
        let depth = source.depthDataType == kCVPixelFormatType_DepthFloat32
            ? source : source.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
        let (data, w, h) = Self.packed(depth.depthDataMap, bytesPerPixel: 4)
        frame.depth = data
        frame.depthSize = (w, h)
        frame.depthTime = time
        if let writer, describeNext {
            describeNext = false
            let accuracy = source.depthDataAccuracy == .absolute ? "absolute" : "relative"
            writer.setManifestValue("depth_source", [
                "source_pixel_format": sourceType,
                "source_kind": sourceType.hasPrefix("hdis") || sourceType.hasPrefix("fdis") ? "disparity" : "depth",
                "accuracy": accuracy,
                "filtered": source.isDepthDataFiltered,
                "quality": source.depthDataQuality == .high ? "high" : "low",
                "stored": "float32 z-depth metres, converted on device from the source format",
            ])
            writer.setManifestValue("depth_format", Self.depthFormat(accuracy: accuracy, filtered: source.isDepthDataFiltered,
                                                                     confidence: false, width: w, height: h, fps: fps))
            if !cameraSetup.isEmpty { writer.setManifestValue("camera_setup", cameraSetup) }
            if let cal = source.cameraCalibrationData { writer.setCalibration(Self.calibration(cal)) }
        }
    }

    static func calibration(_ c: AVCameraCalibrationData) -> [String: Any] {
        var out: [String: Any] = [
            "source": "AVCameraCalibrationData (first depth frame)",
            "intrinsics": rowMajor(c.intrinsicMatrix),
            "intrinsics_reference": [c.intrinsicMatrixReferenceDimensions.width, c.intrinsicMatrixReferenceDimensions.height],
            "extrinsics_3x4": rowMajor(c.extrinsicMatrix),
            "pixel_size_mm": c.pixelSize,
            "distortion_center": [c.lensDistortionCenter.x, c.lensDistortionCenter.y],
            // Frames are stored as the lens delivers them (not undistorted on the phone), and
            // AVFoundation delivers depth registered to the colour image.
            "rectified": false,
            "depth_to_rgb": identity4x4,
            "depth_to_rgb_direction": "depth_to_rgb",
            "depth_to_rgb_units": "m",
            "depth_to_rgb_kind": "already_registered",
            "extrinsics_3x4_units": "mm (physical AVCameraCalibrationData; not applied to registered depth)",
        ]
        if let lut = floats(c.lensDistortionLookupTable) { out["distortion_lut"] = lut }
        if let lut = floats(c.inverseLensDistortionLookupTable) { out["inverse_distortion_lut"] = lut }
        return out
    }
}

// MARK: - ARKit sceneDepth (rear LiDAR)

final class ARKitLabSource: LabCaptureSource, ARSessionDelegate {
    private let session = ARSession()
    private var pool: CVPixelBufferPool?
    private var poolKey: (Int, Int, OSType)?
    /// ARKit's colour camera, for the per-frame ISO / lens position and the handheld locks.
    private var device: AVCaptureDevice?
    private var configuration: ARWorldTrackingConfiguration?

    override func start() {
        guard ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) else {
            onError?(LabError.unavailable("ARKit sceneDepth").localizedDescription)
            return
        }
        device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera
        session.delegate = self
        session.delegateQueue = queue
        let config = ARWorldTrackingConfiguration()
        if profile == .handheld, format.arFormat?.captureDeviceType != .builtInWideAngleCamera {
            onError?("Handheld ARKit capture needs the rear wide camera.")
            return
        }
        if let f = format.arFormat { config.videoFormat = f }
        config.frameSemantics = filtered ? [.smoothedSceneDepth] : [.sceneDepth]
        config.isAutoFocusEnabled = true
        config.videoHDRAllowed = false
        configuration = config
        session.run(config)
    }

    override func stop() {
        queue.async { [self] in session.pause() }
    }

    override func setCameraLocked(_ locked: Bool, completion: @escaping (String) -> Void) {
        queue.async {
            guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else {
                return completion("ARKit doesn't expose this camera")
            }
            do {
                try device.lockForConfiguration()
                if locked {
                    if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
                    if device.isExposureModeSupported(.locked) { device.exposureMode = .locked }
                    if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
                } else {
                    if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
                    if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
                    if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                        device.whiteBalanceMode = .continuousAutoWhiteBalance
                    }
                }
                device.unlockForConfiguration()
                completion(locked ? "Locked focus, exposure, white balance" : "Auto")
            } catch {
                completion("lock failed: \(error.localizedDescription)")
            }
        }
    }

    override func focus(at point: CGPoint) {
        queue.async {
            if let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera {
                LabCaptureSource.applyFocus(device, at: point)
            }
        }
    }

    override func lockForCapture(completion: @escaping ([String: Any]) -> Void) {
        queue.async { [self] in
            guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else {
                return completion(["focus": false, "exposure": false, "white_balance": false,
                                   "error": "ARKit doesn't expose this camera"])
            }
            // Keep ARKit from re-enabling autofocus after the explicit device lock.
            if let configuration {
                configuration.isAutoFocusEnabled = false
                session.run(configuration)
            }
            completion(LabCaptureSource.applyLocks(device))
        }
    }

    func session(_ session: ARSession, didUpdate arFrame: ARFrame) {
        var frame = RGBDRecordingWriter.Frame(info: [:])
        // Copy the camera image so ARKit's own buffer pool is never held by the video encoder.
        if let pb = copy(arFrame.capturedImage) {
            frame.pixelBuffer = pb
            frame.rgbTime = arFrame.timestamp
        } else {
            droppedRGB += 1
        }
        let camera = arFrame.camera
        frame.info["K"] = Self.rowMajor(camera.intrinsics)
        frame.info["K_ref"] = [Int(camera.imageResolution.width), Int(camera.imageResolution.height)]
        frame.info["exposure_s"] = camera.exposureDuration
        frame.info["exposure_offset"] = camera.exposureOffset
        if let device {
            frame.info["iso"] = device.iso
            frame.info["lens_position"] = device.lensPosition
        }
        frame.info["arkit_camera_to_world"] = Self.rowMajor(camera.transform)
        tracking = Self.describe(camera.trackingState)
        frame.info["arkit_tracking"] = tracking
        if let depth = filtered ? arFrame.smoothedSceneDepth : arFrame.sceneDepth {
            let (data, w, h) = Self.packed(depth.depthMap, bytesPerPixel: 4)
            frame.depth = data
            frame.depthSize = (w, h)
            frame.depthTime = arFrame.timestamp
            if let conf = depth.confidenceMap { frame.confidence = Self.packed(conf, bytesPerPixel: 1).0 }
            if let writer, describeNext {
                describeNext = false
                writer.setManifestValue("depth_source", [
                    "source_pixel_format": LabFormat.fourCC(CVPixelBufferGetPixelFormatType(depth.depthMap)),
                    "source_kind": "depth",
                    "accuracy": "unknown",
                    "filtered": filtered,
                    "stored": filtered ? "float32 metres, ARKit smoothedSceneDepth" : "float32 metres, ARKit sceneDepth",
                    "confidence": depth.confidenceMap != nil ? "uint8 0=low 1=medium 2=high" : "none",
                ])
                // ARKit doesn't document the accuracy class of sceneDepth: "unknown" until E0/E3.
                writer.setManifestValue("depth_format", Self.depthFormat(accuracy: "unknown", filtered: filtered,
                                                                         confidence: depth.confidenceMap != nil,
                                                                         width: w, height: h, fps: format.fps))
                writer.setCalibration(["source": "ARKit",
                                       "note": "ARKit provides per-frame intrinsics (frames.jsonl K, K_ref) but no lens distortion; capturedImage is not undistorted.",
                                       "rectified": false, "depth_to_rgb": Self.identity4x4])
            }
        } else {
            droppedDepth += 1
        }
        deliver(frame)
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        onError?(error.localizedDescription)
    }

    func sessionWasInterrupted(_ session: ARSession) {
        onInterrupted?()
    }

    private static func describe(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal: return "normal"
        case .notAvailable: return "notAvailable"
        case .limited(let reason):
            switch reason {
            case .initializing: return "limited:initializing"
            case .excessiveMotion: return "limited:excessiveMotion"
            case .insufficientFeatures: return "limited:insufficientFeatures"
            case .relocalizing: return "limited:relocalizing"
            @unknown default: return "limited"
            }
        }
    }

    /// Copies a (bi-planar) pixel buffer into one from our own pool.
    private func copy(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        let type = CVPixelBufferGetPixelFormatType(src)
        if pool == nil || poolKey.map({ $0 != (w, h, type) }) ?? true {
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: type,
                kCVPixelBufferWidthKey as String: w,
                kCVPixelBufferHeightKey as String: h,
                kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            ]
            var newPool: CVPixelBufferPool?
            CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &newPool)
            pool = newPool
            poolKey = (w, h, type)
        }
        guard let pool else { return nil }
        var out: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &out) == kCVReturnSuccess, let dst = out else { return nil }
        return Self.copyPlanes(src, into: dst) ? dst : nil
    }
}
