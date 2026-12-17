import ARKit
import AVFoundation
import CoreImage
import CoreMedia
import CoreMotion
import ImageIO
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
    var nearFocusMetres: Double?
    var exposureWarning: String?
    var usableSample: Bool?
    var attitude: [Double]?
}

/// A deep copy of the exact RGB frame displayed by the preview. A negative id is
/// preview-only and must never be written as a recording seed.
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
    var exposurePolicy: CaptureExposurePolicy = .legacy
    var handheldWorkflow: CaptureWorkflow = .inHand
    var requestedGlobalToneMapping = true
    /// Initial capture settings, updated on the capture queue after configuration and preparation.
    var handheldSettings: [String: Any] = [:]
    /// Handheld live feedback; runs on `queue` for every frame before it is written (adds `roi`).
    var feedback: HandheldFeedback?
    /// Optional world-coverage worker. Submission happens only after writer admission.
    var coverage: CaptureCoverage?

    /// Called on an arbitrary queue.
    var onLive: ((LabLive) -> Void)?
    var onError: ((String) -> Void)?
    var onInterrupted: (() -> Void)?
    var onTimeLimit: (() -> Void)?
    /// A disk write failed while recording; the owner should stop the recording.
    var onWriteFailure: ((String) -> Void)?
    private var reportedWriteFailure = false
    /// The first delivered RGB buffer of a recording has been compared with the selected format.
    private var checkedRGBSize = false
    private var rgbSizeMismatch = false
    private var storedRGBWithDepth = 0
    private var seedSelected = false
    /// Ready, before recording: preview images stay tappable so that further objects can be added (multi-tap).
    private var previewCompanionsOpen = false
    let previewID = UUID()
    private var pendingManifest: [String: Any] = [:]
    private var seedFrameIDs: [Double: Int] = [:]
    private var trackedSeedRequest: (prompt: String?, completion: (Bool) -> Void)?
    private(set) var recordingDeadline: Double?
    private(set) var inScan = false
    private var expectedDepth = 0.0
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
    /// |rotation rate| (rad/s) of recent CoreMotion samples, for the "moving too fast" warning.
    private var recentGyro: [(t: Double, rate: Double)] = []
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
            for (key, value) in pendingManifest { writer.setManifestValue(key, value) }
            pendingManifest.removeAll()
            if !handheldSettings.isEmpty { writer.setManifestValue("capture_settings", handheldSettings) }
            describeNext = true
            reportedWriteFailure = false
            checkedRGBSize = false
            rgbSizeMismatch = false
            storedRGBWithDepth = 0
            expectedDepth = 0
            inScan = false
            seedSelected = false
            previewCompanionsOpen = false
            seedFrameIDs.removeAll()
            trackedSeedRequest = nil
            recordingDeadline = nil
            reachedDeadline = false
            recordStart = nil
            droppedRGB = 0
            droppedDepth = 0
            motionLock.lock()
            recentMotion.removeAll()
            recentGyro.removeAll()
            motionLock.unlock()
            startMotion(writer)
        }
    }

    /// Main-queue completion receives the disk error and independent resolution health.
    /// A disk/encoder recovery must not erase the next capture's fallback decision.
    func endRecording(status: String, stopReason: String? = nil, completion: @escaping (String?, String?) -> Void) {
        feedback?.resetDistanceAssociation(reason: "recording_ended_\(stopReason ?? status)")
        queue.async { [self] in
            motion.stopDeviceMotionUpdates()
            guard let writer else {
                DispatchQueue.main.async { completion(nil, nil) }
                return
            }
            self.writer = nil
            trackedSeedRequest = nil
            seedFrameIDs.removeAll()
            writer.sourceDropped = (droppedRGB, droppedDepth)
            var resolutionFailure: String?
            if profile == .handheld, mode == .rearLiDAR, format.width == CaptureResolution.full.width,
               format.height == CaptureResolution.full.height {
                let rgbDrops = droppedRGB + writer.stats.rgbWriterDropped
                let rgbAttempts = writer.stats.rgbFrames + rgbDrops
                let thermalSerious = stopReason == "thermal"
                    || writer.thermalMax >= ProcessInfo.ThermalState.serious.rawValue
                let failure = rgbSizeMismatch ? "previous_full_delivered_size_mismatch" :
                    AutomaticCameraSetup.fullResolutionFailure(rgbAttempts: rgbAttempts, rgbDrops: rgbDrops,
                        rgbWithDepth: storedRGBWithDepth, thermalSerious: thermalSerious, expectedDepth: expectedDepth)
                var health: [String: Any] = ["version": AutomaticCameraSetup.version, "rgb_attempts": rgbAttempts,
                    "rgb_flagged_or_encoder_dropped": rgbDrops, "rgb_stored": writer.stats.rgbFrames,
                    "expected_depth_frames": expectedDepth, "stored_rgb_with_depth_same_callback": storedRGBWithDepth, "thermal_serious": thermalSerious,
                    "state": failure != nil ? "full_suspended" : (rgbAttempts == 0 ? "no_observations" : "within_provisional_limits")]
                if rgbAttempts > 0 { health["rgb_drop_fraction"] = Double(rgbDrops) / Double(rgbAttempts) }
                if writer.stats.rgbFrames > 0 {
                    health["stored_rgb_with_depth_fraction"] = Double(storedRGBWithDepth) / Double(writer.stats.rgbFrames)
                }
                if let failure { health["fallback_reason"] = failure }
                resolutionFailure = failure
                writer.setManifestValue("full_resolution_health", health)
            }
            let fallback = resolutionFailure
            writer.finish(status: status, stopReason: stopReason) { error in completion(error, fallback) }
        }
    }

    /// Adds or replaces a manifest key of the running recording (any thread). Applied on
    /// `queue`, so it is ordered with the frames and with `endRecording`.
    func setManifestValue(_ key: String, _ value: Any) {
        queue.async { [self] in
            if let writer { writer.setManifestValue(key, value) }
            else { pendingManifest[key] = value }
        }
    }

    /// Object identification happens before a writer is attached. This image is
    /// not falsely labelled as an encoded frame; recording gets a fresh seed.
    func selectPreviewSeed(_ frame: LabSeedFrame, point: CGPoint, completion: @escaping () -> Void) {
        queue.async { [self] in
            guard writer == nil, frame.recordingID == previewID, frame.id < 0, let feedback else { return }
            seedSelected = true
            feedback.seed(at: point, frame: frame) { [weak self] _, _, _ in
                guard let self, self.writer == nil else { return }
                DispatchQueue.main.async { completion() }
            }
        }
    }

    /// Native-image intrinsics (row-major K and its reference size) of the recording, for the phone's plane fit under
    /// a surface rectangle; set when the recording's calibration is written (capture queue).
    var surfaceIntrinsics: (k: [Double], reference: (Double, Double))?

    /// Scene mode: nothing to follow on the preview; the selection only starts camera preparation.
    func selectPreviewScene(_ frame: LabSeedFrame, completion: @escaping () -> Void) {
        queue.async { [self] in
            guard writer == nil, frame.recordingID == previewID, frame.id < 0 else { return }
            seedSelected = true
            DispatchQueue.main.async { completion() }
        }
    }

    /// Scene mode: the recording's anchor on the recorded frame `frame` (its centre; no prompt, no object) and the
    /// `scan_request` of a scene, with no selection.
    func selectSceneAnchor(_ frame: LabSeedFrame, completion: @escaping () -> Void) {
        queue.async { [self] in
            guard let writer, writer.recordingID == frame.recordingID, frame.id >= 0, !seedSelected else { return }
            seedSelected = true
            writer.setManifestValue("scan_request", [
                "schema": SurfaceSelection.schema, "mode": "scene",
                "target": ["id": "scene-1", "kind": "static_world"], "tracking": ["source": "static_world"],
                "selections": [] as [[String: Any]], "calibration_groups": [["id": "g1", "frames": "all"]],
            ] as [String: Any])
            let seed = HandheldCoordinates.seed(frameID: frame.id, time: frame.time, point: CGPoint(x: 0.5, y: 0.5),
                                                prompt: nil)
            writer.setManifestValueAndCheckpoint("seed", seed)
            DispatchQueue.main.async { completion() }
        }
    }

    /// Surface mode: the dragged region's bounding box starts the box tracker on the preview image.
    func selectPreviewRegion(_ frame: LabSeedFrame, box: CGRect, completion: @escaping () -> Void) {
        queue.async { [self] in
            guard writer == nil, frame.recordingID == previewID, frame.id < 0, let feedback else { return }
            seedSelected = true
            feedback.seed(box: box, frame: frame) { [weak self] in
                guard let self, self.writer == nil else { return }
                DispatchQueue.main.async { completion() }
            }
        }
    }

    /// Surface mode: commit the rectangle on the recorded frame `frame`. The seed is its centre (no prompt), the
    /// `scan_request` its corners and, when the frame has depth and the recording intrinsics, the plane under it.
    /// `completion(false)` when the corners are not a usable rectangle on this frame.
    func selectSurface(_ frame: LabSeedFrame, corners: [CGPoint], completion: @escaping (Bool) -> Void) {
        queue.async { [self] in
            guard let writer, writer.recordingID == frame.recordingID, frame.id >= 0, !seedSelected,
                  let ordered = SurfaceSelection.ordered(corners) else {
                DispatchQueue.main.async { completion(false) }
                return
            }
            var plane: SurfaceSelection.Plane?
            if let depth = Self.floats(frame.depth), let size = frame.depthSize, let intrinsics = surfaceIntrinsics {
                plane = SurfaceSelection.planeFit(depth: depth, width: size.0, height: size.1, corners: ordered,
                                                  K: intrinsics.k, reference: intrinsics.reference)
            }
            guard let request = SurfaceSelection.scanRequest(frameID: frame.id, time: frame.time, corners: ordered,
                                                             plane: plane) else {
                DispatchQueue.main.async { completion(false) }
                return
            }
            seedSelected = true
            writer.setManifestValue("scan_request", request)
            let seed = HandheldCoordinates.seed(frameID: frame.id, time: frame.time,
                                                point: SurfaceSelection.seedPoint(ordered), prompt: nil)
            writer.setManifestValueAndCheckpoint("seed", seed)
            DispatchQueue.main.async { completion(true) }
        }
    }

    /// Adds another object of a multi-tap scan on the preview (before a writer exists).
    func addPreviewCompanion(_ frame: LabSeedFrame, point: CGPoint, completion: @escaping (Bool) -> Void) {
        queue.async { [self] in
            guard writer == nil, frame.recordingID == previewID, frame.id < 0, let feedback else {
                completion(false)
                return
            }
            feedback.addCompanion(at: point, frame: frame, completion: completion)
        }
    }

    func removePreviewCompanion(at index: Int) {
        queue.async { [self] in feedback?.removeCompanion(at: index) }
    }

    /// Whether preview images are published for taps after the first object was selected (any thread).
    func setPreviewCompanionsOpen(_ open: Bool) {
        queue.async { [self] in previewCompanionsOpen = open && writer == nil }
    }

    /// Keep the preview's object identity. Commit its first successful mask on
    /// an exact writer-admitted RGB timestamp, without reseeding from a later UI.
    func awaitTrackedRecordingSeed(prompt: String?, completion: @escaping (Bool) -> Void) {
        queue.async { [self] in
            guard writer != nil, !seedSelected else { return }
            trackedSeedRequest = (prompt, completion)
        }
    }

    func acceptRecordingSegmentation(_ result: LiveSegmenter.FrameResult) {
        queue.async { [self] in
            guard let writer, let request = trackedSeedRequest, !seedSelected,
                  let frameID = seedFrameIDs[result.time] else { return }
            guard let mask = result.mask, mask.time == result.time,
                  let point = mask.selectionPoint else {
                trackedSeedRequest = nil
                DispatchQueue.main.async { request.completion(false) }
                return
            }
            var seed = HandheldCoordinates.seed(frameID: frameID, time: result.time, point: point, prompt: request.prompt)
            seed["selection_source"] = "preview_object_track_exact_recorded_mask"
            seed["mask_time"] = mask.time
            writer.setManifestValueAndCheckpoint("seed", seed)
            seedSelected = true
            trackedSeedRequest = nil
            seedFrameIDs.removeAll()
            DispatchQueue.main.async { request.completion(true) }
        }
    }

    /// Capture queue. Merge new setup evidence while keeping the recording-time selection metadata.
    func recordAutomaticSetup(_ fields: [String: Any]) {
        guard var setup = handheldSettings["auto_setup"] as? [String: Any] else { return }
        setup.merge(fields) { _, new in new }
        handheldSettings["auto_setup"] = setup
        writer?.setManifestValue("capture_settings", handheldSettings)
    }

    func setRecordingDeadline(_ time: Double, scanning: Bool = false) {
        queue.async { [self] in recordingDeadline = time; inScan = scanning }
    }

    /// `companions`: box centres of the added objects of a multi-tap scan on this same frame; they are committed
    /// with the seed as the recording's `scan_request` (docs/SCAN-MODES.md), and their trackers stop.
    /// `parts`: loops round parts of the object on this frame (milestone 3): the tap then tracks only and the parts
    /// are the output.
    func selectSeed(_ frame: LabSeedFrame, point: CGPoint, prompt: String?, companions: [CGPoint] = [],
                    mode: String = "normal_object", parts: [[CGPoint]] = [], completion: @escaping () -> Void) {
        queue.async { [self] in
            guard let writer, writer.recordingID == frame.recordingID, frame.id >= 0, !seedSelected else { return }
            seedSelected = true
            var seed = HandheldCoordinates.seed(frameID: frame.id, time: frame.time, point: point, prompt: prompt)
            if !parts.isEmpty {
                if let request = PartSelection.scanRequest(frameID: frame.id, time: frame.time, tap: point,
                                                           prompt: prompt, parts: parts, mode: mode) {
                    writer.setManifestValue("scan_request", request)
                } else {
                    // Never a silent whole object instead of the parts: the PC sees why there is no part request.
                    writer.setManifestValue("part_selection_failed", parts.map { $0.map { [Double($0.x), Double($0.y)] } })
                }
            } else if let request = MultiTapSelection.scanRequest(frameID: frame.id, time: frame.time,
                                                                  points: [point] + companions, prompt: prompt, mode: mode) {
                writer.setManifestValue("scan_request", request)
            }
            // Always: an addition still being segmented must not land after the taps were committed.
            feedback?.clearCompanions()
            writer.setManifestValueAndCheckpoint("seed", seed)
            guard let feedback else { DispatchQueue.main.async { completion() }; return }
            feedback.seed(at: point, frame: frame) { [weak self, weak writer] box, roiSource, livePrompt in
                // Segmentation can finish after stop/retake. Never attach its result to
                // whichever writer happens to be running by then.
                guard let self, let writer, self.writer === writer else { return }
                seed["roi"] = HandheldCoordinates.roi(box)
                seed["roi_source"] = roiSource
                seed["live_segmentation_prompt"] = livePrompt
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
            let r = m.rotationRate
            self?.remember(t: m.timestamp, q: quaternion, g: gravity, gyro: (r.x * r.x + r.y * r.y + r.z * r.z).squareRoot())
        }
    }

    private func remember(t: Double, q: [Double], g: [Double], gyro: Double) {
        motionLock.lock()
        recentMotion.append((t, q, g))
        if recentMotion.count > 200 { recentMotion.removeFirst(recentMotion.count - 200) }
        recentGyro.append((t, gyro))
        if recentGyro.count > 200 { recentGyro.removeFirst(recentGyro.count - 200) }
        motionLock.unlock()
    }

    /// Mean |rotation rate| of the CoreMotion samples within 20 ms of `t` (rad/s), nil without any.
    private func gyroRate(around t: Double) -> Double? {
        motionLock.lock()
        defer { motionLock.unlock() }
        let near = recentGyro.filter { abs($0.t - t) <= 0.02 }.map(\.rate)
        return near.isEmpty ? nil : near.reduce(0, +) / Double(near.count)
    }

    /// The CoreMotion sample nearest to `t`, if one is within 50 ms.
    private func nearestMotion(_ t: Double) -> (t: Double, q: [Double], g: [Double])? {
        motionLock.lock()
        defer { motionLock.unlock() }
        guard let best = recentMotion.min(by: { abs($0.t - t) < abs($1.t - t) }), abs(best.t - t) <= 0.05 else { return nil }
        return best
    }

    // MARK: - Frames (on `queue`)

    func observeQuality(_ frame: inout RGBDRecordingWriter.Frame) {}

    func deliver(_ input: RGBDRecordingWriter.Frame) {
        var frame = input
        let now = frame.rgbTime ?? frame.depthTime ?? HostClock.now()
        if writer != nil, let recordingDeadline, now >= recordingDeadline {
            if !reachedDeadline { reachedDeadline = true; onTimeLimit?() }
            return
        }
        if frame.rgbTime != nil { rgbTimes.append(now) }
        if let time = frame.depthTime { depthTimes.append(time) }
        rgbTimes.removeAll { now - $0 > 1 }
        depthTimes.removeAll { now - $0 > 1 }
        let thermal = ProcessInfo.processInfo.thermalState
        // The phone's rotation rate at this frame, for the "moving too fast" warning; recorded as frame metadata.
        if frame.rgbTime != nil, let gyro = gyroRate(around: now) { frame.info["gyro_rad_s"] = gyro }
        if let m = nearestMotion(now) {
            frame.info["attitude"] = m.q
            frame.info["gravity"] = m.g
            frame.info["motion_sample_timestamp"] = m.t
            frame.info["motion_association_error_s"] = m.t - now
        }
        feedback?.process(&frame)
        observeQuality(&frame)
        var written: (id: Int, rgbStored: Bool)?
        if let writer {
            if recordStart == nil { recordStart = now }
            writer.thermalMax = max(writer.thermalMax, thermal.rawValue)
            var f = frame
            f.info["thermal"] = thermal.rawValue
            f.info["writer_payload_bytes"] = writer.payloadBytes
            if !checkedRGBSize, let pb = frame.pixelBuffer {
                // The recording must be the size its manifest names: stop with a failure instead of recording another.
                checkedRGBSize = true
                let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
                writer.setManifestValue("rgb_delivered_size", [w, h])
                recordAutomaticSetup(["resolution_actual": "\(w)x\(h)",
                    "resolution_readback": w == format.width && h == format.height ? "matched" : "mismatch"])
                if mode == .rearLiDAR, format.avFormat != nil, w != format.width || h != format.height, !reportedWriteFailure {
                    rgbSizeMismatch = true
                    reportedWriteFailure = true
                    onWriteFailure?("The camera delivered \(w)×\(h) images instead of the selected \(format.width)×\(format.height). The recording was stopped; choose the other resolution or retake.")
                    return
                }
            }
            written = writer.append(f)
            if written?.rgbStored == true { expectedDepth += frame.info["expected_depth_share"] as? Double ?? 1 }
            if profile == .handheld, !seedSelected, let written, written.rgbStored, let time = frame.rgbTime {
                seedFrameIDs[time] = written.id
                // Only frame IDs are retained, never pixels. Allow a bounded
                // asynchronous inference to finish without substituting timestamps.
                if seedFrameIDs.count > 90, let oldest = seedFrameIDs.keys.min() {
                    seedFrameIDs.removeValue(forKey: oldest)
                }
            }
            if written?.rgbStored == true, frame.depth != nil, frame.depthSize != nil, frame.depthTime != nil {
                storedRGBWithDepth += 1
            }
            let failure = writer.failure ?? (profile == .handheld ? writer.videoFailure : nil)
            if let failure, !reportedWriteFailure {
                reportedWriteFailure = true
                onWriteFailure?(failure)
            }
        }
        // Depth may pair with an earlier stored RGB frame, but this callback's payload
        // must itself have entered the writer. Rejected depth cannot back a saved pose.
        if let written {
            coverage?.submit(frame, feedback: feedback?.state ?? HandheldFeedback.State(),
                             totalRGBDrops: droppedRGB + (writer?.stats.rgbWriterDropped ?? 0),
                             rgbStored: written.rgbStored)
        }
        var centre: (Double, Double)?
        if let depth = frame.depth, let size = frame.depthSize {
            centre = Self.centerStats(depth, width: size.0, height: size.1)
            if let c = centre, c.0 > 0 { centerHistory.append((now, c.0)) }
            centerHistory.removeAll { now - $0.t > 1 }
        }
        let throttle = profile == .handheld && inScan && thermal != .nominal
        guard now - lastPreview > (throttle ? 0.12 : previewInterval) else { return }
        lastPreview = now

        var live = LabLive()
        if let pb = frame.pixelBuffer {
            live.rgb = previewImage(pb)
            live.frameTime = frame.rgbTime
            if let written, written.rgbStored {
                live.frameID = written.id
                live.frameTime = frame.rgbTime
                if !seedSelected, let writer, let time = frame.rgbTime, let copy = Self.deepCopy(pb) {
                    live.seedFrame = LabSeedFrame(recordingID: writer.recordingID, id: written.id, time: time, pixelBuffer: copy,
                                                 depth: frame.depth, depthSize: frame.depthSize, info: frame.info)
                }
            } else if writer == nil, !seedSelected || previewCompanionsOpen, profile == .handheld,
                      let time = frame.rgbTime, let copy = Self.deepCopy(pb) {
                live.seedFrame = LabSeedFrame(recordingID: previewID, id: -1, time: time,
                    pixelBuffer: copy, depth: frame.depth, depthSize: frame.depthSize, info: frame.info)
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
        if inScan, written?.rgbStored == true {
            live.usableSample = frame.info["quality_window_usable"] as? Bool ?? false
            live.attitude = frame.info["attitude"] as? [Double]
        }
        live.nearFocusMetres = frame.info["near_focus_guidance_m"] as? Double
        live.exposureWarning = frame.info["exposure_warning"] as? String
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
    static func applyLocks(_ device: AVCaptureDevice, customExposure: (duration: CMTime, iso: Float)? = nil) -> [String: Any] {
        var locks: [String: Any] = ["focus": false, "exposure": false, "white_balance": false]
        do {
            try device.lockForConfiguration()
        } catch {
            locks["error"] = error.localizedDescription
            return locks
        }
        if device.isFocusModeSupported(.locked) { device.focusMode = .locked; locks["focus"] = true }
        if let customExposure {
            guard device.isExposureModeSupported(.custom) else {
                device.unlockForConfiguration()
                locks["error"] = "Custom exposure is unavailable on this camera."
                return locks
            }
            device.setExposureModeCustom(duration: customExposure.duration, iso: customExposure.iso, completionHandler: nil)
        } else if device.isExposureModeSupported(.locked) {
            device.exposureMode = .locked
        }
        if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked; locks["white_balance"] = true }
        device.unlockForConfiguration()
        locks["t_locked"] = HostClock.now()
        locks["lens_position"] = Double(device.lensPosition)
        if device.exposureDuration.seconds.isFinite { locks["exposure_s"] = device.exposureDuration.seconds }
        locks["iso"] = Double(device.iso)
        if device.exposureTargetOffset.isFinite { locks["exposure_target_offset"] = device.exposureTargetOffset }
        let gains = device.deviceWhiteBalanceGains
        locks["wb_gains"] = [gains.redGain, gains.greenGain, gains.blueGain]
        locks["focus"] = device.focusMode == .locked
        locks["exposure"] = device.exposureMode == (customExposure == nil ? .locked : .custom)
        locks["white_balance"] = device.whiteBalanceMode == .locked
        locks["readback_provenance"] = "device_observed_after_lock_request; not sample EXIF"
        return locks
    }
}

// MARK: - AVFoundation (rear LiDAR or front TrueDepth)

final class AVFLabSource: LabCaptureSource, AVCaptureDataOutputSynchronizerDelegate {
    var scanMode: CaptureScanMode = .normalObject
    var allowTorchAssist = false
    private var tap: CGPoint?
    private var torchEnabled = false
    private var attemptedTorch = false
    private var stability = LensStability()
    private var preparationLight = CaptureLight.Persistence()
    private var lowLight = CaptureLight.Persistence()
    private var latestLight: (delivered: Double, direction: Int, needsTorch: Bool)?
    private var gain: CaptureLight.Gain?
    private var lockedDuration: CMTime?
    private var motionShutter = MotionShutter()
    private var pendingShutter: (seconds: Double, iso: Double, time: Double)?
    private var shutterFrozen = false
    private var faintDetail = CaptureLight.Persistence()
    private var fineDetail = false
    private var meter = CaptureMeter()
    private var lastFlow: (value: Double, time: Double)?
    var allowRefocus = false
    var appleLog = false
    private var checkpoint = FocusCheckpoint()
    private var focusReference: Double?
    private var previewDepth: (time: Double, metres: Double)?
    private var focusTarget: (metres: Double, centre: Bool, lens: Float)?
    private var focusGroup = 0
    private var focusingSince: Double?
    private var focusStable = LensStability()
    private var warmSince: Double?
    private var depthReduced = false
    private var rateReduced = false
    private var lastPressureCheck = -Double.infinity

    private let session = AVCaptureSession()
    private let videoOut = AVCaptureVideoDataOutput()
    private let depthOut = AVCaptureDepthDataOutput()
    private var sync: AVCaptureDataOutputSynchronizer?
    private var device: AVCaptureDevice?
    private var observers: [NSObjectProtocol] = []
    private var fps = 30.0
    /// What the handheld profile changed on the device (manifest `camera_setup`).
    private var cameraSetup: [String: Any] = [:]
    private var callbackID = 0
    private var lastDelivery: Double?
    private var effectiveCeiling: Double?
    private var latestFocalLengthMM: Double?
    private var latestEXIFAperture: Double?
    private var latestFocalScale: (value: Double, time: Double)?
    private var settleGeneration = UUID()

    private struct RequestedLock {
        var duration: CMTime
        var iso: Float
        var metadata: [String: Any]
    }

    private struct LockedFocus {
        let range: CaptureWarnings.FocusRange?
        let metadata: [String: Any]
    }

    override func start() {
        queue.async { [self] in
            do {
                try configure()
                session.startRunning()
                if let device {
                    try device.lockForConfiguration()
                    defer { device.unlockForConfiguration() }
                    try applyExposurePolicy(device, stage: "after_startRunning")
                    if profile == .handheld { try applyHandheldColor(device) }
                }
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
            settleGeneration = UUID()
            releaseTorch()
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
        guard let duration = format.avFrameDuration, duration.seconds > 0 else {
            throw LabError.configuration("the selected format has no supported frame rate")
        }
        let requestedCeiling = exposurePolicy.ceiling(minimum: videoFormat.minExposureDuration.seconds,
                                                     maximum: videoFormat.maxExposureDuration.seconds)
        if exposurePolicy.requestedSeconds != nil && requestedCeiling == nil {
            throw LabError.configuration("The selected format has no usable exposure bounds for this policy")
        }
        self.device = device
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .inputPriority
        if profile == .handheld { session.automaticallyConfiguresCaptureDeviceForWideColor = false }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw LabError.configuration("camera input") }
        session.addInput(input)
        if !appleLog {
            videoOut.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        }
        videoOut.alwaysDiscardsLateVideoFrames = true
        // Buffers at the active format's full size, never resized by the system (2026-11-18: the 4032×3024 arm must
        // be what it says; Apple may otherwise configure smaller output buffers automatically).
        videoOut.automaticallyConfiguresOutputBufferDimensions = false
        videoOut.deliversPreviewSizedOutputBuffers = false
        guard session.canAddOutput(videoOut) else { throw LabError.configuration("video output") }
        session.addOutput(videoOut)
        depthOut.isFilteringEnabled = filtered
        depthOut.alwaysDiscardsLateDepthData = true
        guard session.canAddOutput(depthOut) else { throw LabError.configuration("depth output") }
        session.addOutput(depthOut)

        try device.lockForConfiguration()
        device.activeFormat = videoFormat
        device.activeDepthDataFormat = depthFormat
        if appleLog {
            let supported = videoOut.availableVideoPixelFormatTypes
            guard let pixel = [kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                               kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange].first(where: { supported.contains($0) }) else {
                device.unlockForConfiguration()
                throw LabError.configuration("10-bit camera buffers unavailable. Turn off Apple Log.")
            }
            videoOut.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: pixel]
        }
        self.fps = 1 / duration.seconds
        device.activeVideoMinFrameDuration = duration
        device.activeVideoMaxFrameDuration = duration
        if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
        if device.isAutoFocusRangeRestrictionSupported {
            // The near preference can pull a distant tap onto foreground clutter.
            if profile != .handheld || scanMode == .smallObject { device.autoFocusRangeRestriction = .near }
            else if scanMode == .scene { device.autoFocusRangeRestriction = .far }
            else { device.autoFocusRangeRestriction = .none }
        }
        if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
        if profile == .handheld { configureHandheld(device) }
        // activeFormat and sessionPreset reset this property; apply the policy afterwards.
        do {
            try applyExposurePolicy(device, stage: "after_format_preset")
            if profile == .handheld { try applyHandheldColor(device) }
        }
        catch { device.unlockForConfiguration(); throw error }
        cameraSetup["exposure_policy"] = exposurePolicy.rawValue
        if let requested = exposurePolicy.requestedSeconds {
            cameraSetup["requested_exposure_ceiling_s"] = requested
            cameraSetup["exposure_ceiling_clamped"] = abs(device.activeMaxExposureDuration.seconds - requested) > 0.000001
        }
        cameraSetup["selected_rgb_format"] = LabFormat.describe(device.activeFormat, index: format.id)
        cameraSetup["selected_depth_format"] = LabFormat.describe(depthFormat)
        cameraSetup["selected_paired_fps"] = fps
        cameraSetup["rate_selection_evidence"] = depthFormat.videoSupportedFrameRateRanges.isEmpty
            ? "compatible_format_RGB_supported_rate; depth_ranges_unreported; system_derives_depth_rate_may_be_lower"
            : "intersection_of_reported_RGB_and_depth_ranges; delivered_depth_cadence_measured_separately"
        let depthMinimum = device.activeDepthDataMinFrameDuration.seconds
        if depthMinimum.isFinite { cameraSetup["depth_min_duration_s_observed"] = depthMinimum }
        cameraSetup["format_selection"] = (handheldSettings["auto_setup"] as? [String: Any])?["resolution_reason"] as? String
            ?? (format.width == 1920 && format.height == 1440 && abs(fps - 30) < 0.001
            ? "target_1920x1440_30" : "fallback; target unavailable; compatible pair selected deterministically")
        cameraSetup["synchronizer_main"] = "video"
        cameraSetup["active_color_space"] = device.activeColorSpace.rawValue
        cameraSetup["minimum_focus_distance_mm"] = device.minimumFocusDistance
        writer?.setManifestValue("camera_setup", cameraSetup)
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

    /// The active format and session preset can reset tone mapping and color settings.
    private func applyHandheldColor(_ device: AVCaptureDevice) throws {
        if appleLog {
            guard device.activeFormat.supportedColorSpaces.contains(.appleLog) else {
                throw LabError.configuration("This format does not support Apple Log.")
            }
            device.activeColorSpace = .appleLog
            guard device.activeColorSpace == .appleLog else { throw LabError.configuration("Apple Log did not activate.") }
            let color = ["requested": "Apple Log", "actual": "Apple Log"]
            cameraSetup["color_space"] = color
            recordAutomaticSetup(["color_space": color, "global_tone_mapping": ["state": "log_transfer"]])
            return
        }
        let colorSupported = device.activeFormat.supportedColorSpaces.contains(.sRGB)
        if colorSupported { device.activeColorSpace = .sRGB }
        let toneSupported = device.activeFormat.isGlobalToneMappingSupported
        if toneSupported { device.isGlobalToneMappingEnabled = requestedGlobalToneMapping }
        let color: [String: Any] = ["requested": "sRGB", "supported": colorSupported,
            "actual": device.activeColorSpace == .sRGB ? "sRGB" : String(device.activeColorSpace.rawValue),
            "automatic_wide_color": session.automaticallyConfiguresCaptureDeviceForWideColor]
        let tone: [String: Any] = ["supported": toneSupported, "requested": requestedGlobalToneMapping,
            "actual": device.isGlobalToneMappingEnabled,
            "source": requestedGlobalToneMapping ? "default" : "manual_override", "scope": "global_curve_may_adjust_with_scene"]
        cameraSetup["active_color_space"] = device.activeColorSpace.rawValue
        cameraSetup["color_space"] = color
        cameraSetup["global_tone_mapping"] = tone
        writer?.setManifestValue("camera_setup", cameraSetup)
        recordAutomaticSetup(["color_space": color, "global_tone_mapping": tone])
        guard colorSupported, device.activeColorSpace == .sRGB else {
            throw LabError.configuration("The camera could not use sRGB with the selected format.")
        }
    }

    /// Called with the device configuration lock. Preserve exact framework CMTime bounds.
    private func applyExposurePolicy(_ device: AVCaptureDevice, stage: String) throws {
        let f = device.activeFormat
        if let requested = exposurePolicy.requestedSeconds {
            var duration = CMTime(seconds: requested, preferredTimescale: 1_000_000_000)
            if CMTimeCompare(duration, f.minExposureDuration) <= 0 { duration = f.minExposureDuration }
            if CMTimeCompare(duration, f.maxExposureDuration) >= 0 { duration = f.maxExposureDuration }
            device.activeMaxExposureDuration = duration
            effectiveCeiling = duration.seconds
        }
        let observed = device.activeMaxExposureDuration.seconds
        var readbacks = cameraSetup["ae_ceiling_readbacks"] as? [[String: Any]] ?? []
        var readback: [String: Any] = ["stage": stage, "host_time": HostClock.now()]
        if observed.isFinite { readback["actual_s"] = observed; cameraSetup["actual_ae_ceiling_s"] = observed }
        else { readback["state"] = "unavailable" }
        readbacks.append(readback)
        cameraSetup["ae_ceiling_readbacks"] = readbacks
        writer?.setManifestValue("camera_setup", cameraSetup)
        if let effectiveCeiling, (!observed.isFinite || observed > effectiveCeiling + 0.00001) {
            throw LabError.configuration("The requested exposure ceiling did not survive device readback")
        }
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
        if !appleLog && device.activeFormat.isVideoHDRSupported {
            device.automaticallyAdjustsVideoHDREnabled = false
            device.isVideoHDREnabled = false
            setup["video_hdr"] = false
        } else {
            setup["video_hdr"] = "unsupported"
        }
        if device.isAutoFocusRangeRestrictionSupported {
            switch device.autoFocusRangeRestriction {
            case .near: setup["auto_focus_range"] = "near"
            case .far: setup["auto_focus_range"] = "far"
            default: setup["auto_focus_range"] = "none"
            }
        } else { setup["auto_focus_range"] = "unsupported" }
        if device.isFocusModeSupported(.continuousAutoFocus) {
            device.automaticallyAdjustsFaceDrivenAutoFocusEnabled = false
            device.isFaceDrivenAutoFocusEnabled = false
            device.focusMode = .continuousAutoFocus
        }
        if device.isExposureModeSupported(.continuousAutoExposure) {
            device.automaticallyAdjustsFaceDrivenAutoExposureEnabled = false
            device.isFaceDrivenAutoExposureEnabled = false
            device.exposureMode = .continuousAutoExposure
        }
        setup["face_driven_af_enabled"] = device.isFaceDrivenAutoFocusEnabled
        setup["face_driven_ae_enabled"] = device.isFaceDrivenAutoExposureEnabled
        if device.hasTorch, device.isTorchModeSupported(.off) { device.torchMode = .off }
        setup["torch_on"] = device.isTorchActive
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
            settleGeneration = UUID()
            tap = point
            previewDepth = nil
            focusReference = nil
            checkpoint = FocusCheckpoint()
            attemptedTorch = torchEnabled
            gain = nil
            lockedDuration = nil
            resetMeter()
            feedback?.setLockedFocusRange(nil)
            if let device { LabCaptureSource.applyFocus(device, at: point) }
        }
    }

    private func resetMeter() {
        stability = LensStability()
        meter = CaptureMeter()
        faintDetail = CaptureLight.Persistence()
        fineDetail = false
        lastFlow = nil
        lowLight = CaptureLight.Persistence()
        preparationLight = CaptureLight.Persistence()
        latestLight = nil
    }

    /// During preparation, use the actual tap. During capture, require a fresh,
    /// interior, depth-consistent box AND independent centre evidence. Losing
    /// Vision never moves the meter to an arbitrary last-known box.
    override func observeQuality(_ frame: inout RGBDRecordingWriter.Frame) {
        guard profile == .handheld, let device, let pb = frame.pixelBuffer,
              let t = frame.rgbTime, t.isFinite else { return }
        if appleLog && (!FramePhotometry.tenBit(pb) || device.activeColorSpace != .appleLog) {
            onError?("10-bit Apple Log delivery changed. Turn off Apple Log and retry.")
            frame.pixelBuffer = nil
            return
        }
        let full = CGRect(x: 0, y: 0, width: 1, height: 1)
        let state = feedback?.state
        var region = full
        var scope = scanMode == .scene ? "scene" : "whole"
        var trusted = scanMode == .scene
        if writer == nil, let tap, scanMode != .scene {
            let patch = CGRect(x: tap.x - 0.06, y: tap.y - 0.06, width: 0.12, height: 0.12).intersection(full)
            if !patch.isNull, !patch.isEmpty { region = patch; scope = "tap" }
        } else if scanMode != .scene, let state, state.tracking, state.inFrame,
                  let roi = state.roi, let measured = frame.info["roi_measured_rgb_pts"] as? Double,
                  t >= measured, t - measured < 0.12,
                  let z = state.freshDistance(at: HostClock.now()),
                  let anchor = frame.info["focus_distance_m"] as? Double,
                  abs(z - anchor) < max(0.05, anchor * 0.25) {
            region = roi.insetBy(dx: roi.width * 0.25, dy: roi.height * 0.25)
            scope = "tracked_core"
            trusted = true
        }
        guard !region.isNull, !region.isEmpty, let sample = FramePhotometry.sample(pb, subject: region) else { return }
        var quality = sample.metadata
        quality["scope"] = scope
        frame.info["frame_quality"] = quality
        frame.info["torch_level"] = device.torchLevel
        let speed = (frame.info["roi_flow_px_per_s"] as? Double).map { $0 / Double(CVPixelBufferGetWidth(pb)) }
        if writer == nil, tap != nil, gain == nil {
            if allowRefocus, let z = focusDepth(frame, time: t) { previewDepth = (t, z) }
            let target = sample.reading.subject
            let lowContrast = Double(target.p95) - target.mean < 30 && target.bright < 0.01
            fineDetail = faintDetail.observe(lowContrast ? 1 : 0, at: t) == 1
            if let speed { lastFlow = (speed, t) }
            let fresh = lastFlow.flatMap { t >= $0.time && t - $0.time < 0.1 ? $0.value : nil }
            meter.add(rows: sample.rows, speed: state?.inFrame == true && state?.tracking == true ? fresh : nil, time: t)
        }
        if inScan {
            managePressure(device, time: t)
            frame.info["expected_depth_share"] = depthReduced && !rateReduced ? 0.5 : 1.0
            frame.info["target_rgb_fps"] = rateReduced ? 15.0 : fps
            frame.info["target_depth_fps"] = depthReduced ? 15.0 : fps
            if allowRefocus, scanMode.isObject, exposurePolicy == .automatic {
                updateFocus(device, frame: &frame, time: t)
            }
            let shaking = state?.tooFast == true || frame.info["focus_transition"] as? Bool == true
            let clipped = trusted && sample.reading.direction != 0
            // Missing measurements are unknown, never credit background as detail.
            frame.info["quality_window_usable"] = ScanProgress.usable(trusted: trusted, moving: shaking,
                clipped: clipped, blurry: state?.blurry == true)
        }
        guard exposurePolicy == .automatic, tap != nil else { return }
        if writer == nil {
            guard gain == nil else { return }
            let needsLight = sample.reading.needsTorch(
                meterISOSeconds: device.exposureDuration.seconds * Double(device.iso), workflow: handheldWorkflow)
            // Evaluate freshness at callback arrival. Persistence still uses image
            // timestamps so processing delays cannot manufacture a sustained signal.
            let delivered = frame.info["host_delivery_time"] as? Double ?? t
            latestLight = (delivered, preparationLight.observe(sample.reading.direction, at: t),
                           lowLight.observe(needsLight ? 1 : 0, at: t) == 1)
            return
        }
        guard let duration = lockedDuration, let initial = gain?.initialISO,
              device.exposureMode == .custom, device.focusMode == .locked, device.whiteBalanceMode == .locked else { return }
        let actual = device.exposureDuration.seconds
        let current = Double(device.iso)
        guard actual.isFinite, actual > 0, duration.seconds > 0, initial > 0 else { return }
        if let iso = frame.info["iso"] as? Double, iso.isFinite {
            frame.info["iso_relative_to_lock"] = iso / initial
            let observed = frame.info["exposure_s"] as? Double ?? actual
            frame.info["exposure_relative_to_lock"] = iso * observed / (initial * duration.seconds)
        }
        if let pending = pendingShutter {
            if AutomaticCameraSetup.shutterMatches(actual, requested: pending.seconds)
                && abs(current - pending.iso) <= max(1, pending.iso * 0.05) {
                pendingShutter = nil
            } else if t - pending.time > 1 {
                shutterFrozen = true
                pendingShutter = nil
                frame.info["shutter_hold"] = "readback_timeout"
            }
            return
        }
        let direction = trusted ? sample.reading.direction : 0
        let format = device.activeFormat
        // Bound the gain controller in exposure units relative to the first lock.
        let relative = actual / duration.seconds
        let next = gain?.request(direction: direction, at: t, iso: current * relative,
            minimum: Double(format.minISO) * relative, maximum: Double(format.maxISO) * relative).map { $0 / relative }
        if inScan, !shutterFrozen, !meter.banding, gain?.awaitingReadback == false, gain?.disabled == false,
           frame.info["focus_transition"] == nil {
            if let speed { lastFlow = (speed, t) }
            let flow = lastFlow.flatMap { t >= $0.time && t - $0.time <= 0.15 ? $0.value : nil }
            let gyro = (frame.info["gyro_rad_s"] as? Double).map { $0 * (latestFocalScale?.value ?? 0.75) }
            let motion = scanMode == .scene ? gyro : flow.map { max($0, gyro ?? 0) }
            let maximum = min(AutomaticCameraSetup.motionBound(for: handheldWorkflow),
                              format.maxExposureDuration.seconds, device.activeVideoMinFrameDuration.seconds)
            if let seconds = motionShutter.step(at: t, motion: trusted && direction == 0 ? motion : nil,
                seconds: actual, initial: duration.seconds, bound: maximum, iso: current,
                minISO: Double(format.minISO), maxISO: Double(format.maxISO)) {
                let time = CMTime(seconds: seconds, preferredTimescale: 1_000_000_000)
                guard CMTimeCompare(time, format.minExposureDuration) >= 0,
                      CMTimeCompare(time, format.maxExposureDuration) <= 0 else { return }
                let target = min(format.maxISO, max(format.minISO, Float(current * actual / seconds)))
                do {
                    try device.lockForConfiguration()
                    defer { device.unlockForConfiguration() }
                    device.setExposureModeCustom(duration: time, iso: target, completionHandler: nil)
                    pendingShutter = (seconds, Double(target), t)
                    frame.info["next_shutter_request_s"] = seconds
                    frame.info["next_iso_request"] = target
                } catch { frame.info["shutter_hold"] = "configuration_unavailable" }
                return
            }
        }
        if gain?.disabled == true { frame.info["gain_hold"] = "readback_timeout" }
        guard let next else { return }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            let active = device.activeFormat
            let iso = min(active.maxISO, max(active.minISO, Float(next)))
            device.setExposureModeCustom(duration: AVCaptureDevice.currentExposureDuration, iso: iso, completionHandler: nil)
            frame.info["next_iso_request"] = iso
        } catch {
            gain?.configurationFailed()
            frame.info["gain_hold"] = "configuration_unavailable"
        }
    }

    /// Reduce load only after sustained pressure. Keep video as the sync master,
    /// never invent a missing depth sample, and preserve the exposure duration.
    private func managePressure(_ device: AVCaptureDevice, time: Double) {
        guard !rateReduced, abs(fps - 30) < 0.01, time - lastPressureCheck >= 1 else { return }
        lastPressureCheck = time
        let pressure = device.systemPressureState.level
        guard ProcessInfo.processInfo.thermalState == .fair || pressure == .fair || pressure == .serious else {
            warmSince = nil
            return
        }
        if warmSince == nil { warmSince = time }
        guard let warmSince, time - warmSince >= (depthReduced ? 12 : 3),
              let depth = device.activeDepthDataFormat else { return }
        let half = CMTime(value: 1, timescale: 15)
        func supports(_ format: AVCaptureDevice.Format) -> Bool {
            format.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= 15 && $0.maxFrameRate >= 15 }
        }
        guard supports(depth) else { return }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            if depthReduced && supports(device.activeFormat) {
                device.activeVideoMaxFrameDuration = half
                device.activeVideoMinFrameDuration = half
                rateReduced = CMTimeCompare(device.activeVideoMinFrameDuration, half) == 0
            }
            // Leaving the independent divisor active after halving RGB gave
            // 7.5 Hz depth on the 16 Pro Max. Let depth follow video again.
            device.activeDepthDataMinFrameDuration = rateReduced ? .invalid : half
            depthReduced = rateReduced || CMTimeCompare(device.activeDepthDataMinFrameDuration, half) == 0
        } catch { return }
    }

    private func focusDepth(_ frame: RGBDRecordingWriter.Frame, time: Double) -> Double? {
        guard let depth = frame.depth, let size = frame.depthSize, let pts = frame.depthTime,
              abs(time - pts) <= 0.10, let delivered = frame.info["host_delivery_time"] as? Double,
              (0...0.18).contains(delivered - pts),
              let cal = frame.info["depth_cal"] as? [String: Any], cal["registered_to_rgb"] as? Bool == true,
              let observation = frame.info["depth_observation"] as? [String: Any],
              observation["accuracy"] as? String == "absolute" else { return nil }
        return FocusDepth.foreground(depth, width: size.0, height: size.1)
    }

    /// Keep optical focus independent of long gaps in the advisory Vision box.
    private func updateFocus(_ device: AVCaptureDevice, frame: inout RGBDRecordingWriter.Frame, time: Double) {
        frame.info["focus_group"] = focusGroup
        if let start = focusingSince {
            frame.info["focus_transition"] = true
            let stable = focusStable.observe(Double(device.lensPosition), at: time)
            if time - start > 3 {
                // A failed experiment must never exclude all subsequent frames.
                focusingSince = nil
                allowRefocus = false
                focusTarget = nil
                feedback?.setLockedFocusRange(nil)
                frame.info["refocus_hold"] = "timeout"
                return
            }
            guard time - start > 2 || (stable && !device.isAdjustingFocus && time - start > 0.6) else { return }
            if device.focusMode != .locked {
                do {
                    try device.lockForConfiguration()
                    defer { device.unlockForConfiguration() }
                    device.focusMode = .locked
                } catch { return }
                return
            }
            guard stable, frame.info["K"] != nil else { return }
            focusingSince = nil
            focusGroup += 1
            guard let target = focusTarget else { return }
            focusTarget = nil
            guard abs(device.lensPosition - target.lens) >= 0.003 else {
                frame.info["refocus_hold"] = "lens_unchanged"
                return
            }
            let focus = focusNearLock(device, target: target.metres, centre: target.centre)
            focusReference = focus.range?.focusMetres ?? target.metres
            feedback?.setLockedFocusRange(focus.range)
            frame.info["refocus_result"] = focus.metadata
            return
        }
        guard let state = feedback?.state, (recordingDeadline ?? .infinity) - time > 1.5 else { return }
        let centre = !state.tracking
        let distance: Double?
        let point: CGPoint
        if centre {
            // Missing depth callbacks are normal when RGB is faster than LiDAR.
            // Only an actual depth sample can advance the hold.
            guard frame.depthTime != nil else { return }
            distance = focusDepth(frame, time: time)
            point = CGPoint(x: 0.5, y: 0.5)
            frame.info["focus_centre_depth_m"] = distance
        } else {
            guard FocusCheckpoint.measured(frame.info), let roi = state.roi else { return }
            distance = state.freshDistance(at: HostClock.now())
            point = CGPoint(x: roi.midX, y: roi.midY)
        }
        let minimum = Double(max(0, device.minimumFocusDistance)) / 1000
        let changed = FocusDepth.changed(from: focusReference, to: distance ?? 0, minimum: minimum,
                                         blurry: !centre && state.blurry)
        let slow = centre || (state.inFrame && (frame.info["roi_predicted_blur_px"] as? Double ?? .infinity)
            <= 0.0015 * Double(format.width))
        let valid = changed && slow && !state.tooFast
            && (frame.info["gyro_rad_s"] as? Double ?? 1) < 0.18
            && frame.info["K"] != nil
        guard device.isFocusPointOfInterestSupported,
              device.isFocusModeSupported(.autoFocus), device.isFocusModeSupported(.locked),
              device.focusMode == .locked,
              checkpoint.ready(time: time, distance: distance.map { max(minimum, $0) }, eligible: valid, usingCentre: centre),
              let distance else { return }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            focusTarget = (distance, centre, device.lensPosition)
            device.focusPointOfInterest = point
            device.focusMode = .autoFocus
            focusingSince = time
            focusStable = LensStability()
            frame.info["refocus_source"] = centre ? "centre_foreground" : "tracked"
            frame.info["refocus_target_m"] = distance
            frame.info["focus_transition"] = true
        } catch { frame.info["refocus_hold"] = "configuration_unavailable" }
    }

    private func releaseTorch() {
        guard torchEnabled, let device, device.isTorchModeSupported(.off) else { return }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            device.torchMode = .off
            torchEnabled = false
        } catch {
            // A transient configuration lock must not leave the light on at the
            // retry prompt. Never turn it off underneath a new preparation.
            let generation = settleGeneration
            queue.asyncAfter(deadline: .now() + 0.25) { [weak self] in
                guard let self, self.settleGeneration == generation, self.session.isRunning,
                      self.writer == nil else { return }
                self.releaseTorch()
            }
        }
    }

    /// One low, constant light before lock. Never toggle it during a take. Re-meter
    /// and refocus after switching it on, or continue unaided if hardware declines.
    private func tryTorch(_ device: AVCaptureDevice) -> Bool {
        guard !attemptedTorch, allowTorchAssist, scanMode != .scene, exposurePolicy == .automatic,
              let tap, let light = latestLight, abs(HostClock.now() - light.delivered) < 0.15, light.needsTorch else { return false }
        attemptedTorch = true
        guard device.hasTorch, device.isTorchAvailable, device.isTorchModeSupported(.on),
              ProcessInfo.processInfo.thermalState.rawValue < ProcessInfo.ThermalState.serious.rawValue else {
            recordAutomaticSetup(["torch_assist": "unavailable"])
            return false
        }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            try device.setTorchModeOn(level: 0.08)
        } catch {
            recordAutomaticSetup(["torch_assist": "request_failed"])
            return false
        }
        torchEnabled = true
        recordAutomaticSetup(["torch_assist": "requested_before_lock", "torch_requested_level": 0.08])
        resetMeter()
        LabCaptureSource.applyFocus(device, at: tap)
        return true
    }

    override func lockForCapture(completion: @escaping ([String: Any]) -> Void) {
        queue.async { [self] in
            guard let device else {
                return completion(["focus": false, "exposure": false, "white_balance": false,
                                   "error": "no camera"])
            }
            let generation = settleGeneration
            // Segmentation can take time; the bounded observation window starts when
            // preparation can actually observe AF/AE/WB, after seed selection completes.
            let started = HostClock.now()
            self.pollSettle(device, state: CapturePolicy.Settle(started: started), generation: generation) { [self] locks in
                if generation == settleGeneration, locks["verified"] as? Bool != true {
                    releaseTorch()
                }
                completion(locks)
            }
        }
    }

    private func pollSettle(_ device: AVCaptureDevice, state: CapturePolicy.Settle, generation: UUID,
                            completion: @escaping ([String: Any]) -> Void) {
        guard generation == settleGeneration else { return completion(["error": "settle cancelled"]) }
        var state = state
        if HostClock.now() - state.started >= 0.75, tryTorch(device) {
            let fresh = CapturePolicy.Settle(started: HostClock.now())
            queue.asyncAfter(deadline: .now() + 0.05) { [self] in
                pollSettle(device, state: fresh, generation: generation, completion: completion)
            }
            return
        }
        let now = HostClock.now()
        let steady = stability.observe(Double(device.lensPosition), at: now)
        let adjusting = device.isAdjustingFocus || device.isAdjustingExposure || device.isAdjustingWhiteBalance
        var outcome = state.observe(at: now, adjusting: adjusting)
        if outcome == .timedOut, steady, exposurePolicy == .automatic,
           let light = latestLight, abs(now - light.delivered) < 0.15 {
            // Try a lock on a stationary lens even if the auto flags never went quiet.
            // verifyLocks must still see all three clean readbacks.
            recordAutomaticSetup(["settle_fallback": "stationary_lens_after_timeout"])
            outcome = .ready
        }
        switch outcome {
        case .waiting:
            queue.asyncAfter(deadline: .now() + 0.05) { [self] in
                pollSettle(device, state: state, generation: generation, completion: completion)
            }
        case .timedOut:
            recordAutomaticSetup(["exposure": ["state": "meter_settle_timed_out"]])
            completion(["focus": false, "exposure": false, "white_balance": false,
                        "settle_timeout": true, "error": "AF/AE/WB did not settle within 5 seconds"])
        case .ready:
            let requested = exposurePolicy == .automatic ? meteredLock(device) : nil
            if let automatic = requested {
                recordAutomaticSetup(["exposure": automatic.metadata])
            } else if exposurePolicy == .automatic {
                // A missing custom plan needn't discard a usable camera exposure.
                recordAutomaticSetup(["exposure_fallback": "metered_plan_unavailable"])
            }
            let focus = focusNearLock(device)
            let custom = requested.map { ($0.duration, $0.iso) }
            let locks = LabCaptureSource.applyLocks(device, customExposure: custom)
            // Allow the mode request to reach the device, then poll the observed readback.
            verifyLocks(device, locks: locks, check: CapturePolicy.LockReadback(started: HostClock.now()),
                        requested: requested, focus: focus, generation: generation, completion: completion)
        }
    }

    private func meteredLock(_ device: AVCaptureDevice) -> RequestedLock? {
        let format = device.activeFormat
        let meteredSeconds = device.exposureDuration.seconds
        let meteredISO = Double(device.iso), meterOffset = Double(device.exposureTargetOffset)
        let frameLimit = device.activeVideoMinFrameDuration
        guard device.exposureMode == .continuousAutoExposure, device.isExposureModeSupported(.custom),
              frameLimit.seconds.isFinite, frameLimit.seconds > 0 else { return nil }
        let maximum = CMTimeMinimum(format.maxExposureDuration, frameLimit)
        let correction = latestLight.flatMap { abs(HostClock.now() - $0.delivered) < 0.15 ? $0.direction : nil } ?? 0
        let ev = Double(correction) * 0.5
        let mains = meter.banding ? CaptureMeter.mains(Locale.current.region?.identifier) : nil
        guard let plan = AutomaticCameraSetup.exposure(meterSeconds: meteredSeconds, meterISO: meteredISO * exp2(ev),
            meterOffset: meterOffset, workflow: handheldWorkflow, minSeconds: format.minExposureDuration.seconds,
            maxSeconds: maximum.seconds, minISO: Double(format.minISO), maxISO: Double(format.maxISO),
            motionPerWidth: meter.speed, mainsHz: mains) else { return nil }
        let duration = CMTimeMinimum(maximum, CMTimeMaximum(format.minExposureDuration,
            CMTime(seconds: plan.shutter, preferredTimescale: 1_000_000_000)))
        let iso = Float(plan.iso)
        var metadata: [String: Any] = ["state": "requested", "brightness_iso_s": plan.brightness,
            "meter_provenance": "device_ae_at_tapped_point_after_settle", "meter_iso": meteredISO,
            "initial_correction_ev": ev, "strategy": "motion_shutter_with_bounded_gain_v2",
            "torch_level_at_lock": device.torchLevel,
            "meter_exposure_s": meteredSeconds, "motion_bound_s": plan.motionBound, "light_shutter_s": plan.lightShutter,
            "requested_exposure_s": duration.seconds, "requested_iso": iso, "unclamped_iso": plan.isoUnclamped,
            "shutter_min_s": format.minExposureDuration.seconds, "shutter_max_s": maximum.seconds,
            "iso_min": format.minISO, "iso_max": format.maxISO, "reason": plan.reason,
            "light_advice": plan.lightAdvice.rawValue, "light_advice_text": plan.lightAdvice.text]
        metadata["preview_motion_widths_s"] = meter.speed
        let snapped = mains.map { abs(duration.seconds - 0.5 / Double($0)) < 0.00001 } ?? false
        recordAutomaticSetup(["flicker": ["bands_observed": meter.banding, "local_mains_hint_hz": mains ?? 0,
            "decision": snapped ? "half_cycle" : "motion_bound"] as [String: Any]])
        if meterOffset.isFinite { metadata["meter_exposure_target_offset_ev"] = meterOffset }
        return RequestedLock(duration: duration, iso: iso, metadata: metadata)
    }

    private func focusNearLock(_ device: AVCaptureDevice, target: Double? = nil, centre: Bool = false) -> LockedFocus {
        let now = HostClock.now()
        let minimum = device.minimumFocusDistance > 0 ? Double(device.minimumFocusDistance) / 1000 : nil
        var info: [String: Any] = ["model": "thin_lens_defocus", "validation": "provisional_device_validation_pending",
                                   "minimum_distance_guidance_m": CaptureWarnings.nearLimit(minimumFocusMetres: minimum)]
        let tracked = feedback?.state.tracking == true ? feedback?.state.freshDistance(at: now) : nil
        let centralTap = tap.map { abs($0.x - 0.5) < 0.1 && abs($0.y - 0.5) < 0.1 } ?? false
        let fallback = previewDepth.flatMap { centralTap && abs(now - $0.time) < 0.2 ? $0.metres : nil }
        guard let distance = target ?? tracked ?? fallback else {
            info["state"] = "fresh_roi_distance_unavailable"
            return LockedFocus(range: nil, metadata: info)
        }
        info["measured_distance_m"] = distance
        info["focus_distance_m"] = distance
        info["distance_source"] = (centre || (target == nil && tracked == nil))
            ? "registered_centre_foreground_at_lock_request" : "fresh_timestamp_associated_lidar_roi_median_at_lock_request"
        let aperture = latestEXIFAperture ?? Double(device.lensAperture)
        guard let focalLength = latestFocalLengthMM, let scale = latestFocalScale, abs(now - scale.time) <= 0.15,
              let range = CaptureWarnings.FocusRange(focusMetres: distance, focalLengthMM: focalLength,
                  fNumber: aperture, focalPixelsPerWidth: scale.value, minimumFocusMetres: minimum) else {
            info["state"] = "optical_parameters_unavailable"
            return LockedFocus(range: nil, metadata: info)
        }
        info["focus_distance_m"] = range.focusMetres
        info["state"] = "estimated"
        info["focal_length_mm"] = focalLength
        info["focal_length_source"] = "sample_EXIF.FocalLength"
        info["f_number"] = aperture
        info["f_number_source"] = latestEXIFAperture == nil ? "device.lensAperture" : "sample_EXIF.FNumber"
        info["focal_pixels_per_rgb_width"] = scale.value
        info["sharp_range_m"] = [range.near as Any, range.far.map { $0 as Any } ?? NSNull()]
        return LockedFocus(range: range, metadata: info)
    }

    private func verifyLocks(_ device: AVCaptureDevice, locks: [String: Any], check: CapturePolicy.LockReadback,
                             requested: RequestedLock?, focus: LockedFocus, generation: UUID,
                             completion: @escaping ([String: Any]) -> Void) {
        queue.asyncAfter(deadline: .now() + CapturePolicy.LockReadback.interval) { [self] in
            guard generation == settleGeneration else { return completion(["error": "settle cancelled"]) }
            var locks = locks
            var check = check
            let actualCeiling = device.activeMaxExposureDuration.seconds
            let sample = CapturePolicy.LockSample(focus: device.focusMode == .locked,
                exposure: device.exposureMode == (requested == nil ? .locked : .custom),
                whiteBalance: device.whiteBalanceMode == .locked,
                adjustingFocus: device.isAdjustingFocus, adjustingExposure: device.isAdjustingExposure,
                adjustingWhiteBalance: device.isAdjustingWhiteBalance, duration: device.exposureDuration.seconds,
                ceiling: effectiveCeiling, observedCeiling: actualCeiling)
            var problems = CapturePolicy.lockProblems(sample)
            if let requested {
                if let problem = AutomaticCameraSetup.shutterProblem(actual: sample.duration,
                    requested: requested.duration.seconds, workflow: handheldWorkflow) {
                    problems.append(problem)
                }
                if !device.iso.isFinite || abs(device.iso - requested.iso) > max(1, requested.iso * 0.05) {
                    problems.append("custom ISO did not match the request")
                }
            }
            if exposurePolicy == .automatic {
                if !device.iso.isFinite || device.iso <= 0 { problems.append("ISO unavailable") }
                if let frame = format.avFrameDuration,
                   CMTimeCompare(device.activeVideoMinFrameDuration, frame) != 0
                    || CMTimeCompare(device.activeVideoMaxFrameDuration, frame) != 0
                    || sample.duration > frame.seconds + 0.00002 {
                    problems.append("frame cadence changed")
                }
            }
            let outcome = check.observe(at: HostClock.now(), problems: problems)
            switch outcome {
            case .waiting:
                verifyLocks(device, locks: locks, check: check, requested: requested, focus: focus,
                            generation: generation, completion: completion)
            case .relock:
                let newFocus = focusNearLock(device)
                var retry = requested
                if var plan = requested, sample.exposure, !sample.adjustingExposure,
                   let correction = AutomaticCameraSetup.shorterLock(requested: plan.duration.seconds,
                    actual: sample.duration, iso: Double(plan.iso), minimum: device.activeFormat.minExposureDuration.seconds,
                    maxISO: Double(device.activeFormat.maxISO)) {
                    plan.metadata["first_requested_exposure_s"] = plan.duration.seconds
                    plan.metadata["first_requested_iso"] = plan.iso
                    plan.metadata["first_actual_exposure_s"] = sample.duration
                    plan.duration = CMTimeMaximum(device.activeFormat.minExposureDuration,
                        CMTime(seconds: correction.seconds, preferredTimescale: 1_000_000_000))
                    plan.iso = min(device.activeFormat.maxISO, max(device.activeFormat.minISO, Float(correction.iso)))
                    plan.metadata["requested_exposure_s"] = plan.duration.seconds
                    plan.metadata["requested_iso"] = plan.iso
                    retry = plan
                }
                let again = LabCaptureSource.applyLocks(device, customExposure: retry.map { ($0.duration, $0.iso) })
                let relock: [String: Any] = ["t_locked": again["t_locked"] ?? NSNull(), "problems_before": problems,
                                             "error": again["error"] ?? NSNull()]
                locks["relock"] = relock
                verifyLocks(device, locks: locks, check: check, requested: retry, focus: newFocus,
                            generation: generation, completion: completion)
            case .verified, .failed:
                let verified = outcome == .verified
                if !verified, let requested, exposurePolicy == .automatic {
                    // One bounded fallback. Re-read the actual fixed lock with all
                    // mode and cadence checks intact. No adaptive gain in this mode.
                    var failure = requested.metadata
                    failure["problems"] = problems
                    if sample.duration.isFinite { failure["actual_exposure_s"] = sample.duration }
                    if device.iso.isFinite { failure["actual_iso"] = device.iso }
                    failure["relock"] = locks["relock"]
                    recordAutomaticSetup(["exposure_fallback": "custom_readback_failed"])
                    var fixed = LabCaptureSource.applyLocks(device)
                    fixed["custom_attempt"] = failure
                    verifyLocks(device, locks: fixed, check: CapturePolicy.LockReadback(started: HostClock.now()),
                                requested: nil, focus: focus, generation: generation, completion: completion)
                    return
                }
                locks["verified"] = verified
                locks["t_verified"] = HostClock.now()
                locks["readback_samples"] = check.samples
                locks["readback_s"] = HostClock.now() - check.started
                locks["focus"] = sample.focus
                locks["exposure"] = sample.exposure
                locks["white_balance"] = sample.whiteBalance
                if actualCeiling.isFinite { locks["ae_ceiling_s_observed"] = actualCeiling }
                if sample.duration.isFinite { locks["exposure_s"] = sample.duration }
                if device.iso.isFinite { locks["iso"] = device.iso }
                locks["lens_position"] = device.lensPosition
                let gains = device.deviceWhiteBalanceGains
                locks["wb_gains"] = [gains.redGain, gains.greenGain, gains.blueGain]
                if !verified {
                    locks["lock_problems"] = problems
                    locks["error"] = "The camera couldn’t hold its settings. Tap Retry to try again."
                }
                var setup: [String: Any] = [:]
                if let requested {
                    var exposure = requested.metadata
                    exposure["state"] = verified ? "verified" : "verification_failed"
                    exposure["actual_exposure_s"] = locks["exposure_s"]
                    exposure["actual_iso"] = locks["iso"]
                    exposure["actual_mode"] = device.exposureMode.rawValue
                    exposure["shutter_error_s"] = sample.duration - requested.duration.seconds
                    setup["exposure"] = exposure
                    locks["automatic_exposure"] = exposure
                } else {
                    let fallback = exposurePolicy == .automatic
                    var manual: [String: Any] = ["state": verified ? "verified" : "verification_failed",
                        "actual_mode": device.exposureMode.rawValue,
                        "meter_provenance": fallback ? "device_current_exposure_then_lock" : "device_auto_exposure_then_lock"]
                    if fallback && verified { locks["exposure_scope"] = "verified_fixed_fallback" }
                    manual["requested_ceiling_s"] = exposurePolicy.requestedSeconds
                    manual["applied_ceiling_s"] = effectiveCeiling
                    manual["actual_exposure_s"] = locks["exposure_s"]
                    manual["actual_iso"] = locks["iso"]
                    setup["exposure"] = manual
                }
                if verified {
                    if exposurePolicy == .automatic {
                        let highRate = fineDetail || appleLog
                        handheldSettings["fine_detail_encoding"] = highRate
                        handheldSettings["video_bits_per_pixel_frame"] = highRate ? 0.32 : 0.25
                        handheldSettings["video_bitrate_bps"] = RGBDRecordingWriter.videoBitrate(
                            width: format.width, height: format.height, fps: fps, fineDetail: highRate)
                    }
                    if requested != nil {
                        gain = CaptureLight.Gain(initialISO: Double(device.iso))
                        lockedDuration = device.exposureDuration
                        locks["exposure_scope"] = "verified_initial_exposure_motion_shutter_bounded_gain"
                    }
                    cameraSetup["torch_on"] = device.isTorchActive
                    focusReference = focus.range?.focusMetres ?? (focus.metadata["measured_distance_m"] as? Double)
                    feedback?.setLockedFocusRange(focus.range)
                    setup["focus"] = focus.metadata
                } else {
                    setup["focus"] = ["state": "camera_lock_unverified"]
                }
                recordAutomaticSetup(setup)
                completion(locks)
            }
        }
    }

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer,
                                didOutput collection: AVCaptureSynchronizedDataCollection) {
        let delivered = HostClock.now()
        callbackID += 1
        var frame = RGBDRecordingWriter.Frame(info: ["callback_id": callbackID, "host_delivery_time": delivered,
            "rgb_sync_state": "nil_synchronized_data", "depth_sync_state": "nil_synchronized_data"])
        if let lastDelivery { frame.info["delivery_gap_s"] = delivered - lastDelivery }
        lastDelivery = delivered
        if let v = collection.synchronizedData(for: videoOut) as? AVCaptureSynchronizedSampleBufferData {
            if v.timestamp.seconds.isFinite { frame.info["synchronized_rgb_timestamp"] = v.timestamp.seconds }
            else { frame.info["synchronized_rgb_timestamp_state"] = "invalid_CMTime" }
            frame.info["rgb_sync_state"] = "unavailable_image_buffer"
            if v.sampleBufferWasDropped {
                droppedRGB += 1
                frame.info["rgb_sync_state"] = "flagged_drop"
                frame.info["rgb_drop_reason"] = v.droppedReason.rawValue
            } else if let pb = CMSampleBufferGetImageBuffer(v.sampleBuffer) {
                frame.info["rgb_sync_state"] = "delivered"
                frame.pixelBuffer = pb
                let pts = CMSampleBufferGetPresentationTimeStamp(v.sampleBuffer).seconds
                frame.rgbTime = pts.isFinite ? pts : nil
                if !pts.isFinite {
                    frame.info["rgb_sample_pts_state"] = "invalid_CMTime"
                    frame.info["rgb_sync_state"] = "unusable_invalid_timestamp"
                    frame.pixelBuffer = nil
                }
                frame.info["rgb_sample_pts"] = frame.rgbTime
                let duration = CMSampleBufferGetDuration(v.sampleBuffer).seconds
                if duration.isFinite { frame.info["rgb_sample_duration_s"] = duration }
                var color: [String: Any] = ["pixel_format": LabFormat.fourCC(CVPixelBufferGetPixelFormatType(pb)),
                    "range": CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ? "full" : "video_or_unknown"]
                for (name, key) in [("primaries", kCVImageBufferColorPrimariesKey),
                                    ("transfer", kCVImageBufferTransferFunctionKey), ("ycbcr_matrix", kCVImageBufferYCbCrMatrixKey)] {
                    if let value = CVBufferCopyAttachment(pb, key, nil) as? String { color[name] = value }
                }
                frame.info["color"] = color
                if let exif = CMGetAttachment(v.sampleBuffer, key: kCGImagePropertyExifDictionary, attachmentModeOut: nil) as? [String: Any],
                   JSONSerialization.isValidJSONObject(exif) {
                    frame.info["sample_exif"] = exif
                    if let exposure = exif[kCGImagePropertyExifExposureTime as String] as? NSNumber,
                       exposure.doubleValue.isFinite, exposure.doubleValue > 0 {
                        frame.info["sample_exposure_s"] = exposure.doubleValue
                    }
                    if let ratings = exif[kCGImagePropertyExifISOSpeedRatings as String] as? [NSNumber],
                       let iso = ratings.first?.doubleValue, iso.isFinite, iso > 0 {
                        frame.info["sample_iso"] = iso
                    }
                    if let focalLength = (exif[kCGImagePropertyExifFocalLength as String] as? NSNumber)?.doubleValue,
                       focalLength.isFinite, focalLength > 0 { latestFocalLengthMM = focalLength }
                    if let aperture = (exif[kCGImagePropertyExifFNumber as String] as? NSNumber)?.doubleValue,
                       aperture.isFinite, aperture > 0 { latestEXIFAperture = aperture }
                }
                if let data = CMGetAttachment(v.sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,
                                              attachmentModeOut: nil) as? Data, data.count >= MemoryLayout<matrix_float3x3>.size {
                    let k = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
                    if let pts = frame.rgbTime, k.columns.0.x.isFinite, k.columns.0.x > 0 {
                        latestFocalScale = (Double(k.columns.0.x) / Double(CVPixelBufferGetWidth(pb)), pts)
                    }
                    frame.info["K"] = Self.rowMajor(k)
                    frame.info["K_ref"] = [CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb)]
                    frame.info["K_source"] = "kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix"
                    frame.info["K_pixel_origin"] = "top_left_pixel_corner"
                    frame.info["K_pixel_origin_provenance"] = "assumed_corner_for_coherence_with_AVCameraCalibrationData; attachment_API_origin_not_explicit; experimental_unvalidated"
                }
            }
        }
        if let d = collection.synchronizedData(for: depthOut) as? AVCaptureSynchronizedDepthData {
            if d.timestamp.seconds.isFinite { frame.info["depth_timestamp"] = d.timestamp.seconds }
            else { frame.info["depth_timestamp_state"] = "invalid_CMTime" }
            if d.depthDataWasDropped {
                droppedDepth += 1
                frame.info["depth_sync_state"] = "flagged_drop"
                frame.info["depth_drop_reason"] = d.droppedReason.rawValue
            } else if d.timestamp.seconds.isFinite {
                frame.info["depth_sync_state"] = "delivered"
                handleDepth(d.depthData, time: d.timestamp.seconds, into: &frame)
            } else { frame.info["depth_sync_state"] = "unusable_invalid_timestamp" }
        }
        if let device {
            frame.info["observed_exposure_s"] = device.exposureDuration.seconds
            frame.info["observed_iso"] = device.iso
            frame.info["exposure_s"] = frame.info["sample_exposure_s"] ?? device.exposureDuration.seconds
            frame.info["iso"] = frame.info["sample_iso"] ?? Double(device.iso)
            frame.info["lens_position"] = device.lensPosition
            frame.info["device_observation_host_time"] = HostClock.now()
            frame.info["exposure_provenance"] = frame.info["sample_exposure_s"] != nil
                ? "sample_EXIF.ExposureTime" : "device_observed_during_callback; not sample exposure metadata"
            frame.info["iso_provenance"] = frame.info["sample_iso"] != nil ? "sample_EXIF.ISOSpeedRatings" : "device_observed_during_callback"
            frame.info["exposure_target_offset"] = device.exposureTargetOffset
            let gains = device.deviceWhiteBalanceGains
            frame.info["wb_gains_observed"] = [gains.redGain, gains.greenGain, gains.blueGain]
            frame.info["wb_provenance"] = "device_observed_during_callback; encoded RGB already white-balanced"
            frame.info["system_pressure_level"] = device.systemPressureState.level.rawValue
            frame.info["system_pressure_factors"] = device.systemPressureState.factors.rawValue
            let minimum = device.minimumFocusDistance
            frame.info["minimum_focus_distance_mm"] = minimum
            let minimumMetres: Double? = minimum > 0 ? Double(minimum) / 1000 : nil
            if let minimumMetres { frame.info["minimum_focus_distance_m"] = minimumMetres }
            frame.info["near_focus_guidance_m"] = CaptureWarnings.nearLimit(minimumFocusMetres: minimumMetres)
            frame.info["near_focus_guidance_source"] = minimum > 0 ? "runtime_minimum_plus_10mm_capture_warnings_v1" : "fallback_210mm_unknown_minimum"
            if device.iso >= device.activeFormat.maxISO * 0.95 || device.exposureTargetOffset < -1 {
                frame.info["exposure_warning"] = "Low light"
            }
        }
        // Empty callbacks are diagnostic events, not silently relabelled as late drops.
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
        frame.info["depth_observation"] = ["source_pixel_format": sourceType, "stored_pixel_format": "fdep",
            "conversion": source.depthDataType == kCVPixelFormatType_DepthFloat32 ? "identity_float32" : "AVDepthData.converting(toDepthDataType: DepthFloat32)",
            "units": "m", "type": "z", "filtered": source.isDepthDataFiltered,
            "accuracy": source.depthDataAccuracy == .absolute ? "absolute" : "relative",
            "quality": source.depthDataQuality == .high ? "high" : "low"]
        if let cal = source.cameraCalibrationData {
            frame.info["depth_cal"] = Self.calibration(cal)
            frame.info["depth_cal_state"] = "provided"
        } else { frame.info["depth_cal_state"] = "unavailable" }
        if let writer, describeNext {
            describeNext = false
            let accuracy = source.depthDataAccuracy == .absolute ? "absolute" : "relative"
            writer.setManifestValue("depth_source", [
                "source_pixel_format": sourceType,
                "source_kind": sourceType.hasPrefix("hdis") || sourceType.hasPrefix("fdis") ? "disparity" : "depth",
                "accuracy": accuracy,
                "filtered": source.isDepthDataFiltered,
                "quality": source.depthDataQuality == .high ? "high" : "low",
                "stored": source.depthDataType == kCVPixelFormatType_DepthFloat32
                    ? "float32 z-depth metres; original float32 values packed losslessly"
                    : "float32 z-depth metres; AVDepthData conversion from source format",
            ])
            writer.setManifestValue("depth_format", Self.depthFormat(accuracy: accuracy, filtered: source.isDepthDataFiltered,
                                                                     confidence: false, width: w, height: h, fps: fps))
            if !cameraSetup.isEmpty { writer.setManifestValue("camera_setup", cameraSetup) }
            if let cal = source.cameraCalibrationData {
                writer.setCalibration(Self.calibration(cal))
                surfaceIntrinsics = (Self.rowMajor(cal.intrinsicMatrix).map(Double.init),
                                     (Double(cal.intrinsicMatrixReferenceDimensions.width),
                                      Double(cal.intrinsicMatrixReferenceDimensions.height)))
            }
        }
    }

    static func calibration(_ c: AVCameraCalibrationData) -> [String: Any] {
        var out: [String: Any] = [
            "source": "AVCameraCalibrationData",
            "version": 2,
            "pixel_origin": "top_left_pixel_corner",
            "pixel_origin_provenance": "documented_AVCameraCalibrationData.intrinsicMatrix_and_lensDistortionCenter; raw_values_preserved",
            "registered_to_rgb": true,
            "registered_relation": "same_optical_frame_separately_calibrated_grids; not_asserted_same_pixel_grid",
            "depth_intrinsics": rowMajor(c.intrinsicMatrix),
            "depth_intrinsics_reference": [c.intrinsicMatrixReferenceDimensions.width, c.intrinsicMatrixReferenceDimensions.height],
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
