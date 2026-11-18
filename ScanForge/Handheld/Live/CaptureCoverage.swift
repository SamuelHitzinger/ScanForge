import CoreVideo
import Foundation

/// Bounded, single-flight coverage worker. The recorder submits after writer admission
/// is decided; only stored RGB metadata can pair with depth. Geometry and UI run separately.
/// Telemetry refers to the exact sampled timestamp, never to a later video frame.
final class CaptureCoverage {
    static let version = 4
    private struct RGBMetadata {
        let info: [String: Any]
        let imageWidth: Int?
        let feedback: HandheldFeedback.State
        let visual: CoverageVisualInput?
        var revisitVisual: CoverageVisualInput? = nil
    }
    private struct Work {
        let frame: RGBDRecordingWriter.Frame
        let visual: CoverageVisualInput
        let feedback: HandheldFeedback.State
        let imageWidth: Int?
        let validBlur: Double?
        let callbackRGBTime: Double?
        var revisitVisual: CoverageVisualInput? = nil
    }

    private let queue = DispatchQueue(label: "scanforge.coverage", qos: .utility)
    private let gate = DispatchSemaphore(value: 1)
    private let lock = NSLock()
    private let workflow: CaptureWorkflow
    private let fps: Double
    // Created on the worker from the first verified locked-distance metadata, before
    // any surface is inserted. A later distance change must never resize an existing map.
    private var tracker: SurfaceCoverageTracker?
    private var visualTracker = StationaryVisualTracker()
    private var objectTracker = ObjectVisualTracker()
    private let objectRevisits = CaptureObjectRevisits()
    private let surfaceMesh: CaptureSurfaceMesh
    private var maskJoin = CoverageFrameJoin<Work, LiveSegmenter.FrameResult>()
    private var pendingRGBOnly: [Double: Work] = [:]
    private var lastDepthCalibration: [String: Any]?
    private var lastDepthSize: (Int, Int)?
    private var segmentationRevision = 0
    private var segmentationLosses = 0
    private var lastSegmentationLossTime = -Double.infinity
    private var active = false
    private var stopped = false
    private var disabledReason: String?
    private var lastSubmitted = -Double.infinity
    private var lastImageCopied = -Double.infinity
    private var lastRevisitCopied = -Double.infinity
    private var lastMaskScheduled = -Double.infinity
    private var maxImageCopyMS = 0.0
    private var period = 0.1
    private var lastDrops = 0
    private var dropBaselineInitialized = false
    private var droppedAtStart = 0
    private var submitted = 0
    private var processed = 0
    private var busySkipped = 0
    private var rateSkipped = 0
    private var qualitySkipped = 0
    private var pairingSkipped = 0
    private var rgbHistory = SurfaceCoveragePolicy.RGBHistory<RGBMetadata>()
    private var maxLatencyMS = 0.0
    private var samples: [[String: Any]] = []
    private var snapshot = SurfaceCoverageSnapshot()
    private var geometryManifest: [String: Any] = [:]
    var onUpdate: ((SurfaceCoverageSnapshot) -> Void)?

    init(workflow: CaptureWorkflow, fps: Double = 30, segmentationAvailable: Bool = true) {
        self.workflow = workflow
        self.surfaceMesh = CaptureSurfaceMesh(object: workflow == .inHand)
        self.fps = fps
        if workflow == .inHand && !segmentationAvailable {
            disabledReason = "segmentation_unavailable"
            snapshot.prompt = "Install the object tracking models to use in-hand coverage."
        } else {
            snapshot.prompt = "Coverage starts after the camera is ready."
        }
    }

    func activate() {
        lock.lock()
        guard !stopped else { lock.unlock(); return }
        active = true
        let value = snapshot
        lock.unlock()
        onUpdate?(value)
    }

    /// Called synchronously before segmentation is queued and before writer
    /// admission. Only this exact RGB timestamp may later join its mask.
    func scheduleSegmentation(at time: Double) {
        lock.lock(); defer { lock.unlock() }
        guard workflow == .inHand, active, !stopped, disabledReason == nil else { return }
        guard time.isFinite, time - lastMaskScheduled >= period - 1e-6 else { return }
        lastMaskScheduled = time
        maskJoin.schedule(at: time)
    }

    func submitSegmentation(_ result: LiveSegmenter.FrameResult) {
        lock.lock()
        guard workflow == .inHand, !stopped, disabledReason == nil else { lock.unlock(); return }
        if result.mask == nil || (result.isSeed && submitted > 0) {
            segmentationRevision += 1
            segmentationLosses += 1
            lastSegmentationLossTime = max(lastSegmentationLossTime, result.time)
            maskJoin.clear(); pendingRGBOnly.removeAll()
            snapshot.tracking = false; snapshot.tint = []
            snapshot.prompt = result.isSeed && submitted > 0
                ? "Object changed. Start a new recording for a new view map."
                : "Coverage paused. Object segmentation was lost."
            if result.isSeed && submitted > 0 { disabledReason = "object_reseeded"; surfaceMesh.stop(); objectRevisits.stop() }
            let value = snapshot
            lock.unlock(); onUpdate?(value); return
        }
        guard active else { lock.unlock(); return }
        guard !result.isSeed else { lock.unlock(); return }
        maskJoin.prune(at: HostClock.now())
        flushRGBOnlyLocked(at: HostClock.now())
        guard maskJoin.contains(result.time) else { lock.unlock(); return }
        maskJoin.attach(result: result, at: result.time)
        let pair = maskJoin.takeReady()
        lock.unlock()
        if let pair { enqueue(pair.frame, segmentation: pair.result) }
    }

    func submit(_ input: RGBDRecordingWriter.Frame, feedback: HandheldFeedback.State,
                totalRGBDrops: Int, rgbStored: Bool) {
        let callbackRGBTime = input.rgbTime.flatMap { $0.isFinite ? $0 : nil }
        let depthTime = input.depthTime.flatMap { $0.isFinite ? $0 : nil }
        guard let callbackTime = [callbackRGBTime, depthTime].compactMap({ $0 }).max() else { return }
        lock.lock()
        guard active, !stopped, disabledReason == nil else { lock.unlock(); return }
        if !dropBaselineInitialized {
            lastDrops = totalRGBDrops; droppedAtStart = totalRGBDrops; dropBaselineInitialized = true
        }
        if ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue {
            disabledReason = "thermal"
        } else if totalRGBDrops > lastDrops {
            if period < 0.2 { period = 0.2 } else { disabledReason = "rgb_drops" }
            lastDrops = totalRGBDrops
        }
        if let reason = disabledReason {
            surfaceMesh.stop()
            objectRevisits.stop()
            snapshot.tracking = false; snapshot.tint = []
            snapshot.prompt = "Coverage paused to protect the recording."
            snapshot.time = callbackTime
            let value = snapshot
            geometryManifest["disabled_reason"] = reason
            lock.unlock(); onUpdate?(value); return
        }

        if input.depth != nil, let size = input.depthSize, let cal = input.info["depth_cal"] as? [String: Any] {
            lastDepthCalibration = cal; lastDepthSize = size
        }

        if rgbStored, let callbackRGBTime {
            let keys = ["K", "K_ref", "K_pixel_origin", "attitude", "motion_association_error_s", "roi_predicted_blur_px",
                        "focus_distance_m", "focus_sharp_range_m"]
            let info = Dictionary(uniqueKeysWithValues: keys.compactMap { key in input.info[key].map { (key, $0) } })
            var visual: CoverageVisualInput?
            var revisitVisual: CoverageVisualInput?
            let blur = (info["roi_predicted_blur_px"] as? NSNumber)?.doubleValue
            let selected = workflow == .inHand ? maskJoin.contains(callbackRGBTime)
                : SurfaceCoveragePolicy.visualSamplingReady(time: callbackRGBTime, previous: lastImageCopied,
                    period: period, fps: fps, blur: blur)
            if selected, let buffer = input.pixelBuffer {
                let began = HostClock.now()
                visual = CoverageVisualInput.copy(buffer)
                if workflow == .inHand, callbackRGBTime - lastRevisitCopied >= 0.4, objectRevisits.ready {
                    revisitVisual = CoverageVisualInput.copy(buffer, maximumWidth: 1280)
                    if revisitVisual != nil { lastRevisitCopied = callbackRGBTime }
                }
                maxImageCopyMS = max(maxImageCopyMS, (HostClock.now() - began) * 1000)
                if visual != nil { lastImageCopied = callbackRGBTime }
            }
            let metadata = RGBMetadata(info: info,
                imageWidth: input.pixelBuffer.map { CVPixelBufferGetWidth($0) }, feedback: feedback, visual: visual,
                revisitVisual: revisitVisual)
            rgbHistory.remember(at: callbackRGBTime, duration: input.info["rgb_sample_duration_s"] as? Double,
                                fps: fps, metadata: metadata)
            if workflow == .inHand, let visual, let cal = lastDepthCalibration, let size = lastDepthSize {
                // Current RGB K and exact mask, but no invented depth measurement.
                // Locked-camera lens calibration may bridge an absent depth packet.
                var frame = input
                frame.pixelBuffer = nil; frame.depth = nil; frame.depthTime = nil; frame.depthSize = size
                frame.info = info; frame.info["depth_cal"] = cal
                frame.info["pose_calibration_reused"] = true
                pendingRGBOnly[callbackRGBTime] = Work(frame: frame, visual: visual, feedback: feedback,
                    imageWidth: metadata.imageWidth,
                    validBlur: blur.flatMap { $0.isFinite && $0 >= 0 ? $0 : nil }, callbackRGBTime: callbackRGBTime,
                    revisitVisual: revisitVisual)
                if pendingRGBOnly.count > 8, let oldest = pendingRGBOnly.keys.min() { pendingRGBOnly.removeValue(forKey: oldest) }
            }
        }
        rgbHistory.prune(at: callbackTime)
        maskJoin.prune(at: callbackTime)
        guard input.depth != nil, input.depthSize != nil, let depthTime,
              let paired = rgbHistory.nearest(to: depthTime), let visual = paired.metadata.visual,
              paired.time > lastSubmitted else {
            pairingSkipped += 1
            flushRGBOnlyLocked(at: callbackTime)
            let pair = maskJoin.takeReady()
            lock.unlock()
            if let pair { enqueue(pair.frame, segmentation: pair.result) }
            return
        }
        let time = paired.time
        let associated = paired.metadata
        // Pose must keep running on callbacks without a fresh quality measurement.
        // Missing blur freezes grades, rather than silently losing every other view.
        let blur = (associated.info["roi_predicted_blur_px"] as? NSNumber)?.doubleValue
        let validBlur = blur.flatMap { $0.isFinite && $0 >= 0 ? $0 : nil }
        if validBlur == nil { qualitySkipped += 1 }
        // Tracking owns reduced luma, depth and small metadata. It never retains
        // a full-resolution camera pixel buffer, even while waiting for its worker.
        var frame = input
        frame.rgbTime = time
        frame.pixelBuffer = nil
        frame.info = associated.info
        frame.info["depth_cal"] = input.info["depth_cal"]
        if let distance = input.info["roi_depth"] as? [String: Any],
           let roiTime = distance["roi_rgb_pts"] as? Double, abs(roiTime - time) <= 1e-6 {
            frame.info["roi_depth"] = distance
        }
        let work = Work(frame: frame, visual: visual, feedback: associated.feedback,
            imageWidth: associated.imageWidth, validBlur: validBlur, callbackRGBTime: callbackRGBTime,
            revisitVisual: associated.revisitVisual)
        if workflow == .inHand {
            pendingRGBOnly.removeValue(forKey: time)
            maskJoin.attach(frame: work, at: time)
            flushRGBOnlyLocked(at: callbackTime)
            let pair = maskJoin.takeReady()
            lock.unlock()
            if let pair { enqueue(pair.frame, segmentation: pair.result) }
        } else {
            lock.unlock()
            enqueue(work, segmentation: nil)
        }
    }

    private func flushRGBOnlyLocked(at time: Double) {
        for key in pendingRGBOnly.keys.sorted() where time - key > max(1 / fps, 0.025) {
            if let work = pendingRGBOnly.removeValue(forKey: key), maskJoin.contains(key) {
                maskJoin.attach(frame: work, at: key)
            }
        }
    }

    private func enqueue(_ work: Work, segmentation: LiveSegmenter.FrameResult?) {
        guard let time = work.frame.rgbTime else { return }
        lock.lock()
        guard active, !stopped, disabledReason == nil, time > lastSubmitted,
              workflow != .inHand || time > lastSegmentationLossTime else { lock.unlock(); return }
        // Bound both telemetry and queued work. Coverage never waits on recording.
        guard submitted < 900 else { disabledReason = "sample_budget"; surfaceMesh.stop(); objectRevisits.stop(); lock.unlock(); return }
        guard gate.wait(timeout: .now()) == .success else { busySkipped += 1; lock.unlock(); return }
        submitted += 1; lastSubmitted = time
        let revision = segmentationRevision
        lock.unlock()
        let pairedFrame = work.frame
        let imageWidth = work.imageWidth
        let associatedFeedback = work.feedback
        let validBlur = work.validBlur
        queue.async { [self] in
            defer { gate.signal() }
            lock.lock(); let shouldRun = !stopped && disabledReason == nil && revision == segmentationRevision; lock.unlock()
            guard shouldRun else { return }
            let start = HostClock.now()
            let tracker = self.tracker ?? SurfaceCoverageTracker(mode: workflow == .inHand ? .object : .world,
                focusDistanceM: (pairedFrame.info["focus_distance_m"] as? NSNumber)?.doubleValue, visualTracking: true)
            self.tracker = tracker
            let sharpRange = Self.sharpRange(pairedFrame.info)
            let motionKnownGood = imageWidth.map { width in
                width > 0 && validBlur.map { $0 / Double(width) <= CaptureWarnings.maxBlurWidthFraction } == true
            } ?? false
            let allowed = motionKnownGood && !associatedFeedback.tooFast && !associatedFeedback.tooClose
                && !associatedFeedback.tooFarForFocus && !associatedFeedback.blurry
            let roi = associatedFeedback.tracking ? associatedFeedback.roi : nil
            var value: SurfaceCoverageSnapshot
            var meshCorrections: [Double: CoveragePose] = [:]
            var rawObjectPose: RGBDWindowOptimizer.Pose?
            if workflow == .inHand {
                let calibrated = segmentation?.mask.flatMap {
                    work.visual.calibrated(pairedFrame, mask: $0, requiresMotion: false)
                }
                let tracked = calibrated.flatMap { image -> ObjectVisualTracker.Result? in
                    guard let mask = image.mask else { return nil }
                    return objectTracker.process(.init(time: time, image: image.image,
                        depthAt: image.depth.axial, mask: mask, camera: image.camera))
                }
                rawObjectPose = tracked?.objectToCamera
                if let visual = work.revisitVisual, let mask = segmentation?.mask, let tracked {
                    objectRevisits.submit(visual, frame: pairedFrame, mask: mask, tracking: tracked)
                }
                value = tracker.processObjectVisual(pairedFrame, tracking: tracked,
                    mask: segmentation?.mask, sharpRangeM: sharpRange, allowsObservation: allowed)
                for (timestamp, refined) in tracked?.refinedPoses ?? [:] {
                    meshCorrections[timestamp] = CoveragePose(mapToCamera: refined)
                }
                if objectTracker.continuityLost {
                    value.prompt = "Object tracking lost. Start a new recording for a new view map."
                    value.frameMetadata["object_continuity_lost"] = true
                }
            } else {
                let calibrated = work.visual.calibrated(pairedFrame)
                let tracked = calibrated.flatMap { image in
                    visualTracker.process(time: time, image: image.image, camera: image.camera,
                        opticalToMotion: image.opticalToMotion, hasCoverageDepth: image.depth.hasCoverageDepth, depthAt: image.depth.axial)
                }
                value = tracker.processVisual(pairedFrame, tracking: tracked,
                    sharpRangeM: sharpRange, allowsObservation: allowed, roi: roi)
            }
            if value.tracking, let pose = value.pose {
                surfaceMesh.submit(pairedFrame, pose: pose, mask: workflow == .inHand ? segmentation?.mask : nil,
                    sharp: sharpRange, qualified: allowed, corrections: meshCorrections,
                    rawObjectPose: rawObjectPose, graphCorrections: objectRevisits.current().graph)
            }
            let meshOutput = surfaceMesh.current()
            let revisits = objectRevisits.current()
            if workflow == .inHand, value.tracking, let graph = revisits.graph,
               graph.acceptedLoops == 0, let first = graph.times.first, time - first > 12 {
                value.prompt = "Return to an earlier view to help align the surface."
            }
            value.mesh = meshOutput.mesh; value.meshTime = meshOutput.time
            value.meshLimited = meshOutput.metadata["retention_capacity_reached"] as? Bool == true
                || meshOutput.metadata["triangle_capacity_reached"] as? Bool == true
                || (meshOutput.metadata["capacity_omissions"] as? Int ?? 0) > 0
            var row = value.frameMetadata
            row["surface_mesh"] = meshOutput.metadata
            if workflow == .inHand { row["object_revisits"] = revisits.metadata }
            row["quality_inputs_available"] = (imageWidth ?? 0) > 0 && sharpRange != nil && validBlur != nil
            row["quality_gate_passed"] = allowed && sharpRange != nil
            row["motion_quality_scope"] = "target_ROI_proxy_not_per_surface_blur"
            if let depthTime = pairedFrame.depthTime { row["rgb_minus_depth_s"] = time - depthTime }
            if pairedFrame.info["pose_calibration_reused"] as? Bool == true {
                row["pose_calibration"] = "last_depth_lens_calibration_with_current_rgb_K_no_depth_measurement"
            }
            if pairedFrame.depthTime != nil, let callbackRGBTime = work.callbackRGBTime {
                row["depth_callback_rgb_time"] = callbackRGBTime
            }
            if let segmentation {
                row["mask_time"] = segmentation.time
                row["mask_available"] = segmentation.mask != nil
                row["mask_processing_age_s"] = max(0, start - segmentation.time)
                row["mask_association"] = "exact_admitted_rgb_timestamp"
            }
            row["processing_ms"] = (HostClock.now() - start) * 1000
            if let width = imageWidth, width > 0, let validBlur { row["predicted_blur_px_1920"] = validBlur * 1920 / Double(width) }
            if let sharpRange { row["sharp_range_m"] = [sharpRange.lowerBound, sharpRange.upperBound] }
            lock.lock()
            guard !stopped, disabledReason == nil, revision == segmentationRevision else { lock.unlock(); return }
            processed += 1
            maxLatencyMS = max(maxLatencyMS, (HostClock.now() - start) * 1000)
            samples.append(row)
            geometryManifest = tracker.manifest
            snapshot = value
            lock.unlock()
            onUpdate?(value)
        }
    }

    private static func sharpRange(_ info: [String: Any]) -> ClosedRange<Double>? {
        guard let raw = info["focus_sharp_range_m"] as? [Any], raw.count == 2,
              let near = (raw[0] as? NSNumber)?.doubleValue else { return nil }
        let far = (raw[1] as? NSNumber)?.doubleValue ?? (raw[1] is NSNull ? 3.0 : .nan)
        guard near.isFinite, far.isFinite, near > 0, far >= near else { return nil }
        return near...far
    }

    func current() -> SurfaceCoverageSnapshot {
        lock.lock(); defer { lock.unlock() }; return snapshot
    }

    /// Does not join the worker. In-flight results after this boundary are deliberately
    /// omitted; recording finalization never waits on a coverage calculation.
    func stop() -> [String: Any] {
        objectRevisits.stop()
        surfaceMesh.stop()
        lock.lock(); stopped = true; maskJoin.clear(); pendingRGBOnly.removeAll(); defer { lock.unlock() }; return manifestLocked()
    }

    func manifest() -> [String: Any] {
        lock.lock(); defer { lock.unlock() }; return manifestLocked()
    }

    private func manifestLocked() -> [String: Any] {
        var result = geometryManifest
        result["version"] = Self.version
        result["mode"] = workflow == .stationary ? "world" : "object"
        result["validation"] = "experimental_not_device_qualified"
        result["quality_scope"] = "known_LiDAR_surface_view_diversity_not_reconstruction_completeness"
        result["enabled"] = disabledReason == nil
        result["disabled_reason"] = disabledReason.map { $0 as Any } ?? NSNull()
        result["processed"] = processed
        result["submitted"] = submitted
        result["busy_skipped"] = busySkipped
        result["rate_skipped"] = rateSkipped
        result["quality_skipped"] = qualitySkipped
        result["pairing_skipped"] = pairingSkipped
        result["rgb_depth_pairing"] = "nearest_admitted_rgb_metadata_within_half_frame_and_25ms"
        result["in_flight_omitted"] = max(0, submitted - processed)
        result["rate_hz"] = 1 / period
        result["max_latency_ms"] = maxLatencyMS
        result["max_reduced_image_copy_ms"] = maxImageCopyMS
        result["pose_source"] = workflow == .inHand ? "object_visual_depth_window" : "gyro_visual_metric_landmarks"
        result["pose_anchor_max_depth_m"] = workflow == .inHand ? 0.6 : StationaryVisualTracker.maxPoseDepthM
        if workflow == .inHand {
            result["mask_join_expired"] = maskJoin.expired
            result["mask_join_superseded"] = maskJoin.superseded
            result["mask_join_unmatched"] = maskJoin.unmatched
            result["mask_join_pending"] = maskJoin.count
            result["mask_association"] = "exact_admitted_rgb_timestamp"
            result["maximum_pose_gap_s"] = 0.4
            result["loop_corrections"] = true
            result["loop_correction_target"] = "retained_surface_mesh_local_tracking_keeps_original_gauge"
            result["object_revisits"] = objectRevisits.current().metadata
            result["segmentation_losses"] = segmentationLosses
        }
        result["rgb_drops_since_start"] = max(0, lastDrops - droppedAtStart)
        result["samples"] = samples
        result["samples_clock"] = "host_uptime_s_exact_rgb_timestamp"
        result["seen_surface_shares"] = snapshot.seenShares
        result["surface_mesh"] = surfaceMesh.current().metadata
        return result
    }
}
