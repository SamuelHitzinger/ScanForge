import CoreGraphics
import CoreVideo
import Foundation
import Vision

/// Live capture feedback for the handheld scan (HANDHELD-PLAN §7), limited on purpose: the
/// tapped object's box from a `VNTrackObjectRequest`, whether it is in frame, blur / too fast
/// (sharpness + frame-difference flow inside the box; never "degrees turned") and distance
/// (median depth in the box). The box is written per frame as `roi`; it is feedback only,
/// never a mask. Runs on the capture queue, except the one-off seed segmentation.
///
/// Coordinates: normalised in the native landscape image, origin top-left, y down.
final class HandheldFeedback {
    struct State: Equatable {
        /// Last tracked box.
        var roi: CGRect?
        /// The tracker has the target in this frame.
        var tracking = false
        /// Seconds since the target was last tracked (0 while tracked).
        var lostSeconds = 0.0
        /// The box keeps a margin to the image edges.
        var inFrame = true
        var blurry = false
        /// Capture warnings after the policy's hold and display windows.
        var tooFast = false
        var tooClose = false
        var tooCloseForFocus = false
        var tooFarForFocus = false
        /// Median depth in the box (m).
        var distance: Double?
        var distanceState = "unavailable"
        var distanceAge: Double?
        var distanceExpiresAt: Double?
        /// Added objects of a multi-tap scan (docs/SCAN-MODES.md), in the order they were tapped.
        var companions: [Companion] = []
        /// Consumers must also expire a published reading when callbacks stop.
        /// Legacy experimental sources have no new expiry policy.
        func freshDistance(at time: Double) -> Double? {
            if let distanceExpiresAt, !time.isFinite || time >= distanceExpiresAt { return nil }
            return distance
        }
    }

    /// An object that moves together with the selected one: its own box tracker, never re-acquired once lost.
    struct Companion: Equatable {
        var roi: CGRect
        var tracking: Bool
    }

    private struct CompanionTracker {
        let request: VNTrackObjectRequest
        let handler: VNSequenceRequestHandler
    }

    /// Provisional thresholds, pending real data (tune on the E1 clips).
    enum Limits {
        static let minConfidence: Float = 0.3
        static let edgeMargin: CGFloat = 0.02
        // Until 2026-11-18 "too fast" was also box speed > 0.6 image heights/s or flow > 90 native px/s; it is now
        // CaptureWarnings.tooFast (gyro rate or predicted blur, thresholds from recordings).
        /// Tracker and measurements run on every n-th RGB frame.
        static let every = 2
        /// Grid cell (native pixels) of the frame-difference flow.
        static let cell = 16
    }

    private struct Grid {
        var values: [Float]
        var width: Int
        var height: Int
        var t: Double
    }

    private(set) var state = State()
    /// Optional Phase 2 worker. Nil preserves the Phase 1 capture path exactly.
    var liveGuidance: LiveGuidance?
    private let queue: DispatchQueue
    private let seedQueue = DispatchQueue(label: "scanforge.handheld.seed", qos: .userInitiated)
    private var handler = VNSequenceRequestHandler()
    private var request: VNTrackObjectRequest?
    private var seedGeneration = UUID()
    private var lostAt: Double?
    private var trackingGap: CapturePolicy.TrackingGap?
    private var frameCount = 0
    private var lastSeen: Double?
    private var trackingSince: Double?
    private var lastCentre: (p: CGPoint, t: Double)?
    private var grid: Grid?
    private var best: (value: Double, t: Double)?
    private var warnings = CaptureWarnings.Monitor()
    private var lockedFocusRange: CaptureWarnings.FocusRange?
    private let calibratedRear: Bool
    private let fps: Double
    private var distanceAssociation = CalibratedDistance()
    private var lastDistance: (value: Double, time: Double)?
    private var associationResetReason = "new_source"
    /// Parallel to `state.companions`; nil once that object is lost.
    private var companionTrackers: [CompanionTracker?] = []
    private var companionGeneration = UUID()

    /// `queue` is the capture source's queue (every frame arrives there).
    init(queue: DispatchQueue, calibratedRear: Bool = false, fps: Double = 30) {
        self.queue = queue
        self.calibratedRear = calibratedRear
        self.fps = fps
    }

    /// Any thread. Does not cancel seed segmentation or reset the object tracker.
    func resetDistanceAssociation(reason: String) {
        queue.async { [self] in clearDistanceAssociation(reason: reason) }
    }

    private func clearDistanceAssociation(reason: String) {
        distanceAssociation.reset(); lastDistance = nil
        state.distance = nil; state.distanceAge = nil; state.distanceExpiresAt = nil; state.distanceState = "reset"
        warnings.resetDistance()
        state.tooClose = false; state.tooCloseForFocus = false; state.tooFarForFocus = false
        associationResetReason = reason
    }

    /// Capture queue. The range belongs to a verified camera lock and survives phase changes.
    func setLockedFocusRange(_ range: CaptureWarnings.FocusRange?) {
        lockedFocusRange = range
        warnings.resetDistance()
        state.tooClose = false; state.tooCloseForFocus = false; state.tooFarForFocus = false
    }

    /// Segment precisely the recorded image the user tapped, not a later capture frame.
    func seed(at point: CGPoint, frame: LabSeedFrame,
              completion: @escaping (_ box: CGRect, _ roiSource: String, _ livePrompt: String?) -> Void) {
        queue.async { [self] in
            let generation = UUID()
            seedGeneration = generation
            request = nil
            clearDistanceAssociation(reason: "seed")
            let useSeedDepth = !calibratedRear
            seedQueue.async { [weak self] in
                let instance = Self.instanceBox(frame.pixelBuffer, at: point)
                let box = instance ?? Self.fallbackBox(at: point, frame: frame, useDepth: useSeedDepth)
                self?.queue.async { [weak self] in
                    guard let self, self.seedGeneration == generation else { return }
                    var livePrompt: String?
                    if let guidance = self.liveGuidance,
                       let prompt = CaptureSeedPrompt(tap: point, instanceROI: instance) {
                        guidance.seed(prompt, frame: frame)
                        livePrompt = prompt.provenance
                    }
                    self.startTracker(box, time: frame.time, keepLost: false)
                    // Initialise the sequence on the immutable seed image before live frames.
                    if let request = self.request {
                        try? self.handler.perform([request], on: frame.pixelBuffer, orientation: .up)
                    }
                    completion(box, instance == nil ? "fallback" : "vision_instance", livePrompt)
                }
            }
        }
    }

    /// Surface mode: follow the region the user dragged over, its bounding `box` on the preview image `frame`, with
    /// the same tracker (no instance segmentation: a region of a table is not an object).
    func seed(box: CGRect, frame: LabSeedFrame, completion: @escaping () -> Void) {
        queue.async { [self] in
            seedGeneration = UUID()
            request = nil
            clearDistanceAssociation(reason: "seed_region")
            startTracker(box, time: frame.time, keepLost: false)
            if let request { try? handler.perform([request], on: frame.pixelBuffer, orientation: .up) }
            completion()
        }
    }

    // MARK: - Added objects (multi-tap)

    /// Adds an object that moves with the selected one, tapped on the preview image `frame`. `completion(true)` once
    /// its tracker runs (any thread). Never more than MultiTapSelection.maxObjects objects in all.
    func addCompanion(at point: CGPoint, frame: LabSeedFrame, completion: @escaping (Bool) -> Void) {
        queue.async { [self] in
            guard MultiTapSelection.canAdd(added: state.companions.count) else { completion(false); return }
            let generation = companionGeneration
            let useSeedDepth = !calibratedRear
            seedQueue.async { [weak self] in
                let box = Self.instanceBox(frame.pixelBuffer, at: point)
                    ?? Self.fallbackBox(at: point, frame: frame, useDepth: useSeedDepth)
                self?.queue.async { [weak self] in
                    guard let self, self.companionGeneration == generation,
                          MultiTapSelection.canAdd(added: self.state.companions.count) else { completion(false); return }
                    let request = VNTrackObjectRequest(detectedObjectObservation:
                        VNDetectedObjectObservation(boundingBox: HandheldCoordinates.nativeBoxToVision(box)))
                    request.trackingLevel = .accurate
                    let handler = VNSequenceRequestHandler()
                    // Initialise the sequence on the tapped image, as for the first object.
                    try? handler.perform([request], on: frame.pixelBuffer, orientation: .up)
                    self.companionTrackers.append(CompanionTracker(request: request, handler: handler))
                    self.state.companions.append(Companion(roi: box, tracking: true))
                    completion(true)
                }
            }
        }
    }

    /// Removes the added object at `index` (any thread).
    func removeCompanion(at index: Int) {
        queue.async { [self] in
            guard state.companions.indices.contains(index), companionTrackers.indices.contains(index) else { return }
            companionTrackers.remove(at: index)
            state.companions.remove(at: index)
        }
    }

    /// Stops following the added objects (any thread): after their taps were committed, or for a new selection.
    func clearCompanions() {
        queue.async { [self] in
            companionGeneration = UUID()
            companionTrackers = []
            state.companions = []
        }
    }

    /// Capture queue: one tracking step of every added object on the same image as the first object.
    private func trackCompanions(_ pb: CVPixelBuffer) {
        for index in companionTrackers.indices {
            guard let tracker = companionTrackers[index] else { continue }
            var box: CGRect?
            do {
                try tracker.handler.perform([tracker.request], on: pb, orientation: .up)
                if let observation = tracker.request.results?.first as? VNDetectedObjectObservation {
                    tracker.request.inputObservation = observation
                    if observation.confidence >= Limits.minConfidence {
                        box = HandheldCoordinates.visionBoxToNative(observation.boundingBox)
                    }
                }
            } catch {
                // A failed track is a loss.
            }
            if let b = box, b.width > 0.01, b.height > 0.01, b.midX > 0, b.midX < 1, b.midY > 0, b.midY < 1 {
                state.companions[index] = Companion(roi: b.intersection(CGRect(x: 0, y: 0, width: 1, height: 1)),
                                                    tracking: true)
            } else {
                companionTrackers[index] = nil
                state.companions[index].tracking = false
            }
        }
    }

    /// Stops tracking (any thread).
    func reset() {
        queue.async { [self] in
            seedGeneration = UUID()
            companionGeneration = UUID()
            companionTrackers = []
            lostAt = nil
            trackingGap = nil
            request = nil
            grid = nil
            lockedFocusRange = nil
            state = State()
            clearDistanceAssociation(reason: "tracker_reset")
        }
    }

    // MARK: - Frames (capture queue)

    func process(_ frame: inout RGBDRecordingWriter.Frame) {
        defer {
            // Check after tracking so the loss frame itself keeps the gyro hold
            // and display window. A nil flow measurement clears the box blur hold.
            if calibratedRear, !state.tracking, let pb = frame.pixelBuffer, let t = frame.rgbTime {
                let motion = CaptureWarnings.Motion(flowPxPerSecond: nil, gyroRadPerSecond: frame.info["gyro_rad_s"] as? Double,
                    exposureSeconds: frame.info["exposure_s"] as? Double, imageWidth: CVPixelBufferGetWidth(pb), sharpnessRatio: nil)
                state.tooFast = warnings.motion(motion, at: t)
                frame.info["warning_moving_too_fast"] = state.tooFast
            }
            if calibratedRear { measureAssociatedDistance(frame: &frame) }
            if let lastSeen, state.tracking { frame.info["roi_measured_rgb_pts"] = lastSeen }
            liveGuidance?.submit(frame, feedback: state)
        }
        guard let pb = frame.pixelBuffer, let t = frame.rgbTime else { return }
        if let lostAt {
            state.tracking = false
            state.lostSeconds = max(0, t - lostAt)
            guard trackingGap?.active(at: t) == true else { return }
        }
        guard let request else { return }
        frameCount += 1
        guard frameCount % Limits.every == 0 else {
            if state.tracking, let roi = state.roi { frame.info["roi"] = HandheldCoordinates.roi(roi) }
            return
        }
        if !companionTrackers.isEmpty { trackCompanions(pb) }

        var box: CGRect?
        var measured: VNDetectedObjectObservation?
        do {
            try handler.perform([request], on: pb, orientation: .up)
            if let observation = request.results?.first as? VNDetectedObjectObservation {
                measured = observation
                if observation.confidence >= Limits.minConfidence { box = HandheldCoordinates.visionBoxToNative(observation.boundingBox) }
            }
        } catch {
            // Keep the last trusted input observation.
        }

        if lostAt != nil, let last = state.roi {
            guard trackingGap?.accepts(box, confidence: measured?.confidence ?? 0, last: last, time: t) == true else { return }
            lostAt = nil
            trackingGap = nil
            grid = nil
            trackingSince = t
            clearDistanceAssociation(reason: "tracking_resumed")
            frame.info["tracking_resumed"] = true
        }
        guard let b = box, b.width > 0.01, b.height > 0.01, b.midX > 0, b.midX < 1, b.midY > 0, b.midY < 1 else {
            lostAt = lastSeen ?? t
            if calibratedRear { trackingGap = CapturePolicy.TrackingGap(started: t) }
            state.tracking = false
            state.lostSeconds = max(0, t - (lostAt ?? t))
            state.blurry = false
            if calibratedRear { warnings.resetDistance() }
            else { state.tooFast = false; warnings.reset() }
            state.tooClose = false
            state.tooCloseForFocus = false
            state.tooFarForFocus = false
            lastCentre = nil
            return
        }
        if let measured { request.inputObservation = measured }
        let roi = b.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        let m = Limits.edgeMargin
        state.roi = roi
        state.tracking = true
        state.lostSeconds = 0
        state.inFrame = b.minX >= m && b.minY >= m && b.maxX <= 1 - m && b.maxY <= 1 - m
        lastSeen = t
        frame.info["roi"] = HandheldCoordinates.roi(roi)
        if calibratedRear {
            let generation = distanceAssociation.generation
            distanceAssociation.remember(time: t, duration: frame.info["rgb_sample_duration_s"] as? Double,
                fps: fps, box: HandheldCoordinates.roi(roi), width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb), info: frame.info)
            if distanceAssociation.generation != generation { lastDistance = nil }
        }
        measure(pb, box: roi, time: t, frame: &frame)
    }

    private func measureAssociatedDistance(frame: inout RGBDRecordingWriter.Frame) {
        // A depth-only callback may carry an old PTS. Its own timestamp must not
        // make stale guidance look fresh again; AVF records host delivery in the
        // same declared clock domain. This is reported sample age, not physical lag.
        let now = [frame.rgbTime, frame.depthTime, frame.info["host_delivery_time"] as? Double]
            .compactMap { $0 }.filter { $0.isFinite }.max() ?? HostClock.now()
        var result = distanceAssociation.measure(depth: frame.depth, width: frame.depthSize?.0 ?? 0,
            height: frame.depthSize?.1 ?? 0, time: frame.depthTime ?? frame.info["depth_timestamp"] as? Double, now: now,
            calibration: frame.info["depth_cal"] as? [String: Any], flaggedDrop: frame.info["depth_sync_state"] as? String == "flagged_drop")
        if !state.tracking {
            result.state = "target_not_tracked"; result.median = nil; lastDistance = nil
        } else if let value = result.median, let time = result.depthTime { lastDistance = (value, time) }
        if state.tracking {
            let warning = warnings.warningForDistance(result.median,
                minimumFocusMetres: frame.info["minimum_focus_distance_m"] as? Double, focusRange: lockedFocusRange, at: now)
            // Distance alone is not a fault: on the first composite scans (2026-12-13) the frames flagged "too close"
            // were sharper than the rest (focus had locked at the distance the user held). Warn when the picture is
            // blurry, or when the object is far inside the lens limit.
            let minimum = frame.info["minimum_focus_distance_m"] as? Double
            let veryClose = (result.median ?? .infinity) < 0.8 * CaptureWarnings.nearLimit(minimumFocusMetres: minimum)
            frame.info["distance_warning_raw"] = warning.map { String(describing: $0) } ?? "none"
            state.tooCloseForFocus = warning == .nearerThanFocus && (state.blurry || veryClose)
            state.tooFarForFocus = warning == .fartherThanFocus && state.blurry
            state.tooClose = (warning == .nearLensLimit && (state.blurry || veryClose)) || state.tooCloseForFocus
            frame.info["warning_too_close"] = state.tooClose
            frame.info["warning_too_close_for_focus"] = state.tooCloseForFocus
            frame.info["warning_too_far_for_focus"] = state.tooFarForFocus
        } else if !["no_depth", "depth_flagged_drop", "no_roi_within_tolerance", "roi_not_yet_available"].contains(result.state) {
            lastDistance = nil
        }
        if let lockedFocusRange {
            frame.info["focus_distance_m"] = lockedFocusRange.focusMetres
            frame.info["focus_sharp_range_m"] = [lockedFocusRange.near as Any,
                lockedFocusRange.far.map { $0 as Any } ?? NSNull()]
        }
        state.distance = nil; state.distanceAge = nil; state.distanceExpiresAt = nil; state.distanceState = result.state
        if let lastDistance, now >= lastDistance.time, now - lastDistance.time <= CalibratedDistance.displaySeconds {
            state.distance = lastDistance.value; state.distanceAge = now - lastDistance.time
            state.distanceExpiresAt = lastDistance.time + CalibratedDistance.displaySeconds
            if result.median == nil { state.distanceState = "recent_measurement" }
        }
        var metadata = result.metadata
        metadata["association_generation"] = distanceAssociation.generation
        metadata["last_reset_reason"] = associationResetReason
        if let time = result.depthTime { metadata["reported_delivery_age_s"] = now - time }
        if let age = state.distanceAge { metadata["display_measurement_age_s"] = age }
        frame.info["roi_depth"] = metadata // Own depth row, never redefines historical roi_distance_m.
    }

    private func measure(_ pb: CVPixelBuffer, box: CGRect, time t: Double, frame: inout RGBDRecordingWriter.Frame) {
        let width = CVPixelBufferGetWidth(pb)
        lastCentre = (CGPoint(x: box.midX, y: box.midY), t)
        // "Moving too fast" (2026-11-18, CaptureWarnings): predicted blur of the object (normal flow in its box times
        // the exposure) as a share of the image width, or phone rotation during exposure, each held 0.25 s.
        var flowPxPerSecond: Double?
        var sharpnessRatio: Double?

        if let luma = Self.luma(pb, box: box, previous: grid) {
            if let flow = luma.flowCells, let previous = grid, t > previous.t {
                let pxPerSecond = flow * Double(Limits.cell) / (t - previous.t)
                flowPxPerSecond = pxPerSecond
                frame.info["roi_flow_px_per_s"] = pxPerSecond
                if let exposure = frame.info["exposure_s"] as? Double {
                    frame.info["roi_predicted_blur_px"] = pxPerSecond * exposure
                    frame.info["roi_predicted_blur_provenance"] = "normal-flow proxy times exposure; advisory, not physical blur measurement"
                    frame.info["roi_predicted_blur_exposure_provenance"] = frame.info["exposure_provenance"]
                }
            }
            frame.info["roi_sharpness_laplacian_variance"] = luma.sharpness
            frame.info["roi_luma_mean_code"] = luma.mean
            frame.info["roi_dark_fraction"] = luma.darkFraction
            frame.info["roi_bright_fraction"] = luma.brightFraction
            frame.info["roi_luma_provenance"] = "sampled encoded-range luma; clipping thresholds provisional; full-range 5/250, video-range 20/231"
            grid = Grid(values: luma.grid, width: luma.gridWidth, height: luma.gridHeight, t: t)
            // Recent best sharpness, forgotten over ~10 s so a plainer side doesn't read as blur.
            let decayed = best.map { $0.value * exp(-(t - $0.t) / 10) } ?? 0
            best = (max(decayed, luma.sharpness), t)
            let settled = trackingSince.map { t - $0 > 1 } ?? false
            if settled, let top = best?.value, top > 0 { sharpnessRatio = luma.sharpness / top }
        }
        let motion = CaptureWarnings.Motion(flowPxPerSecond: state.inFrame ? flowPxPerSecond : nil,
                                            gyroRadPerSecond: frame.info["gyro_rad_s"] as? Double,
                                            exposureSeconds: frame.info["exposure_s"] as? Double, imageWidth: width,
                                            sharpnessRatio: sharpnessRatio)
        state.blurry = motion.sharpness
        state.tooFast = warnings.motion(motion, at: t)
        frame.info["warning_moving_too_fast"] = state.tooFast
        if !calibratedRear { state.distance = nil }
        if !calibratedRear, let depth = frame.depth, let size = frame.depthSize {
            state.distance = Self.medianDepth(depth, width: size.0, height: size.1, box: box)
            if let distance = state.distance { frame.info["roi_distance_m"] = distance }
            let distanceWarning = warnings.distance(state.distance,     // always called: it keeps its own hold state
                minimumFocusMetres: frame.info["minimum_focus_distance_m"] as? Double, at: t)
            state.tooClose = distanceWarning && state.blurry
        }
    }

    // MARK: - Seed + tracker

    private func startTracker(_ box: CGRect, time: Double, keepLost: Bool) {
        let r = VNTrackObjectRequest(detectedObjectObservation: VNDetectedObjectObservation(boundingBox: HandheldCoordinates.nativeBoxToVision(box)))
        r.trackingLevel = .accurate
        request = r
        handler = VNSequenceRequestHandler()
        if !keepLost {
            clearDistanceAssociation(reason: "start_tracker")
            lostAt = nil
            trackingGap = nil
            lastSeen = time
            trackingSince = time
            lastCentre = nil
            best = nil
            grid = nil
            warnings.reset()
            state = State(roi: box, tracking: true)
        }
    }

    /// VNGenerateForegroundInstanceMaskRequest runs on the native image (.up). Its instance
    /// mask is a raster with top-left rows; use the tapped label's full pixel-edge bounds.
    private static func instanceBox(_ pb: CVPixelBuffer, at p: CGPoint) -> CGRect? {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cvPixelBuffer: pb, orientation: .up)
        guard (try? handler.perform([request])) != nil, let result = request.results?.first else { return nil }
        let mask = result.instanceMask
        CVPixelBufferLockBaseAddress(mask, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(mask) else { return nil }
        let w = CVPixelBufferGetWidth(mask), h = CVPixelBufferGetHeight(mask)
        let row = CVPixelBufferGetBytesPerRow(mask)
        let bytes = base.assumingMemoryBound(to: UInt8.self)
        let x = min(w - 1, max(0, Int(p.x * CGFloat(w))))
        let y = min(h - 1, max(0, Int(p.y * CGFloat(h))))
        let label = bytes[y * row + x]
        guard label != 0 else { return nil }
        var x0 = w, y0 = h, x1 = 0, y1 = 0
        for yy in 0..<h {
            for xx in 0..<w where bytes[yy * row + xx] == label {
                x0 = min(x0, xx); x1 = max(x1, xx + 1)
                y0 = min(y0, yy); y1 = max(y1, yy + 1)
            }
        }
        let box = CGRect(x: Double(x0) / Double(w), y: Double(y0) / Double(h),
                         width: Double(x1 - x0) / Double(w), height: Double(y1 - y0) / Double(h))
        return box.width * box.height < 0.6 ? box : nil
    }

    /// Approximate 10 cm square projected with the tapped depth and native RGB focal length.
    /// When depth/K is unavailable use 30 cm and a conservative field-of-view estimate.
    private static func fallbackBox(at p: CGPoint, frame: LabSeedFrame, useDepth: Bool = true) -> CGRect {
        let small = CGRect(x: max(0, p.x - 0.03), y: max(0, p.y - 0.03), width: 0.06, height: 0.06)
        let distance: Double
        if useDepth, let depth = frame.depth, let size = frame.depthSize {
            distance = medianDepth(depth, width: size.0, height: size.1, box: small) ?? 0.3
        } else { distance = 0.3 }
        let width = Double(CVPixelBufferGetWidth(frame.pixelBuffer))
        let height = Double(CVPixelBufferGetHeight(frame.pixelBuffer))
        let k = frame.info["K"] as? [Float]
        let ref = frame.info["K_ref"] as? [Int]
        let fx = k.flatMap { $0.count == 9 ? Double($0[0]) : nil } ?? width
        let referenceWidth = Double(ref?.first ?? Int(width))
        let sidePixels = min(height * 0.6, max(height * 0.08, 0.1 / max(distance, 0.05) * fx * width / referenceWidth))
        let bw = sidePixels / width, bh = sidePixels / height
        return CGRect(x: min(max(Double(p.x) - bw / 2, 0), 1 - bw),
                      y: min(max(Double(p.y) - bh / 2, 0), 1 - bh), width: bw, height: bh)
    }

    // MARK: - Measurements

    private struct Luma {
        var sharpness: Double
        var mean: Double
        var darkFraction: Double
        var brightFraction: Double
        var grid: [Float]
        var gridWidth: Int
        var gridHeight: Int
        /// Normal flow inside the box since `previous`, in grid cells.
        var flowCells: Double?
    }

    /// Laplacian variance inside the box (full resolution, subsampled to ~20k points) and a
    /// 16 px block-average grid of the whole frame; with the previous grid, the frame-difference
    /// normal flow Σ|It|·|∇I| / Σ|∇I|² over the box's cells. Luma plane of a bi-planar buffer.
    private static func luma(_ pb: CVPixelBuffer, box: CGRect, previous: Grid?) -> Luma? {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard CVPixelBufferGetPlaneCount(pb) >= 2, let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return nil }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let row = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let y = base.assumingMemoryBound(to: UInt8.self)
        let x0 = max(1, Int(box.minX * CGFloat(w))), x1 = min(w - 2, Int(box.maxX * CGFloat(w)))
        let y0 = max(1, Int(box.minY * CGFloat(h))), y1 = min(h - 2, Int(box.maxY * CGFloat(h)))
        guard x1 > x0 + 4, y1 > y0 + 4 else { return nil }

        let step = max(1, Int((Double((x1 - x0) * (y1 - y0)) / 20_000).squareRoot()))
        var sum = 0.0, sumSq = 0.0, n = 0.0
        var lumaSum = 0.0, dark = 0.0, bright = 0.0
        let bytes = FramePhotometry.tenBit(pb) ? 2 : 1
        func sample(_ offset: Int, _ x: Int) -> Int { Int(y[offset + x * bytes + bytes - 1]) }
        let fullRange = CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        var yy = y0
        while yy < y1 {
            let r = yy * row
            var xx = x0
            while xx < x1 {
                let lap = 4 * sample(r, xx) - sample(r, xx - 1) - sample(r, xx + 1) - sample(r - row, xx) - sample(r + row, xx)
                let v = Double(lap)
                sum += v
                sumSq += v * v
                n += 1
                let code = sample(r, xx)
                lumaSum += Double(code)
                if code <= (fullRange ? 5 : 20) { dark += 1 }
                if code >= (fullRange ? 250 : 231) { bright += 1 }
                xx += step
            }
            yy += step
        }
        let mean = sum / max(n, 1)
        let sharpness = sumSq / max(n, 1) - mean * mean

        let cell = Limits.cell
        let gw = w / cell, gh = h / cell
        guard gw > 2, gh > 2 else { return nil }
        var values = [Float](repeating: 0, count: gw * gh)
        for gy in 0..<gh {
            for gx in 0..<gw {
                var acc = 0
                for sy in stride(from: 2, to: cell, by: 4) {
                    let r = (gy * cell + sy) * row + gx * cell * bytes
                    for sx in stride(from: 2, to: cell, by: 4) { acc += sample(r, sx) }
                }
                values[gy * gw + gx] = Float(acc) / 16
            }
        }

        var flow: Double?
        if let previous, previous.width == gw, previous.height == gh {
            let cx0 = max(1, x0 / cell), cx1 = min(gw - 2, x1 / cell)
            let cy0 = max(1, y0 / cell), cy1 = min(gh - 2, y1 / cell)
            var num = 0.0, den = 0.0
            if cx1 > cx0 && cy1 > cy0 {
                for gy in cy0...cy1 {
                    for gx in cx0...cx1 {
                        let i = gy * gw + gx
                        let dx = Double(values[i + 1] - values[i - 1]) / 2
                        let dy = Double(values[i + gw] - values[i - gw]) / 2
                        let g2 = dx * dx + dy * dy
                        guard g2 > 4 else { continue }
                        num += abs(Double(values[i] - previous.values[i])) * g2.squareRoot()
                        den += g2
                    }
                }
            }
            if den > 0 { flow = num / den }
        }
        return Luma(sharpness: sharpness, mean: lumaSum / max(n, 1), darkFraction: dark / max(n, 1),
                    brightFraction: bright / max(n, 1), grid: values, gridWidth: gw, gridHeight: gh, flowCells: flow)
    }

    /// Median valid depth (m) inside the box; depth is registered to the RGB image, so the
    /// normalised box applies directly.
    private static func medianDepth(_ depth: Data, width: Int, height: Int, box: CGRect) -> Double? {
        let x0 = max(0, Int(box.minX * CGFloat(width))), x1 = min(width, Int(box.maxX * CGFloat(width)))
        let y0 = max(0, Int(box.minY * CGFloat(height))), y1 = min(height, Int(box.maxY * CGFloat(height)))
        guard x1 > x0, y1 > y0 else { return nil }
        let step = max(1, Int((Double((x1 - x0) * (y1 - y0)) / 4000).squareRoot()))
        var values: [Float] = []
        depth.withUnsafeBytes { raw in
            let f = raw.bindMemory(to: Float.self)
            guard f.count >= width * height else { return }
            var yy = y0
            while yy < y1 {
                var xx = x0
                while xx < x1 {
                    let v = f[yy * width + xx]
                    if v.isFinite && v > 0 { values.append(v) }
                    xx += step
                }
                yy += step
            }
        }
        guard values.count >= 10 else { return nil }
        values.sort()
        return Double(values[values.count / 2])
    }
}
