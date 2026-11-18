import CoreGraphics
import Foundation
import simd

/// Serial worker-owned tracker. World registration is against the surviving map. A loss
/// keeps that map and can only recover by re-registering near the last trusted view.
final class SurfaceCoverageTracker {
    enum Mode: String { case world, object }

    private static let minimumSamples = 90
    private static let maximumMatchSamples = 1_600
    private static let minimumInlierRatio: Float = 0.30
    private static let minimumRegionalEigenRatio: Float = 0.006
    private static let maximumResidualM: Float = 0.006
    private static let correspondenceRadiusM: Float = 0.03
    private static let maximumGapS = 0.55
    private static let recoveryFrames = 2
    private static let maximumGyroErrorS = 0.02
    private static let maximumCorrectionRad: Float = 0.0524

    private struct Statistics {
        var count = 0
        var tested = 0
        var occupied = 0
        var residualM: Float?
        var eigenRatio: Float?
        var regionalEigenRatio: Float?
        var ratio: Float { Float(count) / Float(max(1, tested)) }

        var supported: Bool {
            count >= SurfaceCoverageTracker.minimumSamples && ratio >= SurfaceCoverageTracker.minimumInlierRatio && occupied >= 4
        }
        var constrained: Bool {
            (eigenRatio ?? 0) >= SurfaceCoveragePolicy.minimumTranslationEigenRatio
                && (regionalEigenRatio ?? 0) >= SurfaceCoverageTracker.minimumRegionalEigenRatio
        }
    }

    private struct Registration {
        var pose: CoveragePose?
        var reason: String
        var stats: Statistics
    }

    private struct FitSystem {
        var normal = [Double](repeating: 0, count: 36)
        var rhs = [Double](repeating: 0, count: 6)
        var cells = [Int](repeating: 0, count: 12)
        var normalByCell = [SIMD3<Double>](repeating: .zero, count: 12)
        var count = 0
        var error: Double = 0

        mutating func add(point: SIMD3<Float>, normal n: SIMD3<Float>, residual: Float, cell: Int) {
            let a = simd_cross(point, n)
            let j = SIMD8<Double>(Double(a.x), Double(a.y), Double(a.z), Double(n.x), Double(n.y), Double(n.z), 0, 0)
            let r = Double(residual)
            let weight = min(1, 0.005 / max(abs(r), 1e-9))
            for row in 0..<6 {
                let weighted = j[row] * weight
                rhs[row] -= weighted * r
                for col in 0...row { normal[row * 6 + col] += weighted * j[col] }
            }
            cells[cell] += 1
            normalByCell[cell] += SIMD3(j[3], j[4], j[5])
            count += 1
            error += r * r
        }

        func statistics(tested: Int) -> Statistics {
            let h = normal
            // Noisy local depth normals can give a flat wall an apparently full-rank
            // matrix. Require consistent translation support at image-region scale too.
            var diagonal = SIMD3<Double>.zero, offDiagonal = SIMD3<Double>.zero
            for i in cells.indices where cells[i] >= 6 {
                let n = normalByCell[i] / sqrt(Double(cells[i]))
                diagonal += n * n
                offDiagonal += SIMD3(n.x * n.y, n.x * n.z, n.y * n.z)
            }
            let regional = SurfaceCoveragePolicy.eigenRatio(xx: diagonal.x, xy: offDiagonal.x, yy: diagonal.y,
                xz: offDiagonal.y, yz: offDiagonal.z, zz: diagonal.z)
            return Statistics(count: count, tested: tested, occupied: cells.filter { $0 >= 6 }.count,
                residualM: count > 0 ? Float(sqrt(error / Double(count))) : nil,
                eigenRatio: SurfaceCoveragePolicy.eigenRatio(xx: h[21], xy: h[27], yy: h[28], xz: h[33], yz: h[34], zz: h[35]),
                regionalEigenRatio: regional)
        }

        /// The 3 × 3 translation block was checked without the gyro prior. The prior
        /// only regularises rotation in the joint point-to-plane refinement.
        func increment() -> (SIMD3<Float>, SIMD3<Float>)? {
            var h = normal
            for i in 0..<3 { h[7 * i] += Double(count) * 0.35 }
            var l = [Double](repeating: 0, count: 36)
            var y = rhs
            for row in 0..<6 {
                for col in 0...row {
                    var value = h[6 * row + col]
                    for k in 0..<col { value -= l[6 * row + k] * l[6 * col + k] }
                    if row == col {
                        guard value.isFinite, value > 1e-9 else { return nil }
                        l[7 * row] = sqrt(value)
                    } else {
                        l[6 * row + col] = value / l[7 * col]
                        y[row] -= l[6 * row + col] * y[col]
                    }
                }
                y[row] /= l[7 * row]
            }
            for row in stride(from: 5, through: 0, by: -1) {
                for k in (row + 1)..<6 { y[row] -= l[6 * k + row] * y[k] }
                y[row] /= l[7 * row]
            }
            guard y.allSatisfy({ $0.isFinite }) else { return nil }
            return (SIMD3(Float(y[0]), Float(y[1]), Float(y[2])), SIMD3(Float(y[3]), Float(y[4]), Float(y[5])))
        }
    }

    let mode: Mode
    private let visualTracking: Bool
    private var model: SurfaceCoverageGeometry
    private var lastAttempt: Double?
    private var lastTrusted: (time: Double, pose: CoveragePose)?
    private var velocity = SIMD3<Float>.zero
    private var recovering = false
    private var lastRecovery: CoveragePose?
    private var recoveryStreak = 0
    private var objectContinuityLost = false
    private var framesProcessed = 0
    private var framesTracked = 0
    private var states: [String: Int] = [:]
    private var directionPrompt: (time: Double, text: String)?

    init(mode: Mode, focusDistanceM: Double? = nil, visualTracking: Bool = false) {
        self.mode = mode
        self.visualTracking = visualTracking
        model = SurfaceCoverageGeometry(voxelM: mode == .object ? 0.01 : SurfaceCoveragePolicy.voxelSize(focusDistanceM: focusDistanceM),
            indexTracking: mode == .world && !visualTracking, conservativeObject: mode == .object)
    }

    var manifest: [String: Any] {
        var result: [String: Any] = ["version": visualTracking ? 2 : 1, "mode": mode.rawValue, "validation": "experimental",
         "voxel_m": model.voxelM, "max_voxels": mode == .object ? 30_000 : SurfaceCoveragePolicy.capacity,
         "voxels": model.count, "capacity_omissions": model.capacityOmissions,
         "frames_processed": framesProcessed, "frames_tracked": framesTracked,
         "frames_with_quality": model.framesWithQuality, "states": states,
         "tracked_share": framesProcessed > 0 ? Double(framesTracked) / Double(framesProcessed) : 0,
         "seen_voxel_counts": Self.labelledCounts(model.counts), "seen_voxel_shares": model.allShares,
         "target_voxel_counts": Self.labelledCounts(model.targetCounts), "target_seen_voxel_shares": model.seenShares,
         "target_basis": mode == .world ? "tracked_rgb_roi_near_measured_depth" : "paired_object_mask",
         "unknown_unseen_extent": true,
         "thresholds": ["min_angle_deg": SurfaceCoveragePolicy.minAngleDegrees,
                        "min_baseline_m": SurfaceCoveragePolicy.minBaselineM,
                        "max_incidence_deg": SurfaceCoveragePolicy.maxIncidenceDegrees,
                        "max_motion_blur_px_1920": SurfaceCoveragePolicy.maxMotionBlurPX,
                        "max_depth_m": SurfaceCoveragePolicy.maxDepthM,
                        "minimum_inliers": Self.minimumSamples, "minimum_inlier_ratio": Self.minimumInlierRatio,
                        "minimum_translation_eigen_ratio": SurfaceCoveragePolicy.minimumTranslationEigenRatio, "maximum_rms_m": Self.maximumResidualM,
                        "minimum_regional_translation_eigen_ratio": Self.minimumRegionalEigenRatio,
                        "maximum_gap_s": Self.maximumGapS, "maximum_rgb_depth_delta_s": SurfaceCoverageDepth.pairingToleranceS,
                        "max_registration_samples": Self.maximumMatchSamples, "recovery_frames": Self.recoveryFrames] as [String: Any]]
        result["max_surface_layers_per_cell"] = 4
        result["ambiguous_surface_samples"] = model.ambiguousSamples
        if mode == .object {
            result["surface_association"] = "bounded_tangent_normal_layers_with_ambiguity_rejection"
            result["tangent_limit_m"] = 0.013
            result["normal_offset_limit_m"] = 0.004
            result["normal_match_limit_deg"] = 25
            result["view_angle_margin_deg"] = 8
            result["incidence_margin_deg"] = 10
            result["margin_validation"] = "fixed_replay_hypotheses_not_calibrated_pose_confidence"
        }
        if visualTracking {
            result["pose_source"] = mode == .world ? "gyro_visual_metric_landmarks" : "object_visual_depth_window"
            result["thresholds"] = ["min_angle_deg": SurfaceCoveragePolicy.minAngleDegrees,
                "min_baseline_m": SurfaceCoveragePolicy.minBaselineM,
                "max_incidence_deg": SurfaceCoveragePolicy.maxIncidenceDegrees,
                "max_motion_blur_px_1920": SurfaceCoveragePolicy.maxMotionBlurPX,
                "max_depth_m": mode == .object ? 0.6 : SurfaceCoveragePolicy.maxDepthM,
                "max_pose_anchor_depth_m": mode == .object ? 0.6 : StationaryVisualTracker.maxPoseDepthM,
                "maximum_rgb_depth_delta_s": SurfaceCoverageDepth.pairingToleranceS,
                "minimum_visual_inliers": mode == .object ? 12 : 16,
                "maximum_visual_reprojection_px": mode == .object ? 3.5 : 2.6] as [String: Any]
        }
        return result
    }

    /// Visual tracking owns the connected coordinate frame. Geometry can disappear
    /// temporarily while mapped RGB landmarks still constrain the camera pose.
    func processVisual(_ frame: RGBDRecordingWriter.Frame, tracking: StationaryVisualTracker.Result?,
                       sharpRangeM: ClosedRange<Double>?, allowsObservation: Bool, roi: CGRect?) -> SurfaceCoverageSnapshot {
        framesProcessed += 1
        guard let time = frame.rgbTime, time.isFinite else { return fail("no_rgb_timestamp", frame: frame, time: nil) }
        guard lastAttempt.map({ time > $0 }) ?? true else { return fail("nonmonotonic_timestamp", frame: frame, time: time) }
        lastAttempt = time
        guard let tracking else { return fail("visual_tracking_unavailable", frame: frame, time: time) }
        let r = tracking.pose.rotation
        let mapToCamera = simd_float3x3(columns: (
            SIMD3(Float(r[0]), Float(r[3]), Float(r[6])),
            SIMD3(Float(r[1]), Float(r[4]), Float(r[7])),
            SIMD3(Float(r[2]), Float(r[5]), Float(r[8]))))
        let cameraToMap = mapToCamera.transpose
        let t = tracking.pose.translation
        let pose = CoveragePose(rotation: cameraToMap, centre: -(cameraToMap * SIMD3(Float(t.x), Float(t.y), Float(t.z))))
        lastTrusted = (time, pose)
        recovering = false
        framesTracked += 1
        let cloud = tracking.geometryAvailable ? SurfaceCoverageDepth(frame, roi: roi, objectMask: nil) : nil
        var reason = "depth_unavailable"
        if let cloud, !cloud.samples.isEmpty {
            let sharp = sharpRangeM.flatMap { range -> ClosedRange<Float>? in
                guard range.lowerBound.isFinite, range.upperBound.isFinite,
                      range.lowerBound >= 0, range.upperBound > range.lowerBound,
                      range.lowerBound < Double(SurfaceCoveragePolicy.maxDepthM) else { return nil }
                return Float(range.lowerBound)...Float(min(range.upperBound, Double(SurfaceCoveragePolicy.maxDepthM)))
            }
            let before = model.framesWithQuality
            model.integrate(cloud.samples, pose: pose, sharp: allowsObservation ? sharp : nil)
            reason = !allowsObservation ? "motion_or_blur_unqualified"
                : sharp == nil ? "sharp_range_unavailable"
                : model.framesWithQuality == before ? "no_qualified_surface" : "qualified"
        }
        var value = result(frame: frame, time: time, pose: pose, state: "tracking", stats: nil,
                           observationReason: reason, cloud: cloud)
        if var live = value.frameMetadata["live_pose"] as? [String: Any] {
            live["source"] = "gyro_visual_metric_landmarks"
            live["tracking_mode"] = tracking.mode.rawValue
            value.frameMetadata["live_pose"] = live
        }
        value.frameMetadata["visual_inliers"] = tracking.inliers
        value.frameMetadata["geometry_available"] = cloud?.samples.isEmpty == false
        value.frameMetadata["visual_reprojection_px"] = tracking.reprojectionPX
        value.frameMetadata["visual_depth_residual_m"] = tracking.depthResidualM
        value.frameMetadata["visual_revisited_time"] = tracking.revisitedTime
        if reason == "depth_unavailable" { value.prompt = "Camera tracked. Waiting for surface depth." }
        return value
    }

    /// The object solver retains its first-frame gauge through short measurement
    /// losses. It never substitutes phone motion or starts a new map on recovery.
    func processObjectVisual(_ frame: RGBDRecordingWriter.Frame, tracking: ObjectVisualTracker.Result?,
                             mask: LiveSegmenter.Mask?, sharpRangeM: ClosedRange<Double>?,
                             allowsObservation: Bool) -> SurfaceCoverageSnapshot {
        framesProcessed += 1
        guard let time = frame.rgbTime, time.isFinite else { return fail("no_rgb_timestamp", frame: frame, time: nil) }
        guard lastAttempt.map({ time > $0 }) ?? true else { return fail("nonmonotonic_timestamp", frame: frame, time: time) }
        lastAttempt = time
        guard let tracking, abs(tracking.time - time) <= 1e-6,
              let mask, abs(mask.time - time) <= 1e-6 else {
            return fail("object_pose_or_mask_unavailable", frame: frame, time: time)
        }
        let r = tracking.objectToCamera.rotation
        let objectToCamera = simd_float3x3(columns: (
            SIMD3(Float(r[0]), Float(r[3]), Float(r[6])),
            SIMD3(Float(r[1]), Float(r[4]), Float(r[7])),
            SIMD3(Float(r[2]), Float(r[5]), Float(r[8]))))
        let cameraToObject = objectToCamera.transpose
        let t = tracking.objectToCamera.translation
        let pose = CoveragePose(rotation: cameraToObject,
            centre: -(cameraToObject * SIMD3(Float(t.x), Float(t.y), Float(t.z))))
        lastTrusted = (time, pose)
        recovering = false
        framesTracked += 1
        let cloud = SurfaceCoverageDepth(frame, roi: nil, objectMask: mask)
        var reason = "depth_unavailable"
        if let cloud, !cloud.samples.isEmpty {
            let sharp = sharpRangeM.flatMap { range -> ClosedRange<Float>? in
                guard range.lowerBound.isFinite, range.upperBound.isFinite,
                      range.lowerBound >= 0, range.upperBound > range.lowerBound,
                      range.lowerBound < 0.6 else { return nil }
                return Float(range.lowerBound)...Float(min(range.upperBound, 0.6))
            }
            let before = model.framesWithQuality
            model.integrate(cloud.samples, pose: pose, sharp: allowsObservation ? sharp : nil)
            reason = !allowsObservation ? "motion_or_blur_unqualified"
                : sharp == nil ? "sharp_range_unavailable"
                : model.framesWithQuality == before ? "no_qualified_surface" : "qualified"
        }
        var value = result(frame: frame, time: time, pose: pose, state: "tracking", stats: nil,
                           observationReason: reason, cloud: cloud)
        value.frameMetadata["visual_inliers"] = tracking.featureInliers
        value.frameMetadata["visual_candidates"] = tracking.featureCandidates
        value.frameMetadata["visual_reprojection_px"] = tracking.medianPixelResidual
        value.frameMetadata["visual_depth_observations"] = tracking.depthObservations
        value.frameMetadata["visual_patch_inliers"] = tracking.directPatchInliers
        value.frameMetadata["object_initialized"] = tracking.initialized
        value.frameMetadata["mask_time"] = mask.time
        if reason == "depth_unavailable" { value.prompt = "Object tracked. Waiting for surface depth." }
        return value
    }

    /// `objectPose` must be an independently checked pose in the same object frame for
    /// this recording. Missing object pose/mask is an explicit pause, with no world fallback.
    func process(_ frame: RGBDRecordingWriter.Frame, sharpRangeM: ClosedRange<Double>?, allowsObservation: Bool,
                 roi: CGRect?, objectPose: simd_float4x4? = nil, objectMask: LiveSegmenter.Mask? = nil) -> SurfaceCoverageSnapshot {
        framesProcessed += 1
        let time = frame.rgbTime.flatMap { $0.isFinite ? $0 : nil }
        guard let time else { return fail("no_rgb_timestamp", frame: frame, time: nil) }
        if let lastAttempt, time <= lastAttempt { return fail("nonmonotonic_timestamp", frame: frame, time: time) }
        let hasGap = lastAttempt.map { time - $0 > Self.maximumGapS } == true
        lastAttempt = time
        if hasGap, lastTrusted != nil { return fail("timestamp_gap", frame: frame, time: time) }
        if mode == .object, (objectContinuityLost || objectPose == nil || objectMask == nil) {
            return fail("object_pose_or_mask_unavailable", frame: frame, time: time)
        }
        guard let cloud = SurfaceCoverageDepth(frame, roi: roi, objectMask: mode == .object ? objectMask : nil) else {
            return fail("paired_calibrated_depth_unavailable", frame: frame, time: time)
        }
        let minimum = mode == .world ? Self.minimumSamples : 40
        guard cloud.samples.count >= minimum else { return fail("insufficient_depth", frame: frame, time: time) }

        let pose: CoveragePose
        var statistics: Statistics?
        if mode == .world {
            guard let rotation = Self.gyroRotation(frame.info) else {
                return fail("attitude_unavailable", frame: frame, time: time)
            }
            let fit = register(cloud, gyro: rotation, at: time)
            statistics = fit.stats
            guard let accepted = fit.pose else { return fail(fit.reason, frame: frame, time: time, stats: statistics) }
            if recovering, !confirmRecovery(accepted) {
                return result(frame: frame, time: time, pose: nil, state: "confirming_recovery", stats: statistics,
                              observationReason: "tracking_unavailable", cloud: nil)
            }
            pose = accepted
        } else {
            guard let objectPose, let accepted = CoveragePose(objectPose), plausibleObjectPose(accepted) else {
                return fail("unusable_object_pose", frame: frame, time: time)
            }
            pose = accepted
        }

        if let previous = lastTrusted, !recovering {
            let dt = Float(time - previous.time)
            velocity = dt > 0 ? velocity * 0.5 + (pose.centre - previous.pose.centre) * (0.5 / dt) : .zero
        }
        recovering = false
        recoveryStreak = 0
        lastRecovery = nil
        lastTrusted = (time, pose)
        framesTracked += 1

        let sharp = sharpRangeM.flatMap { range -> ClosedRange<Float>? in
            guard range.lowerBound.isFinite, range.upperBound.isFinite,
                  range.lowerBound >= 0, range.upperBound > range.lowerBound,
                  range.lowerBound < Double(SurfaceCoveragePolicy.maxDepthM) else { return nil }
            return Float(range.lowerBound)...Float(min(range.upperBound, Double(SurfaceCoveragePolicy.maxDepthM)))
        }
        let before = model.framesWithQuality
        model.integrate(cloud.samples, pose: pose, sharp: allowsObservation ? sharp : nil)
        let observationReason = !allowsObservation ? "motion_or_blur_unqualified"
            : sharp == nil ? "sharp_range_unavailable"
            : model.framesWithQuality == before ? "no_qualified_surface" : "qualified"
        return result(frame: frame, time: time, pose: pose, state: "tracking", stats: statistics,
                      observationReason: observationReason, cloud: cloud)
    }

    private func plausibleObjectPose(_ pose: CoveragePose) -> Bool {
        guard let lastTrusted else { return true }
        return simd_length(pose.centre - lastTrusted.pose.centre) < 0.08
            && Self.angle(pose.rotation * lastTrusted.pose.rotation.transpose) < 0.4
    }

    private func fail(_ reason: String, frame: RGBDRecordingWriter.Frame, time: Double?, stats: Statistics? = nil) -> SurfaceCoverageSnapshot {
        recovering = lastTrusted != nil
        if mode == .object, recovering { objectContinuityLost = true }
        velocity = .zero
        lastRecovery = nil
        recoveryStreak = 0
        return result(frame: frame, time: time, pose: nil, state: reason, stats: stats,
                      observationReason: "tracking_unavailable", cloud: nil)
    }

    private func confirmRecovery(_ pose: CoveragePose) -> Bool {
        if let lastRecovery, simd_length(pose.centre - lastRecovery.centre) < 0.035,
           Self.angle(pose.rotation * lastRecovery.rotation.transpose) < 0.25 {
            recoveryStreak += 1
        } else {
            recoveryStreak = 1
        }
        lastRecovery = pose
        return recoveryStreak >= Self.recoveryFrames
    }

    private func result(frame: RGBDRecordingWriter.Frame, time: Double?, pose: CoveragePose?, state: String,
                        stats: Statistics?, observationReason: String, cloud: SurfaceCoverageDepth?) -> SurfaceCoverageSnapshot {
        states[state, default: 0] += 1
        var snapshot = SurfaceCoverageSnapshot(time: time, tracking: pose != nil)
        snapshot.pose = pose ?? lastTrusted?.pose
        snapshot.points = model.overview()
        snapshot.seenShares = mode == .world ? model.allShares : model.seenShares
        if let pose, let cloud {
            snapshot.tint = model.tint(cloud.samples, pose: pose)
            snapshot.gridSize = cloud.gridSize
            snapshot.imageSize = cloud.imageSize
        }
        snapshot.prompt = prompt(state: state, observation: observationReason, snapshot: snapshot)

        if let time {
            var row: [String: Any] = ["rgb_time": time, "state": state,
                "geometry_available": cloud?.samples.isEmpty == false,
                "observation_eligible": observationReason == "qualified", "observation_reason": observationReason]
            if let t = frame.depthTime, t.isFinite { row["depth_time"] = t }
            var reportedPose: [String: Any] = ["timestamp": time, "coordinate_frame": mode.rawValue, "component_id": 0,
                "source": mode == .world ? (visualTracking ? "gyro_visual_metric_landmarks" : "gyro_depth_frame_to_model") : (visualTracking ? "object_visual_depth_window" : "external_object_tracking"),
                "validation": "experimental", "tracking": pose != nil]
            if let pose { reportedPose["camera_to_map"] = pose.rowMajor }
            row["live_pose"] = reportedPose
            if let stats {
                row["icp_inliers"] = stats.count
                row["icp_inlier_ratio"] = stats.ratio
                row["icp_support_cells"] = stats.occupied
                if let v = stats.residualM { row["icp_residual_m"] = v }
                if let v = stats.eigenRatio { row["icp_translation_eigen_ratio"] = v }
                if let v = stats.regionalEigenRatio { row["icp_regional_translation_eigen_ratio"] = v }
            }
            snapshot.frameMetadata = row
        }
        return snapshot
    }

    private func prompt(state: String, observation: String, snapshot: SurfaceCoverageSnapshot) -> String {
        switch state {
        case "tracking":
            if observation == "motion_or_blur_unqualified" { return "Move slowly and hold a clear view" }
            if observation == "sharp_range_unavailable" { return "Coverage needs a locked focus distance" }
            if mode == .object { return "Turn the object slowly to show another side" }
            if let time = snapshot.time, let pose = snapshot.pose {
                if let directionPrompt, time - directionPrompt.time < 1.5 { return directionPrompt.text }
                let text = Self.weakSide(snapshot.points, pose: pose) ?? "Show another side or change height"
                directionPrompt = (time, text)
                return text
            }
            return "Show another side or change height"
        case "poor_geometry", "insufficient_depth": return "Coverage paused. Show more of the object and nearby surfaces."
        case "confirming_recovery": return "Hold this view to resume coverage"
        case "paired_calibrated_depth_unavailable", "attitude_unavailable": return "Coverage paused. Waiting for paired depth and motion."
        case "object_pose_or_mask_unavailable", "unusable_object_pose": return "Coverage paused. Object tracking is uncertain."
        default: return "Coverage paused. Return to the last tracked view."
        }
    }

    /// Use only measured target-area points. Screen directions follow the clockwise
    /// portrait transform of the native rear sensor, with no estimate for hidden backs.
    private static func weakSide(_ points: [SurfaceCoverageSnapshot.Point], pose: CoveragePose) -> String? {
        let target = points.filter { $0.target }
        guard target.count >= 40 else { return nil }
        let centre = target.reduce(SIMD3<Float>.zero) { $0 + $1.position } / Float(target.count)
        var counts = [Int](repeating: 0, count: 4)
        var weakness = [Float](repeating: 0, count: 4)
        for p in target {
            let q = pose.rotation.transpose * (p.position - centre)
            let u = -q.y, v = q.x
            guard max(abs(u), abs(v)) >= 0.01 else { continue }
            let direction = abs(u) > abs(v) ? (u < 0 ? 0 : 1) : (v < 0 ? 2 : 3)
            counts[direction] += 1
            switch p.state {
            case .red, .unknown: weakness[direction] += 1
            case .yellow: weakness[direction] += 0.45
            case .green: break
            }
        }
        let ratios = counts.indices.map { counts[$0] >= 10 ? weakness[$0] / Float(counts[$0]) : 0 }
        let order = ratios.indices.sorted { ratios[$0] > ratios[$1] }
        let best = order[0]
        guard ratios[best] >= 0.5, ratios[best] - ratios[order[1]] >= 0.15 else { return nil }
        return ["Go around to the left", "Go around to the right", "Show the top", "Go lower"][best]
    }

    private func register(_ cloud: SurfaceCoverageDepth, gyro: simd_float3x3, at time: Double) -> Registration {
        let samples = cloud.samples
        let strideSize = max(1, (samples.count + Self.maximumMatchSamples - 1) / Self.maximumMatchSamples)
        let inputs = stride(from: 0, to: samples.count, by: strideSize).map { samples[$0] }
        if model.isEmpty {
            var seed = FitSystem()
            for s in inputs {
                seed.add(point: s.point, normal: s.normal, residual: 0, cell: Self.cell(s, grid: cloud.gridSize))
            }
            var stats = seed.statistics(tested: inputs.count)
            stats.residualM = nil
            let pose = stats.supported && stats.constrained ? CoveragePose(rotation: gyro, centre: .zero) : nil
            return Registration(pose: pose, reason: "poor_geometry", stats: stats)
        }

        guard let previous = lastTrusted else { return Registration(pose: nil, reason: "tracking_unavailable", stats: Statistics()) }
        let dt = Float(min(0.25, time - previous.time))
        if recovering, Self.angle(gyro * previous.pose.rotation.transpose) > 0.44 {
            return Registration(pose: nil, reason: "return_to_last_view", stats: Statistics())
        }
        var prediction = recovering ? SIMD3<Float>.zero : velocity * dt
        let length = simd_length(prediction)
        if length > 0.07 { prediction *= 0.07 / length }
        var current = CoveragePose(rotation: gyro, centre: previous.pose.centre + prediction)
        var stats = Statistics()
        for iteration in 0...4 {
            let final = iteration == 4
            let cutoff: Float = final ? 0.014 : 0.025
            var system = FitSystem()
            for sample in inputs {
                let relative = current.rotation * sample.point
                let p = relative + current.centre
                let n = current.rotation * sample.normal
                guard let (target, normal) = model.nearest(to: p, normal: n, within: Self.correspondenceRadiusM) else { continue }
                let residual = simd_dot(p - target, normal)
                guard abs(residual) < cutoff else { continue }
                system.add(point: relative, normal: normal, residual: residual, cell: Self.cell(sample, grid: cloud.gridSize))
            }
            stats = system.statistics(tested: inputs.count)
            guard stats.supported else { return Registration(pose: nil, reason: "insufficient_icp_support", stats: stats) }
            guard stats.constrained else { return Registration(pose: nil, reason: "poor_geometry", stats: stats) }
            if final { break }
            guard let (w, t) = system.increment(), simd_length(t) < 0.04 else {
                return Registration(pose: nil, reason: "unstable_icp", stats: stats)
            }
            let rotation = simd_length(w)
            guard rotation < Self.maximumCorrectionRad else { return Registration(pose: nil, reason: "unstable_icp", stats: stats) }
            let correction = rotation > 1e-7 ? simd_float3x3(simd_quatf(angle: rotation, axis: w / rotation)) : matrix_identity_float3x3
            current = CoveragePose(rotation: correction * current.rotation, centre: current.centre + t)
        }

        let motionLimit: Float = recovering ? 0.045 : min(0.11, 0.04 + dt * 0.55)
        let residualLimit: Float = recovering ? 0.0045 : Self.maximumResidualM
        guard (stats.residualM ?? .infinity) <= residualLimit,
              !recovering || stats.ratio >= 0.40,
              simd_length(current.centre - previous.pose.centre) <= motionLimit,
              Self.angle(current.rotation * gyro.transpose) <= Self.maximumCorrectionRad else {
            return Registration(pose: nil, reason: "icp_quality_rejected", stats: stats)
        }
        return Registration(pose: current, reason: "tracking", stats: stats)
    }

    private static func labelledCounts(_ counts: [Int]) -> [String: Int] {
        Dictionary(uniqueKeysWithValues: SurfaceCoverageState.allCases.map { ($0.key, counts[$0.rawValue]) })
    }

    private static func cell(_ sample: CoverageDepthSample, grid: SIMD2<Int>) -> Int {
        sample.gridX * 4 / grid.x + 4 * (sample.gridY * 3 / grid.y)
    }

    private static func angle(_ rotation: simd_float3x3) -> Float {
        acos(max(-1, min(1, (rotation[0][0] + rotation[1][1] + rotation[2][2] - 1) * 0.5)))
    }

    private static func gyroRotation(_ info: [String: Any]) -> simd_float3x3? {
        guard let q = CalibratedDistance.numbers(info["attitude"]), q.count == 4,
              let error = info["motion_association_error_s"] as? Double, abs(error) <= maximumGyroErrorS else { return nil }
        let v = SIMD4<Float>(Float(q[0]), Float(q[1]), Float(q[2]), Float(q[3]))
        let squared = simd_length_squared(v)
        guard squared.isFinite, squared > 1e-6 else { return nil }
        let deviceToReference = simd_float3x3(simd_quatf(vector: v / sqrt(squared)))
        // Verified rear sensor axes, server/scanforge_server/handheld/recon/attitude.py.
        let cameraFromDevice = simd_float3x3(columns: (SIMD3(0, -1, 0), SIMD3(-1, 0, 0), SIMD3(0, 0, -1)))
        return deviceToReference * cameraFromDevice.transpose
    }
}
