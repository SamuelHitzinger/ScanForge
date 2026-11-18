import Foundation

/// Sparse appearance constraints run independently of recording and local pose
/// tracking. No full-resolution camera buffer or image archive is retained.
final class CaptureObjectRevisits {
    struct Output {
        var graph: ObjectCoverageGraph.Snapshot?
        var metadata: [String: Any] = [:]
    }
    private struct Keyframe {
        let time: Double
        let features: SFRevisitFrame
    }
    private let queue = DispatchQueue(label: "scanforge.object-revisits", qos: .utility)
    private let gate = DispatchSemaphore(value: 1)
    private let lock = NSLock()
    private var stopped = false
    private var lastSubmitted = -Double.infinity
    private var skipped = 0
    private var graph = ObjectCoverageGraph()
    private var keys: [Keyframe] = []
    private var output = Output()
    private var maximumMS = 0.0
    private var busy = false

    var ready: Bool {
        lock.lock(); defer { lock.unlock() }
        return !stopped && !busy && (output.graph?.keyframeCount ?? 0) < 160
    }

    func current() -> Output { lock.lock(); defer { lock.unlock() }; return output }
    func stop() { lock.lock(); stopped = true; lock.unlock() }
    private var isStopped: Bool { lock.lock(); defer { lock.unlock() }; return stopped }

    func submit(_ visual: CoverageVisualInput, frame: RGBDRecordingWriter.Frame,
                mask exactMask: LiveSegmenter.Mask, tracking: ObjectVisualTracker.Result) {
        guard frame.depth != nil else { return }
        lock.lock()
        guard !stopped, (output.graph?.keyframeCount ?? 0) < 160,
              tracking.time - lastSubmitted >= 0.4 else { lock.unlock(); return }
        guard gate.wait(timeout: .now()) == .success else { skipped += 1; lock.unlock(); return }
        lastSubmitted = tracking.time
        busy = true
        lock.unlock()
        queue.async { [self] in
            defer { lock.lock(); busy = false; lock.unlock(); gate.signal() }
            guard !isStopped, keys.count < 160 else { return }
            let began = HostClock.now()
            guard let image = visual.calibrated(frame, mask: exactMask, requiresMotion: false),
                  let mask = image.mask, image.depth.hasCoverageDepth else { return }
            let gray = Data(image.image.pixels.map { UInt8(max(0, min(255, $0.rounded()))) })
            let k = image.camera
            let intrinsics = [k.fx, k.skew, k.cx, 0, k.fy, k.cy, 0, 0, 1].map(NSNumber.init(value:))
            guard let detected = SFRevisitFeatures.detect2D(gray: gray, mask: Data(mask.map { $0 ? 1 : 0 }),
                width: image.image.width, height: image.image.height, rgbIntrinsics: intrinsics) else { return }
            let pixels = detected.pixels.map(\.doubleValue)
            var axial = [Float](); axial.reserveCapacity(detected.featureCount)
            for i in stride(from: 0, to: pixels.count, by: 2) {
                axial.append(Float(image.depth.axial(at: SIMD2(pixels[i], pixels[i + 1])) ?? .nan))
            }
            guard !isStopped,
                  let features = SFRevisitFeatures.withDepths(detected, axialDepths: axial.withUnsafeBytes { Data($0) }),
                  features.featureCount >= 12 else { return }
            var best: (Keyframe, SFRevisitMatch)?
            for key in keys where tracking.time - key.time >= 2 {
                guard !isStopped else { return }
                guard let match = SFRevisitFeatures.match(source: key.features, target: features) else { continue }
                if best == nil || match.inliers > best!.1.inliers
                    || (match.inliers == best!.1.inliers && match.medianReprojectionPixels < best!.1.medianReprojectionPixels) {
                    best = (key, match)
                }
            }
            let centroid = features.centroid.map(\.doubleValue)
            guard centroid.count == 3 else { return }
            var loop: ObjectCoverageGraph.VerifiedLoop?
            if let (key, match) = best, let relative = Self.pose(match.targetFromSource) {
                let a = match.sourceInlierCentroid.map(\.doubleValue)
                if a.count == 3 { loop = .init(sourceTime: key.time, relative: relative, anchor: SIMD3(a[0], a[1], a[2])) }
            }
            guard let snapshot = graph.append(time: tracking.time, rawPose: tracking.objectToCamera,
                anchor: SIMD3(centroid[0], centroid[1], centroid[2]), verifiedLoop: loop) else { return }
            keys.append(Keyframe(time: tracking.time, features: features))
            maximumMS = max(maximumMS, (HostClock.now() - began) * 1000)
            lock.lock(); defer { lock.unlock() }
            guard !stopped else { return }
            var metadata: [String: Any] = ["keyframes": keys.count, "maximum_keyframes": 160,
                "capacity_reached": keys.count >= 160, "revision": snapshot.revision,
                "accepted_loops": snapshot.acceptedLoops, "rejected_loops": snapshot.rejectedLoops,
                "descriptor": "masked_SIFT_500_OpenCV_4.12.0", "source_rgb_time": tracking.time,
                "image_width": image.image.width, "image_height": image.image.height,
                "maximum_worker_ms": maximumMS, "skipped_busy": skipped,
                "scope": "object_frame_measured_patch_pose_graph"]
            if let (key, match) = best {
                metadata["candidate_source_time"] = key.time
                metadata["candidate_inliers"] = match.inliers
                metadata["candidate_reprojection_px"] = match.medianReprojectionPixels
                metadata["candidate_depth_mm"] = match.medianDepthMillimeters
            }
            output = Output(graph: snapshot, metadata: metadata)
        }
    }

    private static func pose(_ values: [NSNumber]) -> RGBDWindowOptimizer.Pose? {
        let m = values.map(\.doubleValue)
        guard m.count == 16, m.allSatisfy(\.isFinite), abs(m[12]) + abs(m[13]) + abs(m[14]) < 1e-9,
              abs(m[15] - 1) < 1e-9 else { return nil }
        let pose = RGBDWindowOptimizer.Pose(rotation: [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]],
            translation: SIMD3(m[3], m[7], m[11]))
        return pose.valid ? pose : nil
    }
}
