import Foundation
import simd

/// Meshing never runs on the recorder or pose worker. At most one depth packet is
/// in flight; raw retained keyframes allow corrected poses to replace old geometry.
final class CaptureSurfaceMesh {
    struct Output {
        var mesh = SurfaceTriangleMesh()
        var time: Double?
        var metadata: [String: Any] = [:]
    }
    private struct Keyframe {
        let frame: RGBDRecordingWriter.Frame
        let mask: LiveSegmenter.Mask?
        var pose: CoveragePose
        var rawObjectPose: RGBDWindowOptimizer.Pose?
        let sharp: ClosedRange<Double>?
        let qualified: Bool
    }
    private let queue = DispatchQueue(label: "scanforge.surface-mesh", qos: .utility)
    private let gate = DispatchSemaphore(value: 1)
    private let lock = NSLock()
    private var configuration: SurfaceMeshFusion.Configuration
    private let object: Bool
    private var fusion: SurfaceMeshFusion
    private var frames: [Keyframe] = []
    private var output = Output()
    private var pendingCorrections: [Double: CoveragePose] = [:]
    private var stopped = false
    private var submittedTime = -Double.infinity
    private var lastRebuildTime = -Double.infinity
    private var needsRebuild = false
    private var skipped = 0
    private var rebuilds = 0
    private var maximumMS = 0.0
    private var retainedBytes = 0
    private let maximumRetainedBytes: Int
    private let maximumFrames: Int
    private var publication = 0
    private var pendingGraph: ObjectCoverageGraph.Snapshot?
    private var graph: ObjectCoverageGraph.Snapshot?
    private var appliedGraphRevision = 0

    init(object: Bool, maximumFrames: Int = 180, maximumRetainedBytes: Int = 64 * 1024 * 1024) {
        precondition((1...180).contains(maximumFrames) && (1...(64*1024*1024)).contains(maximumRetainedBytes))
        self.object = object
        self.maximumFrames = maximumFrames; self.maximumRetainedBytes = maximumRetainedBytes
        var config = SurfaceMeshFusion.Configuration()
        config.voxelM = object ? 0.003 : 0.01
        if !object { config.viewMarginDegrees = 0; config.incidenceMarginDegrees = 0 }
        configuration = config
        fusion = SurfaceMeshFusion(configuration: config)
    }

    func current() -> Output { lock.lock(); defer { lock.unlock() }; return output }
    func stop() { lock.lock(); stopped = true; pendingCorrections.removeAll(); pendingGraph = nil; lock.unlock() }

    func submit(_ frame: RGBDRecordingWriter.Frame, pose: CoveragePose, mask: LiveSegmenter.Mask?,
                sharp: ClosedRange<Double>?, qualified: Bool, corrections: [Double: CoveragePose],
                rawObjectPose: RGBDWindowOptimizer.Pose? = nil, graphCorrections: ObjectCoverageGraph.Snapshot? = nil) {
        lock.lock()
        guard !stopped else { lock.unlock(); return }
        // Window refinements can arrive on RGB-only frames. Keep them even if this
        // depth frame is skipped; never use a guessed timestamp for a correction.
        for (time, pose) in corrections { pendingCorrections[time] = pose }
        if let correction = graphCorrections, correction.revision > 0,
           correction.revision >= (pendingGraph?.revision ?? 0) { pendingGraph = correction }
        if pendingCorrections.count > 900 {
            for time in pendingCorrections.keys.sorted().prefix(pendingCorrections.count - 900) {
                pendingCorrections.removeValue(forKey: time)
            }
        }
        guard let time = frame.rgbTime, time.isFinite, frame.depth != nil, time - submittedTime >= 0.33,
              gate.wait(timeout: .now()) == .success else { skipped += 1; lock.unlock(); return }
        submittedTime = time
        let updates = pendingCorrections; pendingCorrections.removeAll()
        let graphUpdate = pendingGraph; pendingGraph = nil
        lock.unlock()
        var packet = frame
        packet.pixelBuffer = nil; packet.confidence = nil
        let calibrationKeys = ["K", "K_ref", "K_pixel_origin", "depth_cal", "focus_distance_m"]
        packet.info = Dictionary(uniqueKeysWithValues: calibrationKeys.compactMap { key in frame.info[key].map { (key, $0) } })
        let keyframe = Keyframe(frame: packet, mask: mask, pose: pose, rawObjectPose: rawObjectPose,
            sharp: sharp, qualified: qualified)
        queue.async { [self] in
            defer { gate.signal() }
            guard !isStopped else { return }
            let start = HostClock.now()
            let graphChanged = (graphUpdate?.revision ?? 0) > (graph?.revision ?? 0)
            if let graphUpdate, graphUpdate.revision >= (graph?.revision ?? 0) { graph = graphUpdate }
            if frames.isEmpty && !object {
                let focus = (keyframe.frame.info["focus_distance_m"] as? NSNumber)?.doubleValue
                // A standing close object needs the same detail as an in-hand one.
                // Larger spaces use 2 cm cells and a larger, still bounded volume.
                let close = focus.map { $0.isFinite && $0 > 0 && $0 <= 0.6 } == true
                configuration.voxelM = close ? 0.003 : 0.02
                configuration.maximumTriangles = close ? 180_000 : 600_000
                configuration.maximumVoxels = close ? 600_000 : 1_200_000
                fusion = SurfaceMeshFusion(configuration: configuration)
            }
            for i in frames.indices {
                guard let timestamp = frames[i].frame.rgbTime else { continue }
                var corrected = updates[timestamp]
                if let local = corrected, object { frames[i].rawObjectPose = Self.mapToCamera(local) }
                if (graphChanged || corrected != nil), let raw = frames[i].rawObjectPose,
                   let adjusted = graph?.correctedPose(at: timestamp, rawPose: raw) {
                    corrected = CoveragePose(mapToCamera: adjusted)
                }
                guard let corrected else { continue }
                let old = frames[i].pose
                let relative = corrected.rotation * old.rotation.transpose
                let cosine = (relative[0][0] + relative[1][1] + relative[2][2] - 1) * 0.5
                if simd_length(corrected.centre - old.centre) > configuration.voxelM * 0.5
                    || cosine < cos(0.5 * Float.pi / 180) {
                    frames[i].pose = corrected; needsRebuild = true
                }
            }
            // Bound retained raw depth and exact masks. No RGB buffers are retained.
            // Once full, preserve the existing map instead of evicting observations
            // and making a later corrected rebuild silently forget scanned areas.
            let bytes = (keyframe.frame.depth?.count ?? 0) + (keyframe.mask?.values.count ?? 0)
            let capacityReached = frames.count >= maximumFrames || bytes > maximumRetainedBytes - retainedBytes
            var correctedKeyframe = keyframe
            if let raw = keyframe.rawObjectPose, let adjusted = graph?.correctedPose(at: time, rawPose: raw) {
                correctedKeyframe.pose = CoveragePose(mapToCamera: adjusted)
            }
            if !capacityReached { frames.append(correctedKeyframe); retainedBytes += bytes }
            if needsRebuild && (graphChanged || time - lastRebuildTime >= 3) {
                let rebuilt = SurfaceMeshFusion(configuration: configuration)
                for entry in frames {
                    guard !isStopped else { return }
                    integrate(entry, into: rebuilt)
                }
                fusion = rebuilt; needsRebuild = false; lastRebuildTime = time; rebuilds += 1
                appliedGraphRevision = graph?.revision ?? 0
            } else if !capacityReached {
                integrate(correctedKeyframe, into: fusion)
            }
            guard !isStopped else { return }
            publish(time: frames.last?.frame.rgbTime ?? time, began: start, capacityReached: capacityReached)
        }
    }

    private var isStopped: Bool { lock.lock(); defer { lock.unlock() }; return stopped }

    private static func mapToCamera(_ pose: CoveragePose) -> RGBDWindowOptimizer.Pose {
        let r = pose.rotation.transpose
        let t = -(r * pose.centre)
        return .init(rotation: (0..<3).flatMap { row in (0..<3).map { col in Double(r[col][row]) } },
                     translation: SIMD3(Double(t.x), Double(t.y), Double(t.z)))
    }

    private func integrate(_ entry: Keyframe, into volume: SurfaceMeshFusion) {
        guard let time = entry.frame.rgbTime,
              let cloud = SurfaceCoverageDepth(entry.frame, roi: nil, objectMask: entry.mask, nativeResolution: true) else { return }
        let samples = cloud.samples.map { sample -> SurfaceMeshFusion.Sample in
            let distance = Double(sample.point.z)
            let good = entry.qualified && entry.sharp?.contains(distance) == true
            return .init(point: entry.pose.transform(sample.point), normal: entry.pose.rotation * sample.normal, qualified: good)
        }
        volume.integrate(samples, camera: entry.pose.centre, time: time)
    }

    private func publish(time: Double, began: Double, capacityReached: Bool) {
        var mesh = fusion.mesh()
        publication += 1; mesh.revision = publication
        maximumMS = max(maximumMS, (HostClock.now() - began) * 1000)
        lock.lock(); defer { lock.unlock() }
        guard !stopped else { return }
        output = Output(mesh: mesh, time: time, metadata: [
            "source_rgb_time": time, "revision": publication,
            "representation": "indexed_measured_tsdf_triangles", "voxel_m": configuration.voxelM,
            "depth_sampling": "native_up_to_320x240", "triangles": mesh.triangleCount,
            "vertices": mesh.vertices.count, "voxels": fusion.voxelCount,
            "maximum_triangles": configuration.maximumTriangles, "maximum_voxels": configuration.maximumVoxels,
            "triangle_capacity_reached": mesh.triangleCount >= configuration.maximumTriangles,
            "retained_depth_frames": frames.count, "maximum_retained_frames": maximumFrames,
            "retained_sensor_bytes": retainedBytes, "maximum_retained_sensor_bytes": maximumRetainedBytes,
            "retention_capacity_reached": capacityReached, "capacity_omissions": fusion.capacityOmissions,
            "skipped": skipped, "pose_rebuilds": rebuilds, "pose_rebuild_pending": needsRebuild,
            "global_pose_revision": appliedGraphRevision,
            "maximum_worker_ms": maximumMS, "minimum_observations": configuration.minimumObservations,
            "hole_filling": false])
    }
}
