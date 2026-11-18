import CoreGraphics
import Foundation
import simd

// The runner links production geometry and calibration without loading the iOS
// camera, object segmenter or bundle writer. Those modules supply these inputs.
enum RGBDRecordingWriter {
    struct Frame {
        var pixelBuffer: Int? = nil
        var confidence: Data? = nil
        var rgbTime: Double?
        var depth: Data?
        var depthSize: (Int, Int)?
        var depthTime: Double?
        var info: [String: Any]
    }
}

enum HostClock { static func now() -> Double { ProcessInfo.processInfo.systemUptime } }

enum LiveSegmenter {
    struct Mask {
        let values: [UInt8]
        let width: Int, height: Int
        let time: Double
        func contains(x: Double, y: Double) -> Bool {
            (0..<1).contains(x) && (0..<1).contains(y) && values[Int(y * Double(height)) * width + Int(x * Double(width))] != 0
        }
    }
}

@main enum Replay {
    static func main() throws {
        checkSynthetic()
        if CommandLine.arguments.count == 2 {
            try checkRecording(URL(fileURLWithPath: CommandLine.arguments[1]))
        }
    }

    static func checkSynthetic() {
        let wall = SurfaceCoverageTracker(mode: .world)
        precondition(!world(wall, syntheticFrame(time: 0, corner: false)).tracking)
        precondition(!world(wall, syntheticFrame(time: 0.1, corner: false, wallM: 0.35, noiseM: 0.003)).tracking)
        precondition(!world(wall, syntheticFrame(time: 0.2, yaw: 0.15, corner: false, wallM: 2.6, noiseM: 0.009)).tracking)

        let tracker = SurfaceCoverageTracker(mode: .world)
        precondition(world(tracker, syntheticFrame(time: 0)).tracking)
        let centre = SIMD3<Float>(0.008, 0.006, 0.004)
        let yaw: Float = 0.025
        let moved = world(tracker, syntheticFrame(time: 0.1, centre: centre, yaw: yaw))
        precondition(moved.tracking)
        let mapped = SIMD3(-centre.y, -centre.x, -centre.z)
        let error = simd_length(moved.pose!.centre - mapped)
        precondition(error < 0.002)
        let gap = world(tracker, syntheticFrame(time: 1, centre: centre, yaw: yaw))
        precondition(!gap.tracking && gap.tint.isEmpty && gap.seenShares == moved.seenShares)
        precondition(!world(tracker, syntheticFrame(time: 1.1, centre: centre, yaw: yaw)).tracking)
        precondition(world(tracker, syntheticFrame(time: 1.2, centre: centre, yaw: yaw)).tracking)

        let anchor = SIMD3<Float>(0.034, 0.015, 0.024)
        var geometry = SurfaceCoverageGeometry(voxelM: 0.01, indexTracking: false)
        func measure(_ degrees: Float, aim: Float, sharp: ClosedRange<Float>?) {
            let angle = degrees * .pi / 180
            let rotation = simd_float3x3(simd_quatf(angle: aim * .pi / 180, axis: SIMD3(0, 1, 0)))
            let camera = anchor + 0.3 * SIMD3(sin(angle), 0, -cos(angle))
            let pose = CoveragePose(rotation: rotation, centre: camera)
            let sample = CoverageDepthSample(point: rotation.transpose * (anchor - camera),
                normal: rotation.transpose * SIMD3(0, 0, -1), native: SIMD2(0.5, 0.5), gridX: 0, gridY: 0, target: true)
            geometry.integrate([sample], pose: pose, sharp: sharp)
        }
        measure(0, aim: 0, sharp: nil)
        precondition(geometry.counts == [1, 0, 0, 0])
        measure(0, aim: 0, sharp: 0.2...0.4)
        measure(0, aim: 15, sharp: 0.2...0.4)
        precondition(geometry.counts == [0, 1, 0, 0])
        measure(30, aim: -30, sharp: 0.2...0.4)
        precondition(geometry.counts == [0, 0, 1, 0])
        measure(-30, aim: 30, sharp: 0.2...0.4)
        precondition(geometry.counts == [0, 0, 0, 1])
        // Opposite faces of a thin object share a voxel but must keep separate views.
        var thin = SurfaceCoverageGeometry(voxelM: 0.01, indexTracking: false)
        let front = CoverageDepthSample(point: SIMD3(0.004, 0.004, 0.304), normal: SIMD3(0, 0, -1),
            native: SIMD2(0.5, 0.5), gridX: 0, gridY: 0, target: true)
        let identity = CoveragePose(rotation: matrix_identity_float3x3, centre: .zero)
        thin.integrate([front], pose: identity, sharp: 0.2...0.4)
        let turn = simd_float3x3(simd_quatf(angle: .pi, axis: SIMD3(0, 1, 0)))
        let behind = CoveragePose(rotation: turn, centre: SIMD3(0, 0, 0.6))
        let back = CoverageDepthSample(point: turn.transpose * (SIMD3(0.004, 0.004, 0.307) - behind.centre),
            normal: turn.transpose * SIMD3(0, 0, 1), native: SIMD2(0.5, 0.5), gridX: 0, gridY: 0, target: true)
        thin.integrate([back], pose: behind, sharp: 0.2...0.4)
        precondition(thin.count == 2 && thin.counts == [0, 2, 0, 0])
        precondition(thin.tint([front], pose: identity).first?.state == .red)
        precondition(thin.tint([back], pose: behind).first?.state == .red)
        checkObjectMap()
        checkObjectVisualAdapter()
        checkMeshWorker()
        writeSummary(["test": "synthetic", "passed": true, "translation_error_m": error])
    }

    static func checkMeshWorker() {
        let worker = CaptureSurfaceMesh(object: true, maximumFrames: 2)
        let identity = CoveragePose(rotation: matrix_identity_float3x3, centre: .zero)
        func wait(_ time: Double, revision: Int) {
            let deadline = HostClock.now()+10
            while worker.current().mesh.revision != revision && HostClock.now() < deadline { Thread.sleep(forTimeInterval: 0.01) }
            precondition(worker.current().time == time && worker.current().mesh.revision == revision)
        }
        let mask = LiveSegmenter.Mask(values: [1], width: 1, height: 1, time: 0)
        worker.submit(syntheticFrame(time: 0, corner: false, wallM: 0.35), pose: identity,
            mask: mask, sharp: 0.2...0.5, qualified: true, corrections: [:])
        wait(0, revision: 1)
        worker.submit(syntheticFrame(time: 0.4, corner: false, wallM: 0.35), pose: identity,
            mask: .init(values: [1], width: 1, height: 1, time: 0.4), sharp: 0.2...0.5, qualified: true, corrections: [:])
        wait(0.4, revision: 2)
        let mesh = worker.current().mesh
        precondition(mesh.triangleCount > 5_000 && !mesh.states.contains(.green))
        let shifted = CoveragePose(rotation: matrix_identity_float3x3, centre: SIMD3(0,0,0.02))
        worker.submit(syntheticFrame(time: 4, corner: false, wallM: 0.35), pose: shifted,
            mask: .init(values: [1], width: 1, height: 1, time: 4), sharp: 0.2...0.5, qualified: true,
            corrections: [0:shifted,0.4:shifted])
        wait(0.4, revision: 3)
        let corrected = worker.current()
        precondition(corrected.metadata["pose_rebuilds"] as? Int == 1)
        precondition(corrected.metadata["retention_capacity_reached"] as? Bool == true)
        precondition(corrected.metadata["retained_depth_frames"] as? Int == 2)
        precondition(corrected.mesh.vertices.allSatisfy { abs($0.z-0.37) < 1e-4 })
        let adjustment = RGBDWindowOptimizer.Pose(rotation: RGBDWindowOptimizer.Pose.identity.rotation,
            translation: SIMD3(0,0,0.01))
        let graph = ObjectCoverageGraph.Snapshot(times: [-1,0,0.4], raw: [.identity,.identity,.identity],
            refined: [.identity,adjustment,adjustment], revision: 1, acceptedLoops: 1, rejectedLoops: 0, edgeCount: 3)
        worker.submit(syntheticFrame(time: 4.4, corner: false, wallM: 0.35), pose: shifted,
            mask: .init(values: [1], width: 1, height: 1, time: 4.4), sharp: 0.2...0.5, qualified: true,
            corrections: [:], graphCorrections: graph)
        wait(0.4, revision: 4)
        precondition(worker.current().metadata["global_pose_revision"] as? Int == 1)
        precondition(worker.current().metadata["pose_rebuilds"] as? Int == 2)
        precondition(worker.current().mesh.vertices.allSatisfy { abs($0.z-0.36) < 1e-4 })
        // Repeated asynchronous publication must never compound the correction.
        worker.submit(syntheticFrame(time: 4.8, corner: false, wallM: 0.35), pose: shifted,
            mask: .init(values: [1], width: 1, height: 1, time: 4.8), sharp: 0.2...0.5, qualified: true,
            corrections: [:], graphCorrections: graph)
        wait(0.4, revision: 5)
        precondition(worker.current().metadata["pose_rebuilds"] as? Int == 2)
        precondition(worker.current().mesh.vertices.allSatisfy { abs($0.z-0.36) < 1e-4 })
        worker.stop()
        worker.submit(syntheticFrame(time: 5), pose: identity, mask: nil, sharp: nil, qualified: false, corrections: [:])
        precondition(worker.current().time == 0.4 && worker.current().mesh.revision == 5)
        writeSummary(["test":"surface_mesh_worker", "passed":true, "triangles":mesh.triangleCount,
            "corrected_triangles":corrected.mesh.triangleCount])
    }

    static func checkObjectMap() {
        let anchor = SIMD3<Float>(0.004, 0.005, 0.304)
        func measurement(_ point: SIMD3<Float>, _ degrees: Float) -> (CoverageDepthSample, CoveragePose) {
            let angle = degrees * .pi / 180
            let rotation = simd_float3x3(simd_quatf(angle: -angle, axis: SIMD3(0, 1, 0)))
            let centre = anchor + 0.3 * SIMD3(sin(angle), 0, -cos(angle))
            let sample = CoverageDepthSample(point: rotation.transpose * (point - centre),
                normal: rotation.transpose * SIMD3(0, 0, -1), native: SIMD2(0.5, 0.5),
                gridX: 0, gridY: 0, target: true)
            return (sample, CoveragePose(rotation: rotation, centre: centre))
        }

        var surface = SurfaceCoverageGeometry(voxelM: 0.01, indexTracking: false, conservativeObject: true)
        func add(_ point: SIMD3<Float>, _ degrees: Float) {
            let (sample, view) = measurement(point, degrees)
            surface.integrate([sample], pose: view, sharp: 0.2...0.4)
        }
        add(anchor, 0)
        precondition(surface.counts == [0, 1, 0, 0])
        add(anchor + SIMD3(0.011, 0, 0), 40)
        precondition(surface.counts == [0, 1, 0, 0])
        add(anchor + SIMD3(0.011, 0, 0), 42)
        precondition(surface.counts == [0, 0, 1, 0])
        add(anchor, -42)
        precondition(surface.counts == [0, 0, 0, 1])

        var layers = SurfaceCoverageGeometry(voxelM: 0.01, indexTracking: false, conservativeObject: true)
        for offset: Float in [0, 0.006] {
            let (sample, view) = measurement(anchor + SIMD3(0, 0, offset), 0)
            layers.integrate([sample], pose: view, sharp: 0.2...0.4)
        }
        precondition(layers.counts == [0, 2, 0, 0])
        let (midpoint, moved) = measurement(anchor + SIMD3(0, 0, 0.003), 42)
        layers.integrate([midpoint], pose: moved, sharp: 0.2...0.4)
        precondition(layers.ambiguousSamples == 1 && layers.counts == [0, 2, 0, 0])
        precondition(layers.tint([midpoint], pose: moved).isEmpty)
    }

    static func checkObjectVisualAdapter() {
        let tracker = SurfaceCoverageTracker(mode: .object, visualTracking: true)
        let pose = ObjectVisualTracker.Pose(rotation: [0, -1, 0, 1, 0, 0, 0, 0, 1],
                                            translation: SIMD3(0.01, 0.02, 0.03))
        func estimate(_ time: Double) -> ObjectVisualTracker.Result {
            .init(time: time, objectToCamera: pose, featureInliers: 82, featureCandidates: 90,
                  medianPixelResidual: 0.45, depthObservations: 73, directPatchInliers: 13, initialized: false)
        }
        func mask(_ time: Double) -> LiveSegmenter.Mask {
            .init(values: [1, 0], width: 2, height: 1, time: time)
        }
        let first = tracker.processObjectVisual(syntheticFrame(time: 0, corner: false, wallM: 0.35),
            tracking: estimate(0), mask: mask(0), sharpRangeM: 0.2...0.6, allowsObservation: true)
        precondition(first.tracking && !first.tint.isEmpty)
        precondition(first.tint.allSatisfy { $0.native.x < 0.5 })
        precondition(simd_length(first.pose!.centre - SIMD3(-0.02, 0.01, -0.03)) < 1e-6)
        let tracking = first.frameMetadata["live_pose"] as? [String: Any]
        precondition(tracking?["coordinate_frame"] as? String == "object")
        precondition(tracking?["source"] as? String == "object_visual_depth_window")
        precondition(first.frameMetadata["observation_eligible"] as? Bool == true)
        precondition(first.frameMetadata["visual_patch_inliers"] as? Int == 13)

        let stale = tracker.processObjectVisual(syntheticFrame(time: 0.1, corner: false, wallM: 0.35),
            tracking: estimate(0.1), mask: mask(0), sharpRangeM: 0.2...0.6, allowsObservation: true)
        precondition(!stale.tracking && stale.tint.isEmpty && stale.seenShares == first.seenShares)
        let far = tracker.processObjectVisual(syntheticFrame(time: 0.2, corner: false, wallM: 0.65),
            tracking: estimate(0.2), mask: mask(0.2), sharpRangeM: 0.2...0.7, allowsObservation: true)
        precondition(far.tracking && far.tint.isEmpty && far.seenShares == first.seenShares)
        precondition(far.frameMetadata["geometry_available"] as? Bool == false)
        precondition(far.frameMetadata["observation_eligible"] as? Bool == false)
        var rgbOnly = syntheticFrame(time: 0.3, corner: false, wallM: 0.35)
        rgbOnly.depth = nil
        rgbOnly.depthTime = nil
        rgbOnly.depthSize = nil
        let bridged = tracker.processObjectVisual(rgbOnly, tracking: estimate(0.3), mask: mask(0.3),
            sharpRangeM: 0.2...0.6, allowsObservation: true)
        precondition(bridged.tracking && bridged.tint.isEmpty && bridged.seenShares == first.seenShares)
        precondition(bridged.frameMetadata["observation_reason"] as? String == "depth_unavailable")
    }

    static func world(_ tracker: SurfaceCoverageTracker, _ frame: RGBDRecordingWriter.Frame) -> SurfaceCoverageSnapshot {
        tracker.process(frame, sharpRangeM: 0.2...0.7, allowsObservation: true, roi: nil)
    }

    static func syntheticFrame(time: Double, centre: SIMD3<Float> = .zero, yaw: Float = 0,
                               corner: Bool = true, wallM: Float = 0.55, noiseM: Float = 0) -> RGBDRecordingWriter.Frame {
        let w = 320, h = 240
        let camera = simd_float3x3(simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0)))
        let depth = (0..<w*h).map { i -> Float in
            let x = Float(i % w), y = Float(i / w)
            let ray = camera * SIMD3((x - 159.5) / 200, (y - 119.5) / 200, 1)
            var z = (wallM - centre.z) / ray.z
            if corner && ray.x > 0 { z = min(z, (0.20 - centre.x) / ray.x) }
            if corner && ray.y > 0 { z = min(z, (0.17 - centre.y) / ray.y) }
            z += noiseM * (sin(x * 2.8) + cos(y * 1.7))
            return z
        }
        let k: [Float] = [200, 0, 160, 0, 200, 120, 0, 0, 1]
        let calibration: [String: Any] = ["source": "AVCameraCalibrationData", "version": 2,
            "pixel_origin": "top_left_pixel_corner", "registered_to_rgb": true,
            "depth_to_rgb_kind": "already_registered", "depth_to_rgb_direction": "depth_to_rgb", "depth_to_rgb_units": "m",
            "depth_to_rgb": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], "depth_intrinsics": k,
            "depth_intrinsics_reference": [w, h], "intrinsics_reference": [w, h], "rectified": true, "distortion_center": [160, 120]]
        let q = [-Double(sin(yaw / 2)), 0, 0, Double(cos(yaw / 2))]
        let info: [String: Any] = ["K": k, "K_ref": [w, h], "K_pixel_origin": "top_left_pixel_corner", "depth_cal": calibration,
            "attitude": q, "motion_association_error_s": 0.0]
        return RGBDRecordingWriter.Frame(rgbTime: time, depth: depth.withUnsafeBytes { Data($0) }, depthSize: (w, h), depthTime: time, info: info)
    }

    static func checkRecording(_ directory: URL) throws {
        let rows = try String(contentsOf: directory.appendingPathComponent("rows.jsonl"), encoding: .utf8).split(whereSeparator: \.isNewline)
        let raw = try Data(contentsOf: directory.appendingPathComponent("depth.bin"), options: .mappedIfSafe)
        let tracker = SurfaceCoverageTracker(mode: .world)
        var lostFrom: Double?, longestLostS = 0.0
        var lastTime = 0.0
        for line in rows {
            guard let row = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                  let time = row["t_rgb"] as? Double, let depthTime = row["t_depth"] as? Double,
                  let offset = row["raw_offset"] as? Int, let count = row["raw_size"] as? Int,
                  offset >= 0, count > 0, count <= raw.count, offset <= raw.count - count,
                  let shape = row["shape"] as? [Int], shape.count == 2 else { throw CocoaError(.fileReadCorruptFile) }
            let frame = RGBDRecordingWriter.Frame(rgbTime: time, depth: raw.subdata(in: offset..<(offset + count)),
                depthSize: (shape[1], shape[0]), depthTime: depthTime, info: row)
            let result = tracker.process(frame, sharpRangeM: nil, allowsObservation: false, roi: nil)
            if result.tracking {
                if let lostFrom { longestLostS = max(longestLostS, time - lostFrom) }
                lostFrom = nil
            } else if lostFrom == nil {
                lostFrom = time
            }
            lastTime = time
            var telemetry = result.frameMetadata
            telemetry["id"] = row["id"]
            let json = try JSONSerialization.data(withJSONObject: telemetry, options: .sortedKeys)
            print(String(decoding: json, as: UTF8.self))
        }
        if let lostFrom { longestLostS = max(longestLostS, lastTime - lostFrom) }
        var summary = tracker.manifest
        summary["test"] = "real_recording"
        summary["longest_sampled_loss_s"] = longestLostS
        summary["passes_two_second_loss_gate"] = !rows.isEmpty && longestLostS <= 2
        writeSummary(summary)
    }

    static func writeSummary(_ summary: [String: Any]) {
        guard let json = try? JSONSerialization.data(withJSONObject: summary, options: [.sortedKeys]) else { return }
        FileHandle.standardError.write(json)
        FileHandle.standardError.write(Data("\n".utf8))
    }
}
