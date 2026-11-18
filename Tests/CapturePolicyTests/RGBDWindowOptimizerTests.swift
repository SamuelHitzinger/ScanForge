import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class RGBDWindowOptimizerTests: XCTestCase {
    typealias Solver = RGBDWindowOptimizer

    func testJointFitImprovesNoisyDepthAndPosesWithOutliers() throws {
        let camera = Solver.Camera(fx: 520, fy: 515, cx: 320, cy: 240)
        let truth = (0..<4).map { c -> Solver.Pose in
            let f = Double(c)
            return .identity.updated([0.005 * f, 0.035 * f, -0.003 * f, -0.045 * f, 0.005 * f, 0.003 * f][...])
        }
        let points = (0..<60).map { i -> SIMD3<Double> in
            SIMD3(Double(i % 10) * 0.023 - 0.105, Double(i / 10) * 0.025 - 0.055,
                  0.55 + Double(i % 7) * 0.017)
        }
        var observations: [Solver.Observation] = []
        for c in truth.indices {
            for i in points.indices {
                let p = truth[c].transform(points[i]), n = Double(c * points.count + i)
                let outlier = (c * points.count + i) % 37 == 12
                let pixel = SIMD2(camera.fx * p.x / p.z + camera.cx + 0.08 * sin(n) + (outlier ? 18 : 0),
                                  camera.fy * p.y / p.z + camera.cy + 0.08 * cos(n) - (outlier ? 12 : 0))
                let depth: Double? = i % 4 == 0 ? nil : p.z + 0.002 * sin(n * 0.7) + (outlier ? 0.05 : 0)
                observations.append(.init(camera: c, landmark: i, pixel: pixel, depth: depth))
            }
        }
        var initial = truth
        for c in 1..<initial.count {
            initial[c] = truth[c].updated([0.008, -0.014, 0.006, 0.008, -0.006, 0.007][...])
        }
        let initialPoints = points.enumerated().map { i, p in
            p + SIMD3(0.003 * sin(Double(i)), 0.004 * cos(Double(i)), 0.008 * sin(Double(i) * 0.6))
        }
        let result = try XCTUnwrap(Solver.optimize(poses: initial, landmarks: initialPoints,
            observations: observations, cameras: .init(repeating: camera, count: truth.count)))
        XCTAssertGreaterThan(result.acceptedSteps, 0)
        XCTAssertLessThan(result.cost, result.initialCost * 0.3)
        XCTAssertEqual(result.poses[0].rotation, truth[0].rotation)
        XCTAssertEqual(result.poses[0].translation, truth[0].translation)
        for c in truth.indices {
            let d = result.poses[c].translation - truth[c].translation
            XCTAssertLessThan(sqrt(d.x * d.x + d.y * d.y + d.z * d.z), 0.01)
            XCTAssertTrue(result.poses[c].valid)
        }
        let before = zip(initialPoints, points).map { a, b in abs(a.z - b.z) }.reduce(0, +)
        let after = zip(result.landmarks, points).map { a, b in abs(a.z - b.z) }.reduce(0, +)
        XCTAssertLessThan(after, before)
    }

    func testRejectsMissingMetricGaugeAndDisconnectedCamera() {
        let camera = Solver.Camera(fx: 100, fy: 100, cx: 0, cy: 0)
        let points = [SIMD3<Double>(0, 0, 1), SIMD3<Double>(0.1, 0.1, 1)]
        let observations: [Solver.Observation] = [
            .init(camera: 0, landmark: 0, pixel: .zero, depth: 1),
            .init(camera: 1, landmark: 1, pixel: SIMD2(10, 10), depth: 1)]
        XCTAssertNil(Solver.optimize(poses: [.identity, .identity], landmarks: points,
            observations: observations, cameras: [camera, camera]))
        XCTAssertNil(Solver.optimize(poses: [.identity], landmarks: [points[0]],
            observations: [.init(camera: 0, landmark: 0, pixel: .zero, depth: nil)], cameras: [camera]))
        XCTAssertNil(Solver.optimize(poses: [.identity], landmarks: [points[0]],
            observations: [.init(camera: 0, landmark: 0, pixel: .zero, depth: 1)], cameras: [camera], fixedCameras: []))
    }

    func testFixedCameraCanRefineDepthWithoutMovingItsGauge() throws {
        let camera = Solver.Camera(fx: 100, fy: 100, cx: 0, cy: 0)
        let result = try XCTUnwrap(Solver.optimize(poses: [.identity], landmarks: [SIMD3(0.02, -0.01, 1.05)],
            observations: [.init(camera: 0, landmark: 0, pixel: .zero, depth: 1)], cameras: [camera]))
        XCTAssertLessThan(abs(result.landmarks[0].z - 1), 1e-6)
        XCTAssertLessThan(abs(result.landmarks[0].x), 1e-6)
        XCTAssertLessThan(abs(result.landmarks[0].y), 1e-6)
        XCTAssertEqual(result.poses[0].translation, .zero)
    }

    func testRGBOnlyGeometryUsesMeasuredScaleWithoutPerPointDepth() throws {
        let camera = Solver.Camera(fx: 500, fy: 500, cx: 320, cy: 240)
        let truth = (0..<3).map { c in
            Solver.Pose.identity.updated([0, 0.08 * Double(c), 0, -0.04 * Double(c), 0, 0][...])
        }
        let points: [SIMD3<Double>] = (0..<60).map { (i: Int) -> SIMD3<Double> in
            let x: Double = Double(i % 10) * 0.018 - 0.08
            let y: Double = Double(i / 10) * 0.021 - 0.05
            let z: Double = 0.40 + Double(i % 7) * 0.015
            return SIMD3(x, y, z)
        }
        var observations: [Solver.Observation] = []
        for c in truth.indices {
            for i in points.indices {
                let p = truth[c].transform(points[i])
                let weak = i % 13 == 5
                let u: Double = camera.fx * p.x / p.z + camera.cx + (weak ? 3 : 0)
                let v: Double = camera.fy * p.y / p.z + camera.cy - (weak ? 2 : 0)
                let pixel = SIMD2<Double>(u, v)
                observations.append(.init(camera: c, landmark: i, pixel: pixel, depth: nil, pixelSigma: weak ? 10 : 1))
            }
        }
        var initial = truth
        for c in 1..<initial.count {
            initial[c].translation *= 1.3
            initial[c] = initial[c].updated([0.004, -0.012, 0.003, 0.002, -0.001, 0.003][...])
        }
        let initialPoints: [SIMD3<Double>] = points.enumerated().map { i, p -> SIMD3<Double> in
            let phase = Double(i)
            let perturbation = SIMD3<Double>(0.002 * sin(phase), 0.001 * cos(phase), 0.004 * sin(phase))
            return p * 1.3 + perturbation
        }
        let baseline = Solver.Baseline(first: 0, second: 2, metres: 0.08)
        let result = try XCTUnwrap(Solver.optimize(poses: initial, landmarks: initialPoints,
            observations: observations, cameras: .init(repeating: camera, count: 3), baseline: baseline))
        XCTAssertLessThan(result.cost, result.initialCost * 0.15)
        XCTAssertEqual(result.poses[0].translation, .zero)
        let t = result.poses[2].translation
        XCTAssertEqual(sqrt(t.x * t.x + t.y * t.y + t.z * t.z), 0.08, accuracy: 1e-12)
        let depths = zip(result.landmarks, points).map { abs($0.z - $1.z) }.sorted()
        XCTAssertLessThan(depths[depths.count / 2], 0.02)
    }

    func testScaleChoicePreservesEveryProjectionAndFixedPose() throws {
        let a = Solver.Pose.identity.updated([0.02, 0.03, 0.01, 0.04, -0.02, 0.01][...])
        let b = a.updated([0, 0.09, 0, -0.08, 0.003, 0.01][...])
        let points = [SIMD3<Double>(0.03, 0.02, 0.4), SIMD3(-0.04, -0.01, 0.5)]
        let result = try XCTUnwrap(Solver.rescaled(poses: [a, b], landmarks: points, anchor: 0,
            baseline: .init(first: 0, second: 1, metres: 0.2)))
        XCTAssertEqual(result.poses[0].translation, a.translation)
        XCTAssertEqual(result.poses[0].rotation, a.rotation)
        for (old, new) in zip([a, b], result.poses) {
            for (before, after) in zip(points, result.landmarks) {
                let p = old.transform(before), q = new.transform(after)
                XCTAssertEqual(p.x / p.z, q.x / q.z, accuracy: 1e-12)
                XCTAssertEqual(p.y / p.z, q.y / q.z, accuracy: 1e-12)
            }
        }
        XCTAssertNil(Solver.rescaled(poses: [a, a], landmarks: points, anchor: 0,
            baseline: .init(first: 0, second: 1, metres: 0.2)))
    }
}
