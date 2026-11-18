import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class SurfaceCoveragePolicyTests: XCTestCase {
    func testReducedRateDoesNotLockToUnmeasuredRGBPhase() {
        for start in [0, 1] {
            var previous = -Double.infinity
            var sampled: [Int] = []
            for frame in start..<60 {
                let blur: Double? = frame % 2 == 0 ? 2 : nil
                if SurfaceCoveragePolicy.samplingReady(time: Double(frame) / 30, previous: previous, period: 0.2, blur: blur) {
                    sampled.append(frame); previous = Double(frame) / 30
                }
            }
            XCTAssertEqual(sampled.count, 10)
            XCTAssertTrue(sampled.allSatisfy { $0 % 2 == 0 })
        }
        XCTAssertFalse(SurfaceCoveragePolicy.samplingReady(time: 1, previous: 0, period: 0.1, blur: .nan))
        XCTAssertFalse(SurfaceCoveragePolicy.samplingReady(time: .nan, previous: 0, period: 0.1, blur: 1))
    }
    func testThreeViewsMustBePairwiseIndependent() {
        let anchor = SIMD3<Float>.zero
        var history = SurfaceCoveragePolicy.ViewHistory()
        XCTAssertEqual(history.state, .unknown)

        let start = centre(degrees: 0)
        for _ in 0..<100 { history.observe(centre: start, anchor: anchor) }
        XCTAssertEqual(history.goodObservations, 100)
        XCTAssertEqual(history.state, .red)

        history.observe(centre: centre(degrees: 24), anchor: anchor)
        history.observe(centre: centre(degrees: 0, radius: 0.5), anchor: anchor)
        XCTAssertEqual(history.state, .red)

        history.observe(centre: centre(degrees: 40), anchor: anchor)
        XCTAssertEqual(history.state, .yellow)
        history.observe(centre: centre(degrees: 63), anchor: anchor)
        XCTAssertEqual(history.state, .yellow)
        history.observe(centre: centre(degrees: -28), anchor: anchor)
        XCTAssertEqual(history.state, .green)
    }

    func testAngleCannotSubstituteForPhysicalBaseline() {
        let anchor = SIMD3<Float>.zero
        var history = SurfaceCoveragePolicy.ViewHistory()
        history.observe(centre: SIMD3(0.006, 0, 0), anchor: anchor)
        history.observe(centre: SIMD3(0, 0.007, 0), anchor: anchor)
        XCTAssertEqual(history.state, .red)
        history.observe(centre: SIMD3(0, 0.008, 0), anchor: anchor)
        XCTAssertEqual(history.state, .yellow)
    }

    func testDepthUsesAxialSharpnessAndRejectsGrazingOrUnavailableEvidence() {
        let camera = SIMD3<Float>.zero
        let forward = SIMD3<Float>(0, 0, 1)
        let point = SIMD3<Float>(0.25, 0, 0.25)
        let normal = SIMD3<Float>(-0.7071, 0, -0.7071)
        XCTAssertTrue(SurfaceCoveragePolicy.qualifies(point: point, normal: normal, camera: camera, forward: forward, sharp: 0.2...0.3))
        XCTAssertFalse(SurfaceCoveragePolicy.qualifies(point: point, normal: normal, camera: camera, forward: forward, sharp: nil))
        XCTAssertFalse(SurfaceCoveragePolicy.qualifies(point: point, normal: normal, camera: camera, forward: forward, sharp: 0.3...0.4))
        XCTAssertFalse(SurfaceCoveragePolicy.qualifies(point: point, normal: -normal, camera: camera, forward: forward, sharp: 0.2...0.3))
        XCTAssertFalse(SurfaceCoveragePolicy.qualifies(point: point * 16, normal: normal, camera: camera, forward: forward, sharp: 0...6))

        func goodAtIncidence(_ degrees: Float) -> Bool {
            let angle = degrees * .pi / 180
            return SurfaceCoveragePolicy.qualifies(point: SIMD3(0, 0, 0.25), normal: SIMD3(sin(angle), 0, -cos(angle)),
                                                   camera: camera, forward: forward, sharp: 0.2...0.3)
        }
        XCTAssertTrue(goodAtIncidence(69))
        XCTAssertFalse(goodAtIncidence(71))
    }

    func testFlatOrWeaklyConstrainedSurfacesCannotSupportTranslation() throws {
        let rotatedWall = try XCTUnwrap(SurfaceCoveragePolicy.eigenRatio(xx: 50, xy: 50, yy: 50, xz: 0, yz: 0, zz: 0))
        XCTAssertEqual(rotatedWall, 0, accuracy: 1e-6)
        let weak = try XCTUnwrap(SurfaceCoveragePolicy.eigenRatio(xx: 1000, xy: 0, yy: 5, xz: 0, yz: 0, zz: 5))
        XCTAssertLessThan(weak, SurfaceCoveragePolicy.minimumTranslationEigenRatio)
        let trihedralCorner = try XCTUnwrap(SurfaceCoveragePolicy.eigenRatio(xx: 100, xy: 0, yy: 50, xz: 0, yz: 0, zz: 25))
        XCTAssertEqual(trihedralCorner, 0.25, accuracy: 1e-6)
        XCTAssertNil(SurfaceCoveragePolicy.eigenRatio(xx: 0, xy: 0, yy: 0, xz: 0, yz: 0, zz: 0))
    }

    func testVoxelSizeUsesOnlyTheLockedDistance() {
        XCTAssertEqual(SurfaceCoveragePolicy.voxelSize(focusDistanceM: nil), 0.01)
        XCTAssertEqual(SurfaceCoveragePolicy.voxelSize(focusDistanceM: 0.6), 0.01)
        XCTAssertEqual(SurfaceCoveragePolicy.voxelSize(focusDistanceM: 0.61), 0.04)
        XCTAssertEqual(SurfaceCoveragePolicy.voxelSize(focusDistanceM: .infinity), 0.01)
    }

    func testDepthCallbackPairsWithAdmittedPriorRGBMetadata() throws {
        var history = SurfaceCoveragePolicy.RGBHistory<String>()
        history.remember(at: 1, duration: 1 / 30, fps: 30, metadata: "depth-time RGB")
        history.remember(at: 1 + 1 / 30, duration: 1 / 30, fps: 30, metadata: "callback RGB")
        let paired = try XCTUnwrap(history.nearest(to: 1.0001))
        XCTAssertEqual(paired.time, 1)
        XCTAssertEqual(paired.metadata, "depth-time RGB")
        XCTAssertNil(history.nearest(to: 0.98))
        XCTAssertNil(history.nearest(to: .nan))
    }

    func testPairingLimitsRateAgeAndHistorySize() {
        var history = SurfaceCoveragePolicy.RGBHistory<Int>()
        history.remember(at: 2, duration: nil, fps: 15, metadata: 42)
        XCTAssertEqual(history.nearest(to: 2.024)?.metadata, 42)
        XCTAssertNil(history.nearest(to: 2.026))
        history.remember(at: 2, duration: nil, fps: 30, metadata: 17)
        XCTAssertEqual(history.nearest(to: 2)?.metadata, 42)
        history.prune(at: 2.21)
        XCTAssertNil(history.nearest(to: 2))
        for i in 0..<20 {
            history.remember(at: 3 + Double(i) / 120, duration: nil, fps: 120, metadata: i)
        }
        XCTAssertEqual(history.samples.count, 8)
        XCTAssertNil(history.nearest(to: 3))
        XCTAssertEqual(history.nearest(to: 3 + 12.49 / 120)?.metadata, 12)
        XCTAssertEqual(history.nearest(to: 3 + 12.51 / 120)?.metadata, 13)
    }

    func testVisualSamplingPrefersQualityWithoutStarvingPose() {
        var previous = -Double.infinity
        var measuredSamples = 0
        for i in 0..<300 {
            let time = Double(i) / 30
            let blur: Double? = i % 2 == 1 ? 1 : nil
            if SurfaceCoveragePolicy.visualSamplingReady(time: time, previous: previous,
                    period: 0.2, fps: 30, blur: blur) {
                previous = time
                if blur != nil { measuredSamples += 1 }
            }
        }
        XCTAssertGreaterThan(measuredSamples, 40)
        XCTAssertTrue(SurfaceCoveragePolicy.visualSamplingReady(time: 1.1, previous: 1,
            period: 0.1, fps: 30, blur: nil))
        XCTAssertFalse(SurfaceCoveragePolicy.visualSamplingReady(time: 1.2, previous: 1,
            period: 0.2, fps: 30, blur: nil))
        XCTAssertTrue(SurfaceCoveragePolicy.visualSamplingReady(time: 1.234, previous: 1,
            period: 0.2, fps: 30, blur: nil))
        XCTAssertFalse(SurfaceCoveragePolicy.visualSamplingReady(time: 1.234, previous: 1,
            period: 0.2, fps: .nan, blur: 1))
    }

    func testAngularMarginsApplyToBothViewsWithoutInventingConfidence() {
        var history = SurfaceCoveragePolicy.ViewHistory()
        history.observe(centre: centre(degrees: 0), anchor: .zero, viewMarginDegrees: 8)
        history.observe(centre: centre(degrees: 30), anchor: .zero, viewMarginDegrees: 8)
        XCTAssertEqual(history.state, .red)
        history.observe(centre: centre(degrees: 42), anchor: .zero, viewMarginDegrees: 8)
        XCTAssertEqual(history.state, .yellow)
        history.observe(centre: centre(degrees: -42), anchor: .zero, viewMarginDegrees: 8)
        XCTAssertEqual(history.state, .green)
        let camera = centre(degrees: 65)
        XCTAssertTrue(SurfaceCoveragePolicy.qualifies(point: .zero, normal: SIMD3(0, 0, -1),
            camera: camera, forward: SIMD3(0, 0, 1), sharp: 0...1))
        XCTAssertFalse(SurfaceCoveragePolicy.qualifies(point: .zero, normal: SIMD3(0, 0, -1),
            camera: camera, forward: SIMD3(0, 0, 1), sharp: 0...1, normalMarginDegrees: 10))
    }

    private func centre(degrees: Float, radius: Float = 0.3) -> SIMD3<Float> {
        let radians = degrees * .pi / 180
        return SIMD3(radius * sin(radians), 0, -radius * cos(radians))
    }
}
