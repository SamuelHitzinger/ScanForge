import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class ObjectVisualTrackerTests: XCTestCase {
    private let width = 144, height = 112
    private let camera = ObjectVisualTracker.Camera(fx: 160, fy: 158, cx: 71.5, cy: 55.5)

    private func texture(x: Double, y: Double) -> Double {
        let first = 28 * sin(0.34 * x + 0.45 * y)
        let second = 33 * cos(0.64 * x - 0.23 * y)
        let third = 14 * cos(0.17 * x + 0.22 * y + sin(0.13 * x))
        return 110 + first + second + third
    }

    private func image(xShift: Double, yShift: Double, gain: Double = 1, offset: Double = 0) throws
        -> VisualFeatureTracking.Image {
        var pixels: [Float] = []
        for y in 0..<height {
            for x in 0..<width {
                pixels.append(Float(gain * texture(x: Double(x) - xShift, y: Double(y) - yShift) + offset))
            }
        }
        return try XCTUnwrap(VisualFeatureTracking.Image(width: width, height: height, pixels: pixels))
    }

    func testPlanePatchRefinesBiasedPoseWithBrightnessChange() throws {
        let z = 0.35
        let pixel = SIMD2<Double>(62, 48)
        let reference = try image(xShift: 0, yShift: 0)
        let current = try image(xShift: 4.3, yShift: -2.5, gain: 1.25, offset: -8)
        let point = z * ObjectPlaneTracking.ray(pixel, camera: camera)
        let plane = ObjectPlaneTracking.Plane(pixel: pixel, point: point, normal: SIMD3(0, 0, 1))
        var guess = ObjectVisualTracker.Pose.identity
        guess.translation = SIMD3(3.1 * z / camera.fx, -3.2 * z / camera.fy, 0)
        let match = try XCTUnwrap(ObjectPlaneTracking.align(plane, source: reference, target: .init(current),
                                      sourceCamera: camera, targetCamera: camera, sourceToTarget: guess))
        XCTAssertEqual(match.x, pixel.x + 4.3, accuracy: 0.12)
        XCTAssertEqual(match.y, pixel.y - 2.5, accuracy: 0.12)
        let flat = try XCTUnwrap(VisualFeatureTracking.Image(width: width, height: height,
                                 pixels: [Float](repeating: 80, count: width * height)))
        XCTAssertNil(ObjectPlaneTracking.align(plane, source: flat, target: .init(flat),
                       sourceCamera: camera, targetCamera: camera, sourceToTarget: guess))
    }

    func testConnectedMotionAndMissingMaskCannotRebaseObjectGauge() throws {
        let tracker = ObjectVisualTracker()
        let z = 0.35
        let knownMask = (0..<width * height).map { i in
            let x = i % width, y = i / width
            return x > 15 && x < width - 15 && y > 15 && y < height - 15
        }
        let missingMask = [Bool](repeating: false, count: width * height)
        func frame(_ i: Int, acceptedMask: Bool, hasDepth: Bool) throws -> ObjectVisualTracker.Frame {
            let rgb = try image(xShift: Double(i) * 1.6, yShift: 0, gain: 1 + Double(i) * 0.02)
            return .init(time: Double(i) * 0.1, image: rgb, depthAt: { _ in hasDepth ? z : nil },
                         mask: acceptedMask ? knownMask : missingMask, camera: camera)
        }
        XCTAssertNil(tracker.process(try frame(0, acceptedMask: false, hasDepth: true)))
        XCTAssertNil(tracker.process(try frame(1, acceptedMask: true, hasDepth: false)))
        let first = try XCTUnwrap(tracker.process(frame(2, acceptedMask: true, hasDepth: true)))
        XCTAssertTrue(first.initialized)
        XCTAssertEqual(first.objectToCamera.translation, .zero)
        for i in 3...10 {
            let hasDepth = i != 6
            let result = try XCTUnwrap(tracker.process(frame(i, acceptedMask: true, hasDepth: hasDepth)), "frame \(i)")
            XCTAssertFalse(result.initialized)
            XCTAssertGreaterThanOrEqual(result.featureInliers, 12)
            XCTAssertEqual(result.objectToCamera.translation.x, Double(i - 2) * 1.6 * z / camera.fx,
                           accuracy: 0.002)
            XCTAssertEqual(result.objectToCamera.translation.z, 0, accuracy: 0.002)
            if !hasDepth { XCTAssertEqual(result.depthObservations, 0) }
        }
        XCTAssertNil(tracker.process(try frame(10, acceptedMask: true, hasDepth: true)))
        XCTAssertNil(tracker.process(try frame(12, acceptedMask: false, hasDepth: true)))
        XCTAssertNil(tracker.process(try frame(16, acceptedMask: true, hasDepth: true)))
        XCTAssertTrue(tracker.continuityLost)
        XCTAssertNil(tracker.process(try frame(17, acceptedMask: true, hasDepth: true)))
    }
}
