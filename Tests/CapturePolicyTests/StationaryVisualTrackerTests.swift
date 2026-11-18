import Foundation
import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class StationaryVisualTrackerTests: XCTestCase {
    func testTexturedPlaneKeepsPoseThroughMissingDepthWithoutGeometry() throws {
        let width = 176, height = 128
        let camera = StationaryVisualTracker.Camera(fx: 150, fy: 150, cx: 87.5, cy: 63.5)
        let rotation = StationaryVisualTracker.Pose.identity.rotation
        let metres = 0.60
        var rng: UInt64 = 47
        let noise = (0..<(width*height)).map { _ -> Float in
            rng = rng &* 6364136223846793005 &+ 1
            return Float((rng >> 32) & 0xff)
        }
        let plane = (0..<height).flatMap { y in
            (0..<width).map { x -> Float in
                var sum: Float = 0
                for dy in -1...1 {
                    for dx in -1...1 {
                        sum += noise[min(height-1, max(0, y+dy))*width + min(width-1, max(0, x+dx))]
                    }
                }
                return sum/9
            }
        }
        var tracker = StationaryVisualTracker(revisitsEnabled: false)
        var uninitialized = StationaryVisualTracker(revisitsEnabled: false)
        for frame in 0..<14 {
            let shift = frame*2
            let pixels = (0..<height).flatMap { y in (0..<width).map { x in plane[y*width+min(width-1, x+shift)] } }
            let image = try XCTUnwrap(StationaryVisualTracker.Image(width: width, height: height, pixels: pixels))
            let hasDepth = frame < 4 || frame >= 12
            let result = try XCTUnwrap(tracker.process(time: Double(frame)/10, image: image, camera: camera,
                opticalToMotion: rotation, hasCoverageDepth: hasDepth, depthAt: { _ in hasDepth ? metres : nil }))
            XCTAssertEqual(result.geometryAvailable, hasDepth)
            XCTAssertEqual(result.mode, hasDepth ? .rgbd : .mappedRGB)
            XCTAssertEqual(result.pose.translation.x, -Double(shift)*metres/camera.fx, accuracy: 0.002)
            XCTAssertNil(uninitialized.process(time: Double(frame)/10, image: image, camera: camera,
                opticalToMotion: rotation, hasCoverageDepth: false, depthAt: { _ in nil }))
        }
    }

    func testDepthLookupUsesBothPinholeGridsAndRejectsEdges() throws {
        let rgb = StationaryVisualTracker.Camera(fx: 40, fy: 40, cx: 4, cy: 4)
        let lidar = StationaryVisualTracker.Camera(fx: 20, fy: 20, cx: 1, cy: 1)
        var z: [Float] = [0.4, 0.4, 0.4, 0.4, 1, 1, 0.4, 1, 1.006]
        func lookup() -> StationaryImageDepth? {
            StationaryImageDepth(width: 3, height: 3, packedDepth: z.withUnsafeBytes { Data($0) },
                                 rgb: rgb, depth: lidar, lens: nil)
        }
        let resolver = try XCTUnwrap(lookup())
        // At RGB (5,5) this lands at raw depth (1.5,1.5), not a resized RGB pixel.
        XCTAssertEqual(try XCTUnwrap(resolver.axial(at: SIMD2(5, 5))), 4/(3 + 1/1.006), accuracy: 1e-6)
        XCTAssertNil(resolver.axial(at: SIMD2(3, 3)))
        z[8] = .nan
        XCTAssertNil(try XCTUnwrap(lookup()).axial(at: SIMD2(5, 5)))
    }

    func testObjectDepthGateUsesBoundedRangeAndOwnSpan() throws {
        let camera = StationaryVisualTracker.Camera(fx: 20, fy: 20, cx: 0, cy: 0)
        let values: [Float] = [0.3, 0.3, 0.3, 0.31]
        let data = values.withUnsafeBytes { Data($0) }
        let stationary = try XCTUnwrap(StationaryImageDepth(width: 2, height: 2, packedDepth: data,
            rgb: camera, depth: camera, lens: nil))
        let object = try XCTUnwrap(StationaryImageDepth(width: 2, height: 2, packedDepth: data,
            rgb: camera, depth: camera, lens: nil, poseRangeM: 0.1...0.6, maximumDepthSpanM: 0.012))
        XCTAssertNil(stationary.axial(at: SIMD2(0.5, 0.5)))
        XCTAssertEqual(try XCTUnwrap(object.axial(at: SIMD2(0.5, 0.5))), 4 / (3 / 0.3 + 1 / 0.31), accuracy: 1e-6)
        let far = [Float](repeating: 0.7, count: 4).withUnsafeBytes { Data($0) }
        XCTAssertNil(try XCTUnwrap(StationaryImageDepth(width: 2, height: 2, packedDepth: far,
            rgb: camera, depth: camera, lens: nil, poseRangeM: 0.1...0.6, maximumDepthSpanM: 0.012)).axial(at: SIMD2(0.5, 0.5)))
    }
}
