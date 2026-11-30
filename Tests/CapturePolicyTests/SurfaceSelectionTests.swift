import Foundation
import XCTest
#if canImport(CoreGraphics)
import CoreGraphics
#endif

#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class SurfaceSelectionTests: XCTestCase {
    func testAShortDragIsNotARegion() {
        let view = CGSize(width: 400, height: 800)
        XCTAssertNil(SurfaceSelection.displayCorners(start: CGPoint(x: 100, y: 100), end: CGPoint(x: 105, y: 400), viewSize: view))
        let corners = SurfaceSelection.displayCorners(start: CGPoint(x: 100, y: 100), end: CGPoint(x: 300, y: 400), viewSize: view)
        XCTAssertEqual(corners?.count, 4)
        XCTAssertEqual(corners?[2], CGPoint(x: 300, y: 400))
    }

    func testCornersAreOrderedAndANonConvexOrDegenerateShapeIsRefused() throws {
        let square = [CGPoint(x: 0.2, y: 0.2), CGPoint(x: 0.8, y: 0.8), CGPoint(x: 0.8, y: 0.2), CGPoint(x: 0.2, y: 0.8)]
        let ordered = try XCTUnwrap(SurfaceSelection.ordered(square))
        XCTAssertEqual(SurfaceSelection.area(ordered), 0.36, accuracy: 1e-9)
        XCTAssertNil(SurfaceSelection.ordered([CGPoint(x: 0.2, y: 0.2), CGPoint(x: 0.3, y: 0.3), CGPoint(x: 0.4, y: 0.4),
                                               CGPoint(x: 0.5, y: 0.5)]))
        XCTAssertNil(SurfaceSelection.ordered([CGPoint(x: 0.2, y: 0.2), CGPoint(x: 0.21, y: 0.2), CGPoint(x: 0.21, y: 0.21),
                                               CGPoint(x: 0.2, y: 0.21)]))                  // too small
        XCTAssertNil(SurfaceSelection.ordered([CGPoint(x: -0.1, y: 0.2), CGPoint(x: 0.8, y: 0.2), CGPoint(x: 0.8, y: 0.8),
                                               CGPoint(x: 0.2, y: 0.8)]))                   // outside the image
    }

    func testCornersFollowTheTrackedBox() throws {
        let corners = [CGPoint(x: 0.3, y: 0.3), CGPoint(x: 0.6, y: 0.32), CGPoint(x: 0.58, y: 0.6), CGPoint(x: 0.32, y: 0.58)]
        let box = SurfaceSelection.boundingBox(corners)
        let relative = try XCTUnwrap(SurfaceSelection.relative(corners, to: box))
        let moved = box.offsetBy(dx: 0.05, dy: -0.02)
        let placed = try XCTUnwrap(SurfaceSelection.place(relative, in: moved))
        for (a, b) in zip(corners, placed) {
            XCTAssertEqual(b.x, a.x + 0.05, accuracy: 1e-9)
            XCTAssertEqual(b.y, a.y - 0.02, accuracy: 1e-9)
        }
        XCTAssertNil(SurfaceSelection.place(relative, in: box.offsetBy(dx: 0.6, dy: 0)))     // left the image
    }

    func testThePlaneOfATiltedTableIsFoundTowardsTheCamera() throws {
        // A plane n.x = d seen by a 160 x 120 depth grid; K given for a 640 x 480 reference (pixel-corner origin).
        let width = 160, height = 120
        let K: [Double] = [500, 0, 320, 0, 500, 240, 0, 0, 1]
        let n = SIMD3<Double>(0.0, -0.5, -0.8660254)            // tilted 30 degrees, facing the camera
        let d = -0.4
        let fx = 500.0 / 4, cx = 320.0 / 4 - 0.5, cy = 240.0 / 4 - 0.5
        var depth = [Float](repeating: 0, count: width * height)
        for y in 0..<height {
            for x in 0..<width {
                let ray = SIMD3<Double>((Double(x) - cx) / fx, (Double(y) - cy) / fx, 1)
                let z = d / (n * ray).sum()
                // a 2 cm box standing on a corner of the region: outliers RANSAC must ignore
                depth[y * width + x] = Float(x > 60 && x < 75 && y > 50 && y < 60 ? z - 0.02 : z)
            }
        }
        let corners = [CGPoint(x: 0.25, y: 0.25), CGPoint(x: 0.75, y: 0.25), CGPoint(x: 0.75, y: 0.75), CGPoint(x: 0.25, y: 0.75)]
        let plane = try XCTUnwrap(SurfaceSelection.planeFit(depth: depth, width: width, height: height, corners: corners,
                                                             K: K, reference: (640, 480)))
        XCTAssertEqual(plane.normal[0], n.x, accuracy: 1e-3)
        XCTAssertEqual(plane.normal[1], n.y, accuracy: 1e-3)
        XCTAssertEqual(plane.normal[2], n.z, accuracy: 1e-3)
        XCTAssertEqual(plane.offset, d, accuracy: 1e-3)
        XCTAssertLessThan(plane.rms, 1e-4)
        XCTAssertGreaterThan(plane.inlierFraction, 0.9)
        XCTAssertLessThan(plane.inlierFraction, 1.0)
    }

    func testTheRequestIsOneRectangleOnTheRecordedFrame() throws {
        let corners = [CGPoint(x: 0.2, y: 0.25), CGPoint(x: 0.8, y: 0.22), CGPoint(x: 0.78, y: 0.75), CGPoint(x: 0.22, y: 0.78)]
        let plane = SurfaceSelection.Plane(normal: [0, 0, -1], offset: -0.4, rms: 0.002, inlierFraction: 0.95, points: 900)
        let request = try XCTUnwrap(SurfaceSelection.scanRequest(frameID: 4, time: 2.5, corners: corners, plane: plane))
        XCTAssertEqual(request["mode"] as? String, "surface")
        XCTAssertEqual((request["target"] as? [String: Any])?["kind"] as? String, "static_world")
        XCTAssertEqual((request["tracking"] as? [String: Any])?["source"] as? String, "static_world")
        let selection = try XCTUnwrap((request["selections"] as? [[String: Any]])?.first)
        XCTAssertEqual(selection["kind"] as? String, "rectangle")
        XCTAssertEqual(selection["frame_id"] as? Int, 4)
        XCTAssertEqual(selection["scope"] as? String, "region")
        XCTAssertEqual(selection["roles"] as? [String], ["tracking", "output"])
        let geometry = try XCTUnwrap(selection["geometry"] as? [String: Any])
        XCTAssertEqual((geometry["corners"] as? [[Double]])?.count, 4)
        XCTAssertEqual((geometry["plane"] as? [String: Any])?["offset_m"] as? Double, -0.4)
        XCTAssertTrue(SurfaceSelection.inside(SurfaceSelection.seedPoint(corners), corners))
        XCTAssertNotNil(try JSONSerialization.data(withJSONObject: request))
        let bare = try XCTUnwrap(SurfaceSelection.scanRequest(frameID: 4, time: 2.5, corners: corners, plane: nil))
        let bareGeometry = (bare["selections"] as? [[String: Any]])?.first?["geometry"] as? [String: Any]
        XCTAssertNil(bareGeometry?["plane"])
        XCTAssertNil(SurfaceSelection.scanRequest(frameID: -1, time: 2.5, corners: corners, plane: nil))
    }
}
