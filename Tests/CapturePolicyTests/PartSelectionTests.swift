import Foundation
import XCTest
#if canImport(CoreGraphics)
import CoreGraphics
#endif

#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class PartSelectionTests: XCTestCase {
    private func circle(_ centre: CGPoint, radius: CGFloat, count: Int = 60) -> [CGPoint] {
        (0..<count).map { k in
            let a = 2 * Double.pi * Double(k) / Double(count)
            return CGPoint(x: centre.x + radius * CGFloat(cos(a)), y: centre.y + radius * CGFloat(sin(a)))
        }
    }

    func testADrawnLoopIsSimplifiedAndKept() throws {
        let loop = try XCTUnwrap(PartSelection.loop(circle(CGPoint(x: 0.5, y: 0.5), radius: 0.1)))
        XCTAssertGreaterThanOrEqual(loop.count, 8)
        XCTAssertLessThan(loop.count, 60)
        XCTAssertEqual(SurfaceSelection.area(loop), Double.pi * 0.01, accuracy: 0.003)
    }

    func testStrokesThatAreNoLoopAreRefused() {
        XCTAssertNil(PartSelection.loop([CGPoint(x: 0.1, y: 0.1), CGPoint(x: 0.5, y: 0.5)]))                // a line
        XCTAssertNil(PartSelection.loop(circle(CGPoint(x: 0.5, y: 0.5), radius: 0.005)))                     // a dot
        let figureEight = [CGPoint(x: 0.2, y: 0.2), CGPoint(x: 0.6, y: 0.6), CGPoint(x: 0.6, y: 0.2), CGPoint(x: 0.2, y: 0.6)]
        XCTAssertTrue(PartSelection.selfIntersecting(figureEight))
        XCTAssertNil(PartSelection.loop(figureEight, tolerance: 0))
        let square = [CGPoint(x: 0.2, y: 0.2), CGPoint(x: 0.6, y: 0.2), CGPoint(x: 0.6, y: 0.6), CGPoint(x: 0.2, y: 0.6)]
        XCTAssertFalse(PartSelection.selfIntersecting(square))
        XCTAssertFalse(PartSelection.selfIntersecting(Array(square.prefix(3))))
    }

    func testTheRequestIsATrackingTapAndOutputLassos() throws {
        let part = circle(CGPoint(x: 0.6, y: 0.5), radius: 0.08)
        let request = try XCTUnwrap(PartSelection.scanRequest(frameID: 9, time: 3.0, tap: CGPoint(x: 0.5, y: 0.5),
                                                              prompt: "bike", parts: [part], mode: "large_object"))
        XCTAssertEqual(request["mode"] as? String, "large_object")
        let selections = try XCTUnwrap(request["selections"] as? [[String: Any]])
        XCTAssertEqual(selections.count, 2)
        XCTAssertEqual(selections[0]["kind"] as? String, "tap")
        XCTAssertEqual(selections[0]["roles"] as? [String], ["tracking"])
        XCTAssertEqual(selections[0]["prompt"] as? String, "bike")
        XCTAssertEqual(selections[1]["kind"] as? String, "lasso")
        XCTAssertEqual(selections[1]["roles"] as? [String], ["output"])
        XCTAssertEqual(selections[1]["scope"] as? String, "part")
        XCTAssertEqual(selections[1]["frame_id"] as? Int, 9)
        XCTAssertNotNil(try JSONSerialization.data(withJSONObject: request))
        XCTAssertNil(PartSelection.scanRequest(frameID: 9, time: 3, tap: CGPoint(x: 0.5, y: 0.5), prompt: nil, parts: []))
        XCTAssertNil(PartSelection.scanRequest(frameID: 9, time: 3, tap: CGPoint(x: 0.5, y: 0.5), prompt: nil,
                                               parts: [part], mode: "surface"))
    }
}
