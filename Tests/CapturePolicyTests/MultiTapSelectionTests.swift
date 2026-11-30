import Foundation
import XCTest
#if canImport(CoreGraphics)
import CoreGraphics
#endif

#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class MultiTapSelectionTests: XCTestCase {
    func testOneObjectNeedsNoRequest() {
        XCTAssertNil(MultiTapSelection.scanRequest(frameID: 12, time: 3.5, points: [CGPoint(x: 0.5, y: 0.5)], prompt: nil))
    }

    func testRequestListsEveryTapOnTheSeedFrameWithTheSeedFirst() throws {
        let points = [CGPoint(x: 0.25, y: 0.5), CGPoint(x: 0.75, y: 0.25)]
        let request = try XCTUnwrap(MultiTapSelection.scanRequest(frameID: 12, time: 3.5, points: points, prompt: "cup"))
        XCTAssertEqual(request["schema"] as? String, "scanforge-scan-request-v1")
        XCTAssertEqual(request["mode"] as? String, "normal_object")
        XCTAssertEqual((request["target"] as? [String: Any])?["kind"] as? String, "rigid_object")
        XCTAssertEqual((request["tracking"] as? [String: Any])?["source"] as? String, "selections")
        let selections = try XCTUnwrap(request["selections"] as? [[String: Any]])
        XCTAssertEqual(selections.count, 2)
        XCTAssertEqual(selections.map { $0["id"] as? String }, ["s1", "s2"])
        XCTAssertEqual(selections.map { $0["frame_id"] as? Int }, [12, 12])
        XCTAssertEqual(selections.map { $0["t"] as? Double }, [3.5, 3.5])
        XCTAssertEqual((selections[0]["geometry"] as? [String: Any])?["point"] as? [Double], [0.25, 0.5])
        XCTAssertEqual((selections[1]["geometry"] as? [String: Any])?["point"] as? [Double], [0.75, 0.25])
        XCTAssertEqual(selections[0]["prompt"] as? String, "cup")
        XCTAssertNil(selections[1]["prompt"])
        for selection in selections {
            XCTAssertEqual(selection["kind"] as? String, "tap")
            XCTAssertEqual(selection["roles"] as? [String], ["tracking", "output"])
            XCTAssertEqual(selection["scope"] as? String, "whole_object")
            XCTAssertEqual(selection["image_revision"] as? String, "native-v1")
        }
        let groups = try XCTUnwrap(request["calibration_groups"] as? [[String: Any]])
        XCTAssertEqual(groups.count, 1)
        XCTAssertEqual(groups[0]["frames"] as? String, "all")
        XCTAssertTrue(JSONSerialization.isValidJSONObject(request))
    }

    func testInvalidInputsGiveNoRequest() {
        let two = [CGPoint(x: 0.25, y: 0.5), CGPoint(x: 0.75, y: 0.25)]
        XCTAssertNil(MultiTapSelection.scanRequest(frameID: -1, time: 1, points: two, prompt: nil))
        XCTAssertNil(MultiTapSelection.scanRequest(frameID: 1, time: .nan, points: two, prompt: nil))
        XCTAssertNil(MultiTapSelection.scanRequest(frameID: 1, time: 1, points: [two[0], CGPoint(x: 1.2, y: 0.5)], prompt: nil))
        let many = (0..<9).map { CGPoint(x: 0.05 + 0.1 * Double($0), y: 0.5) }
        XCTAssertNil(MultiTapSelection.scanRequest(frameID: 1, time: 1, points: many, prompt: nil))
        XCTAssertNotNil(MultiTapSelection.scanRequest(frameID: 1, time: 1, points: Array(many.prefix(8)), prompt: nil))
    }

    func testTapInsideAnAddedBoxRemovesThatObject() {
        let boxes = [CGRect(x: 0.1, y: 0.1, width: 0.2, height: 0.2), CGRect(x: 0.15, y: 0.15, width: 0.2, height: 0.2)]
        XCTAssertEqual(MultiTapSelection.hit(CGPoint(x: 0.2, y: 0.2), boxes: boxes), 1)   // the last drawn wins
        XCTAssertEqual(MultiTapSelection.hit(CGPoint(x: 0.12, y: 0.12), boxes: boxes), 0)
        XCTAssertNil(MultiTapSelection.hit(CGPoint(x: 0.8, y: 0.8), boxes: boxes))
        XCTAssertTrue(MultiTapSelection.canAdd(added: 6))
        XCTAssertFalse(MultiTapSelection.canAdd(added: 7))
    }

    func testASingleTapStatesSmallOrLargeMode() throws {
        let point = [CGPoint(x: 0.5, y: 0.5)]
        XCTAssertNil(MultiTapSelection.scanRequest(frameID: 3, time: 1, points: point, prompt: nil))
        for mode in ["small_object", "large_object"] {
            let request = try XCTUnwrap(MultiTapSelection.scanRequest(frameID: 3, time: 1, points: point, prompt: "screw",
                                                                      mode: mode))
            XCTAssertEqual(request["mode"] as? String, mode)
            XCTAssertEqual((request["selections"] as? [[String: Any]])?.count, 1)
        }
        XCTAssertNil(MultiTapSelection.scanRequest(frameID: 3, time: 1, points: point, prompt: nil, mode: "scene"))
    }
}
