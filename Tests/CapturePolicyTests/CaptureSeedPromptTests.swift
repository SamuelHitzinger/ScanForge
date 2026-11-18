import Foundation
import XCTest
#if canImport(CoreGraphics)
import CoreGraphics
#endif

#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class CaptureSeedPromptTests: XCTestCase {
    func testInstanceBoxCornersPrecedeTheRecordedTap() throws {
        let prompt = try XCTUnwrap(CaptureSeedPrompt(
            tap: CGPoint(x: 0.5, y: 0.375),
            instanceROI: CGRect(x: 0.25, y: 0.125, width: 0.5, height: 0.5)))
        XCTAssertEqual(prompt.labels, [2, 3, 1])
        XCTAssertEqual(prompt.coordinates, [255.5, 127.5, 767.5, 639.5, 511.5, 383.5])
        XCTAssertEqual(prompt.provenance, "tap_roi")
    }

    func testCoordinatesClampAtImageEdges() throws {
        let prompt = try XCTUnwrap(CaptureSeedPrompt(
            tap: CGPoint(x: 1, y: 0),
            instanceROI: CGRect(x: 0.75, y: -0.25, width: 0.5, height: 0.5)))
        XCTAssertEqual(prompt.coordinates, [767.5, 0, 1023, 255.5, 1023, 0])
        XCTAssertEqual(prompt.labels, [2, 3, 1])
    }

    func testNoVisionInstanceUsesOnlyTheTap() throws {
        let prompt = try XCTUnwrap(CaptureSeedPrompt(tap: CGPoint(x: 0.5, y: 0.5), instanceROI: nil))
        XCTAssertEqual(prompt.labels, [1])
        XCTAssertEqual(prompt.coordinates, [511.5, 511.5])
        XCTAssertEqual(prompt.provenance, "tap")
    }

    func testInvalidBoxesUseOnlyTheTap() throws {
        let tap = CGPoint(x: 0.5, y: 0.5)
        let boxes = [CGRect.null, CGRect(x: 0.5, y: 0.5, width: 0, height: 0.5),
                     CGRect(x: 0.8, y: 0.5, width: 0.1, height: 0.1),
                     CGRect(x: 0.5, y: 0.5, width: CGFloat.infinity, height: 0.5),
                     CGRect(x: 0.5, y: 0.5, width: -0.25, height: 0.5)]
        for box in boxes {
            XCTAssertEqual(try XCTUnwrap(CaptureSeedPrompt(tap: tap, instanceROI: box)).labels, [1])
        }
        XCTAssertNil(CaptureSeedPrompt(tap: CGPoint(x: CGFloat.nan, y: 0.5), instanceROI: nil))
    }
}
