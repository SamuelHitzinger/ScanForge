import XCTest
@testable import ScanForge

final class HandheldDistanceTests: XCTestCase {
    func testPublishedDistanceExpiresWithoutAnotherCallback() {
        var state = HandheldFeedback.State()
        state.distance = 0.25
        state.distanceExpiresAt = 10.15
        XCTAssertEqual(state.freshDistance(at: 10.14), 0.25)
        XCTAssertNil(state.freshDistance(at: 10.15))
        XCTAssertNil(state.freshDistance(at: 12)) // A stalled camera cannot keep a reading alive.
        state.distanceExpiresAt = nil
        XCTAssertEqual(state.freshDistance(at: 12), 0.25) // Separate legacy front/ARKit policy.
        state = HandheldFeedback.State()
        XCTAssertNil(state.freshDistance(at: 12))
    }
}
