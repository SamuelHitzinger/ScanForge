import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class CoverageFrameJoinTests: XCTestCase {
    func testResultCanArriveBeforeAdmittedDepth() {
        var join = CoverageFrameJoin<String, String>()
        join.schedule(at: 10)
        join.attach(result: "mask", at: 10)
        XCTAssertNil(join.takeReady())
        join.attach(frame: "stored RGB and its depth", at: 10)
        let pair = join.takeReady()
        XCTAssertEqual(pair?.time, 10)
        XCTAssertEqual(pair?.result, "mask")
        XCTAssertEqual(pair?.frame, "stored RGB and its depth")
        XCTAssertNil(join.takeReady())
    }

    func testNoPairForUnrecordedOrStaleFrame() {
        var join = CoverageFrameJoin<Int, Bool>()
        join.schedule(at: 20)
        join.attach(result: true, at: 20)
        join.attach(frame: 1, at: 20.001)
        XCTAssertNil(join.takeReady())
        join.prune(at: 20.751)
        join.attach(frame: 2, at: 20)
        XCTAssertNil(join.takeReady())
        XCTAssertEqual(join.expired, 1)
        XCTAssertEqual(join.unmatched, 2)
    }

    func testNewerCompleteFrameSupersedesIncompleteOlderOne() {
        var join = CoverageFrameJoin<Int, Bool>()
        join.schedule(at: 30)
        join.schedule(at: 30.1)
        join.attach(frame: 2, at: 30.1)
        join.attach(result: false, at: 30.1) // Rejected segmentation is still a completed result.
        XCTAssertEqual(join.takeReady()?.time, 30.1)
        XCTAssertEqual(join.superseded, 1)
        join.attach(frame: 1, at: 30)
        join.attach(result: true, at: 30)
        XCTAssertNil(join.takeReady())
    }

    func testBoundedAndMonotonicAdmission() {
        var join = CoverageFrameJoin<Int, Bool>()
        for i in 0..<100 { join.schedule(at: Double(i) / 1000) }
        XCTAssertEqual(join.count, 8)
        XCTAssertEqual(join.expired, 92)
        join.schedule(at: .nan)
        join.schedule(at: .infinity)
        join.schedule(at: 0.01)
        join.schedule(at: 0.099)
        XCTAssertEqual(join.count, 8)
        XCTAssertFalse(join.contains(0.01))
        join.clear()
        XCTAssertEqual(join.count, 0)
    }
}
