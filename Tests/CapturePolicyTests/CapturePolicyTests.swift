import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class CapturePolicyTests: XCTestCase {
    func testPairedRatesAndFractionalFallback() {
        typealias R = CapturePolicy.RateRange
        XCTAssertEqual(CapturePolicy.pairedRate(rgb: [R(minimum: 1, maximum: 60)], depth: [R(minimum: 15, maximum: 30)]), 30)
        XCTAssertEqual(CapturePolicy.pairedRate(rgb: [R(minimum: 29.97, maximum: 29.97)], depth: [R(minimum: 1, maximum: 30)]), 29.97)
        XCTAssertNil(CapturePolicy.pairedRate(rgb: [R(minimum: 60, maximum: 60)], depth: [R(minimum: 15, maximum: 30)]))
        XCTAssertNil(CapturePolicy.pairedRate(rgb: [R(minimum: 15, maximum: 30)], depth: []))
        XCTAssertEqual(CapturePolicy.pairedRate(rgb: [R(minimum: 15, maximum: 30)], depth: [], allowUnreportedDepthRanges: true), 30)
        XCTAssertEqual(CapturePolicy.pairedRate(rgb: [R(minimum: 15, maximum: 24)], depth: [R(minimum: 10, maximum: 20)]), 20)
    }
    func testFormatClassAndDeterministicNonbinnedTie() {
        typealias F = CapturePolicy.FormatCandidate
        let formats = [F(index: 4, width: 1920, height: 1440, binned: true, rate: 30),
            F(index: 3, width: 1920, height: 1440, binned: false, rate: 30),
            F(index: 2, width: 4032, height: 3024, binned: false, rate: 30)]
        XCTAssertEqual(CapturePolicy.preferredFormat(formats), 3)
        XCTAssertEqual(CapturePolicy.preferredFormat(Array(formats.reversed())), 3)
        XCTAssertEqual(CapturePolicy.preferredFormat([formats[0]]), 4)
        XCTAssertNil(CapturePolicy.preferredFormat([]))
    }
    func testExposureClampAndDefault() {
        XCTAssertNil(CaptureExposurePolicy.legacy.ceiling(minimum: 0.001, maximum: 1))
        XCTAssertEqual(CaptureExposurePolicy.cap8.ceiling(minimum: 0.01, maximum: 1), 0.01)
        XCTAssertEqual(CaptureExposurePolicy.cap4.ceiling(minimum: 0.001, maximum: 0.003), 0.003)
        XCTAssertNil(CaptureExposurePolicy.cap8.ceiling(minimum: -1, maximum: 1))
    }
    func testSettleResetsStabilityAndTimesOut() {
        var s = CapturePolicy.Settle(started: 0)
        XCTAssertEqual(s.observe(at: 0.5, adjusting: false), .waiting)
        XCTAssertEqual(s.observe(at: 1.9, adjusting: true), .waiting)
        XCTAssertEqual(s.observe(at: 2, adjusting: false), .waiting)
        XCTAssertEqual(s.observe(at: 2.31, adjusting: false), .ready)
        var timeout = CapturePolicy.Settle(started: 0)
        XCTAssertEqual(timeout.observe(at: 5, adjusting: true), .timedOut)
        // Seed work before the observation window does not consume the settle window.
        var afterSlowSeed = CapturePolicy.Settle(started: 12)
        XCTAssertEqual(afterSlowSeed.observe(at: 12, adjusting: false), .waiting)
        XCTAssertEqual(afterSlowSeed.observe(at: 14.1, adjusting: false), .ready)
    }
    func testLockReadbackAndCeiling() {
        XCTAssertTrue(CapturePolicy.lockVerified(focus: true, exposure: true, whiteBalance: true, adjusting: false, duration: 0.008, ceiling: 0.008))
        XCTAssertFalse(CapturePolicy.lockVerified(focus: true, exposure: true, whiteBalance: true, adjusting: false, duration: 0.03, ceiling: 0.008))
        XCTAssertFalse(CapturePolicy.lockVerified(focus: true, exposure: true, whiteBalance: true, adjusting: true, duration: 0.004, ceiling: nil))
    }
    func testBudgetCoversPendingAndQueuedWithoutReleasingOnTransfer() {
        var budget = CapturePolicy.PayloadBudget()
        let chunk = 10 * 1024 * 1024
        XCTAssertTrue(budget.reserve(chunk)) // pending
        XCTAssertTrue(budget.reserve(chunk)) // previous chunk queued; new pending
        XCTAssertEqual(budget.bytes, 2 * chunk)
        XCTAssertFalse(budget.reserve(64 * 1024 * 1024))
        budget.release(chunk) // queued write finishes
        XCTAssertTrue(budget.reserve(54 * 1024 * 1024))
        XCTAssertFalse(budget.reserve(1))
    }
}
