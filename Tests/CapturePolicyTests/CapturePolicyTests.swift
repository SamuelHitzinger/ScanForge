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
    func testFullResolutionIsExactOrNothing() {
        typealias F = CapturePolicy.FormatCandidate
        let formats = [F(index: 31, width: 1920, height: 1440, binned: false, rate: 30),
            F(index: 44, width: 4032, height: 3024, binned: false, rate: 30),
            F(index: 43, width: 4032, height: 3024, binned: true, rate: 30),
            F(index: 39, width: 3840, height: 2160, binned: false, rate: 30)]
        XCTAssertEqual(CapturePolicy.preferredFormat(formats, resolution: .standard), 31)
        XCTAssertEqual(CapturePolicy.preferredFormat(formats, resolution: .full), 44)
        // Never another size for the full arm, and never a rate other than 30 fps.
        XCTAssertNil(CapturePolicy.preferredFormat([formats[0], formats[3]], resolution: .full))
        XCTAssertNil(CapturePolicy.preferredFormat([F(index: 1, width: 4032, height: 3024, binned: false, rate: 24)], resolution: .full))
        XCTAssertNil(CapturePolicy.preferredFormat([formats[2]], resolution: .full))            // binned only: refused
        XCTAssertEqual(CaptureResolution.standard.rawValue, "1920x1440")
        XCTAssertEqual(CaptureResolution.full.width * 3, CaptureResolution.full.height * 4)
    }
    func testMovingTooFastIsResolutionIndependent() {
        typealias W = CaptureWarnings
        let exposure = 0.008
        // The same physical motion: flow scales with the image width, so the share of the width is the same.
        let flow1920 = 1.2 * W.maxBlurWidthFraction * 1920 / exposure
        XCTAssertTrue(W.Motion(flowPxPerSecond: flow1920, gyroRadPerSecond: nil, exposureSeconds: exposure, imageWidth: 1920, sharpnessRatio: nil).blur)
        XCTAssertTrue(W.Motion(flowPxPerSecond: flow1920 * 2.1, gyroRadPerSecond: nil, exposureSeconds: exposure, imageWidth: 4032, sharpnessRatio: nil).blur)
        XCTAssertFalse(W.Motion(flowPxPerSecond: flow1920, gyroRadPerSecond: nil, exposureSeconds: exposure, imageWidth: 4032, sharpnessRatio: nil).blur)
        // Gyro counts as rotation during the exposure: 1.1 rad/s at 8 ms is fine, 0.6 rad/s at 30 ms is not.
        XCTAssertFalse(W.Motion(flowPxPerSecond: nil, gyroRadPerSecond: 1.1, exposureSeconds: 0.008, imageWidth: 1920, sharpnessRatio: nil).gyro)
        XCTAssertTrue(W.Motion(flowPxPerSecond: nil, gyroRadPerSecond: 0.6, exposureSeconds: 0.030, imageWidth: 1920, sharpnessRatio: nil).gyro)
        XCTAssertTrue(W.Motion(flowPxPerSecond: nil, gyroRadPerSecond: nil, exposureSeconds: nil, imageWidth: 1920, sharpnessRatio: 0.3).sharpness)
        let nothing = W.Motion(flowPxPerSecond: -5, gyroRadPerSecond: .nan, exposureSeconds: 0, imageWidth: 1920, sharpnessRatio: .nan)
        XCTAssertFalse(nothing.blur || nothing.gyro || nothing.sharpness)
    }
    func testTooCloseUsesTheLensMinimumFocusAndAHalfSecondMedian() {
        XCTAssertEqual(CaptureWarnings.nearLimit(minimumFocusMetres: 0.2), 0.21, accuracy: 1e-12)
        XCTAssertEqual(CaptureWarnings.nearLimit(minimumFocusMetres: nil), CaptureWarnings.fallbackNearMetres)
        var m = CaptureWarnings.Monitor()
        XCTAssertFalse(m.distance(0.25, minimumFocusMetres: 0.2, at: 0))
        XCTAssertFalse(m.distance(0.18, minimumFocusMetres: 0.2, at: 0.1))      // one close reading: median still far
        XCTAssertTrue(m.distance(0.19, minimumFocusMetres: 0.2, at: 0.2))       // median of 0.25, 0.18, 0.19 = 0.19
        XCTAssertTrue(m.distance(nil, minimumFocusMetres: 0.2, at: 0.5))        // shown at least 0.5 s
        XCTAssertFalse(m.distance(0.30, minimumFocusMetres: 0.2, at: 1.5))      // the window moved on
    }
    func testWarningsHoldBeforeShowingAndStayShownBriefly() {
        typealias W = CaptureWarnings
        let fast = W.Motion(flowPxPerSecond: 800, gyroRadPerSecond: nil, exposureSeconds: 0.01, imageWidth: 1920, sharpnessRatio: 0.1)
        let calm = W.Motion(flowPxPerSecond: nil, gyroRadPerSecond: nil, exposureSeconds: nil, imageWidth: 1920, sharpnessRatio: 0.9)
        var m = W.Monitor()
        XCTAssertFalse(m.motion(fast, at: 10))
        XCTAssertFalse(m.motion(fast, at: 10 + W.holdSeconds / 2))                // a short burst never shows
        XCTAssertTrue(m.motion(fast, at: 10 + W.holdSeconds))
        XCTAssertTrue(m.motion(calm, at: 10 + W.holdSeconds + 0.1))              // stays for the minimum time
        XCTAssertFalse(m.motion(calm, at: 10 + W.holdSeconds + W.minimumShowSeconds + 0.01))
        var burst = W.Monitor()
        XCTAssertFalse(burst.motion(fast, at: 0))
        XCTAssertFalse(burst.motion(calm, at: 0.1))
        XCTAssertFalse(burst.motion(fast, at: 0.2))                                // the hold restarts after a calm frame
    }
    func testExposureClampAndDefault() {
        XCTAssertNil(CaptureExposurePolicy.automatic.requestedSeconds)
        XCTAssertNil(CaptureExposurePolicy.legacy.ceiling(minimum: 0.001, maximum: 1))
        XCTAssertEqual(CaptureExposurePolicy.cap8.ceiling(minimum: 0.01, maximum: 1), 0.01)
        XCTAssertEqual(CaptureExposurePolicy.cap4.ceiling(minimum: 0.001, maximum: 0.003), 0.003)
        XCTAssertNil(CaptureExposurePolicy.cap8.ceiling(minimum: -1, maximum: 1))
    }
    func testAutomaticExposureBalancesLightWithinTheMotionBound() throws {
        func plan(_ workflow: CaptureWorkflow, brightness: Double, maxISO: Double = 5_184,
                  meterOffset: Double = 0, minShutter: Double = 0.0001, maxShutter: Double = 0.033) throws -> AutomaticCameraSetup.Exposure {
            try XCTUnwrap(AutomaticCameraSetup.exposure(meterSeconds: 0.01, meterISO: brightness / 0.01,
                meterOffset: meterOffset, workflow: workflow, minSeconds: minShutter, maxSeconds: maxShutter,
                minISO: 50, maxISO: maxISO))
        }
        let standing = try plan(.stationary, brightness: 5.6)
        XCTAssertEqual(standing.shutter, 0.010)
        XCTAssertEqual(standing.iso, 560, accuracy: 1e-10)
        XCTAssertEqual(standing.reason, "motion_bound")
        XCTAssertEqual(standing.lightAdvice, .moreLight)
        let inHand = try plan(.inHand, brightness: 5.6)
        XCTAssertEqual(inHand.shutter, 0.014, accuracy: 1e-12)
        XCTAssertEqual(inHand.iso, 400, accuracy: 1e-10)
        XCTAssertEqual(inHand.lightAdvice, .good)
        let daytime = try plan(.stationary, brightness: 1)
        XCTAssertEqual(daytime.shutter, 0.0025, accuracy: 1e-12)
        XCTAssertEqual(daytime.iso, 400)
        let dark = try plan(.stationary, brightness: 20, maxISO: 800)
        XCTAssertEqual(dark.shutter, 0.010)
        XCTAssertEqual(dark.iso, 800)
        XCTAssertEqual(dark.lightAdvice, .tooDark)
        XCTAssertEqual(try plan(.inHand, brightness: 2, meterOffset: -1.5).lightAdvice, .tooDark)
        let bright = try plan(.inHand, brightness: 0.01)
        XCTAssertEqual(bright.shutter, 0.0002, accuracy: 1e-12)
        XCTAssertEqual(bright.iso, 50, accuracy: 1e-10)
        XCTAssertEqual(bright.shutter * bright.iso, 0.01, accuracy: 1e-12)
        XCTAssertEqual(bright.reason, "minimum_iso_bright_light")
        let veryBright = try plan(.inHand, brightness: 0.001)
        XCTAssertEqual(veryBright.shutter, 0.0001, accuracy: 1e-12)
        XCTAssertEqual(veryBright.iso, 50, accuracy: 1e-10)
        XCTAssertEqual(try plan(.stationary, brightness: 6, maxShutter: 0.005).shutter, 0.005)
        XCTAssertNil(AutomaticCameraSetup.exposure(meterSeconds: 0.01, meterISO: 600, meterOffset: 0,
            workflow: .stationary, minSeconds: 0.011, maxSeconds: 0.033, minISO: 50, maxISO: 5_184))
        XCTAssertNil(AutomaticCameraSetup.exposure(meterSeconds: .nan, meterISO: 600, meterOffset: 0,
            workflow: .stationary, minSeconds: 0.0001, maxSeconds: 0.033, minISO: 50, maxISO: 5_184))
    }
    func testAutomaticResolutionEligibilityAndHealth() {
        typealias Setup = AutomaticCameraSetup
        XCTAssertNil(Setup.resolutionFallback(previousFailure: nil, thermalEligible: true, fullAvailable: true, enoughStorage: true))
        XCTAssertEqual(Setup.resolutionFallback(previousFailure: "previous_full_depth_gaps",
            thermalEligible: true, fullAvailable: true, enoughStorage: true), "previous_full_depth_gaps")
        XCTAssertEqual(Setup.resolutionFallback(previousFailure: nil, thermalEligible: false,
            fullAvailable: true, enoughStorage: true), "thermal_state")
        XCTAssertEqual(Setup.resolutionFallback(previousFailure: nil, thermalEligible: true,
            fullAvailable: false, enoughStorage: true), "full_format_unavailable")
        XCTAssertEqual(Setup.resolutionFallback(previousFailure: nil, thermalEligible: true,
            fullAvailable: true, enoughStorage: false), "insufficient_full_resolution_storage")
        XCTAssertNil(Setup.fullResolutionFailure(rgbAttempts: 200, rgbDrops: 1, rgbWithDepth: 170, thermalSerious: false))
        XCTAssertEqual(Setup.fullResolutionFailure(rgbAttempts: 200, rgbDrops: 2, rgbWithDepth: 198, thermalSerious: false),
                       "previous_full_rgb_drops")
        XCTAssertEqual(Setup.fullResolutionFailure(rgbAttempts: 200, rgbDrops: 0, rgbWithDepth: 169, thermalSerious: false),
                       "previous_full_depth_gaps")
        XCTAssertEqual(Setup.fullResolutionFailure(rgbAttempts: 0, rgbDrops: 0, rgbWithDepth: 0, thermalSerious: true),
                       "previous_full_thermal")
    }
    func testFocusRangeUsesOpticalScaleAndWarnsWithFreshReads() throws {
        typealias W = CaptureWarnings
        let normal = try XCTUnwrap(W.FocusRange(focusMetres: 0.25, focalLengthMM: 6.77, fNumber: 1.78,
            focalPixelsPerWidth: 1410.0 / 1920, minimumFocusMetres: 0.2))
        XCTAssertEqual(normal.near, 0.21, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(normal.far), 0.322, accuracy: 0.002)
        let full = try XCTUnwrap(W.FocusRange(focusMetres: 0.25, focalLengthMM: 6.77, fNumber: 1.78,
            focalPixelsPerWidth: (1410.0 * 2.1) / 4032, minimumFocusMetres: 0.2))
        XCTAssertEqual(try XCTUnwrap(full.far), try XCTUnwrap(normal.far), accuracy: 1e-12)
        let range = try XCTUnwrap(W.FocusRange(focusMetres: 0.30, focalLengthMM: 6.77, fNumber: 1.78,
            focalPixelsPerWidth: 1410.0 / 1920, minimumFocusMetres: 0.2))
        var monitor = W.Monitor()
        XCTAssertNil(monitor.warningForDistance(0.22, minimumFocusMetres: 0.2, focusRange: range, at: 0))
        XCTAssertNil(monitor.warningForDistance(0.22, minimumFocusMetres: 0.2, focusRange: range, at: 0.1))
        XCTAssertNil(monitor.warningForDistance(nil, minimumFocusMetres: 0.2, focusRange: range, at: 0.15))
        XCTAssertNil(monitor.warningForDistance(0.22, minimumFocusMetres: 0.2, focusRange: range, at: 0.2))
        XCTAssertEqual(monitor.warningForDistance(0.22, minimumFocusMetres: 0.2, focusRange: range, at: 0.3), .nearerThanFocus)
        monitor.resetDistance()
        XCTAssertNil(monitor.warningForDistance(0.5, minimumFocusMetres: 0.2, focusRange: range, at: 1))
        XCTAssertNil(monitor.warningForDistance(0.5, minimumFocusMetres: 0.2, focusRange: range, at: 1.26)) // stale gap resets hold
        XCTAssertNil(monitor.warningForDistance(0.5, minimumFocusMetres: 0.2, focusRange: range, at: 1.36))
        XCTAssertNil(monitor.warningForDistance(0.5, minimumFocusMetres: 0.2, focusRange: range, at: 1.46))
        XCTAssertEqual(monitor.warningForDistance(0.5, minimumFocusMetres: 0.2, focusRange: range, at: 1.56), .fartherThanFocus)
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
    func testLockProblemsNameEachFailedCondition() {
        let clean = CapturePolicy.LockSample(focus: true, exposure: true, whiteBalance: true, adjustingFocus: false,
            adjustingExposure: false, adjustingWhiteBalance: false, duration: 0.03, ceiling: nil, observedCeiling: 0.25)
        XCTAssertEqual(CapturePolicy.lockProblems(clean), [])
        var adjusting = clean
        adjusting.adjustingExposure = true
        adjusting.whiteBalance = false
        XCTAssertEqual(CapturePolicy.lockProblems(adjusting), ["white balance not locked", "exposure still adjusting"])
        var capped = clean
        capped.ceiling = 0.008
        capped.duration = 0.008
        capped.observedCeiling = 0.03
        XCTAssertEqual(CapturePolicy.lockProblems(capped), ["exposure ceiling did not survive readback"])
    }
    func testLockReadbackWaitsOutTransientAdjustment() {
        var check = CapturePolicy.LockReadback(started: 0)
        // A lock requested mid-adjustment: still "adjusting" at the old single 0.1 s check.
        XCTAssertEqual(check.observe(at: 0.05, problems: ["focus still adjusting"]), .waiting)
        XCTAssertEqual(check.observe(at: 0.10, problems: ["focus still adjusting"]), .waiting)
        XCTAssertEqual(check.observe(at: 0.40, problems: []), .waiting)
        XCTAssertEqual(check.observe(at: 0.45, problems: ["exposure still adjusting"]), .waiting)
        XCTAssertEqual(check.observe(at: 0.50, problems: []), .waiting)
        XCTAssertEqual(check.observe(at: 0.60, problems: []), .verified)
    }
    func testLockReadbackRelocksOnceThenFails() {
        var check = CapturePolicy.LockReadback(started: 0)
        XCTAssertEqual(check.observe(at: 0.5, problems: ["focus not locked"]), .waiting)
        XCTAssertEqual(check.observe(at: 1.0, problems: ["focus not locked"]), .relock)
        XCTAssertTrue(check.relocked)
        XCTAssertEqual(check.observe(at: 1.5, problems: ["focus not locked"]), .waiting)
        XCTAssertEqual(check.observe(at: 2.5, problems: ["focus not locked"]), .failed)
        var late = CapturePolicy.LockReadback(started: 0)
        XCTAssertEqual(late.observe(at: 2.5, problems: []), .verified)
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
