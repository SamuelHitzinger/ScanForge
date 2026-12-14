import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class AdaptiveCaptureTests: XCTestCase {
    func testShutterPreservesLightAndObeysMotionAndHardware() throws {
        func plan(_ speed: Double?, mains: Int? = nil) throws -> AutomaticCameraSetup.Exposure {
            try XCTUnwrap(AutomaticCameraSetup.exposure(meterSeconds: 0.01, meterISO: 100, meterOffset: 0,
                workflow: .stationary, minSeconds: 0.0001, maxSeconds: 1/30, minISO: 54, maxISO: 5000,
                motionPerWidth: speed, mainsHz: mains))
        }
        XCTAssertEqual(try plan(nil).iso, 400, accuracy: 0.01)
        XCTAssertEqual(try plan(0.01).iso, 200, accuracy: 0.01)
        XCTAssertEqual(try plan(0.01, mains: 50).shutter, 0.01, accuracy: 0.00001)
        XCTAssertEqual(try plan(0.01, mains: 60).shutter, 1/120, accuracy: 0.00001)
        let moving = try plan(1.5, mains: 50)
        XCTAssertLessThan(moving.shutter, 0.002)
        XCTAssertEqual(moving.shutter * moving.iso, 1, accuracy: 0.001)
        XCTAssertNil(CaptureMeter.mains("JP"))
    }

    func testMotionShutterRequiresEvidenceAndPreservesHeadroom() {
        func proposal(_ motion: Double?, iso: Double) -> Double? {
            var policy = MotionShutter()
            var value: Double?
            for i in 0...10 {
                let next = policy.step(at: Double(i) / 15, motion: motion,
                    seconds: 0.008, initial: 0.008, bound: 0.010, iso: iso, minISO: 54, maxISO: 1600)
                value = next ?? value
            }
            return value
        }
        XCTAssertNil(proposal(nil, iso: 400))
        XCTAssertNil(proposal(0.01, iso: 54))
        XCTAssertNil(proposal(0.5, iso: 1600))
        XCTAssertLessThan(proposal(0.5, iso: 400) ?? 1, 0.008)
        XCTAssertGreaterThan(proposal(0.01, iso: 400) ?? 0, 0.008)
    }

    func testBandingNeedsTemporalAndSpatialEvidence() {
        var meter = CaptureMeter()
        for i in 0..<16 {
            let rows = (0..<36).map { 100 + 10 * sin(Double($0) / 3) }
            meter.add(rows: rows, speed: 0.01, time: Double(i)/30)
        }
        XCTAssertFalse(meter.banding)
        for i in 16..<46 {
            let sign = i.isMultiple(of: 2) ? 1.0 : -1.0
            let rows = (0..<36).map { 100 + sign * 10 * sin(Double($0) / 3) }
            meter.add(rows: rows, speed: 0.01, time: Double(i)/30)
        }
        XCTAssertTrue(meter.banding)
        meter.add(rows: [Double](repeating: 30, count: 36), speed: 0.01, time: 5)
        XCTAssertFalse(meter.banding)
    }

    func testCheckpointRequiresSustainedStableTarget() {
        var controller = FocusCheckpoint()
        for i in 0...20 {
            XCTAssertFalse(controller.ready(time: Double(i)/10, distance: 0.35, eligible: i != 10))
        }
        XCTAssertTrue((21...25).contains { controller.ready(time: Double($0)/10, distance: 0.35, eligible: true) })
        XCTAssertFalse(controller.ready(time: 2.6, distance: 0.35, eligible: true))
        let range = CaptureWarnings.FocusRange(focusMetres: 0.189, focalLengthMM: 6.7, fNumber: 1.78,
                                                focalPixelsPerWidth: 0.74, minimumFocusMetres: 0.20)
        XCTAssertEqual(range?.focusMetres, 0.20)
    }

    func testAlternatingFlowAndMissingTarget() {
        var checkpoint = FocusCheckpoint()
        var requests = 0
        for i in 0..<60 {
            let measurements: [String: Any] = i.isMultiple(of: 2) ? ["roi_flow_px_per_s": 12.0] : [:]
            if FocusCheckpoint.measured(measurements),
               checkpoint.ready(time: Double(i)/30, distance: 0.35, eligible: true) { requests += 1 }
        }
        XCTAssertEqual(requests, 1)
        let lost = ScanProgress.usable(trusted: false, moving: false, clipped: false, blurry: false)
        XCTAssertNil(lost)
        var progress = ScanProgress()
        for i in 0..<120 {
            progress.observe(elapsed: Double(i)/2, usable: lost ?? false, attitude: nil)
        }
        XCTAssertEqual(progress.good, 0)
        XCTAssertTrue(progress.needsMore(stationary: false))
    }

    func testProgressCountsEachTimeWindowOnceAndIgnoresRoll() {
        var progress = ScanProgress()
        for i in 0..<120 {
            let angle = Double(i)/20
            progress.observe(elapsed: Double(i)/2, usable: true, attitude: [0, 0, sin(angle), cos(angle)])
            progress.observe(elapsed: Double(i)/2 + 0.1, usable: true, attitude: nil)
        }
        XCTAssertEqual(progress.good, 120)
        XCTAssertEqual(progress.directions, 1)
        XCTAssertTrue(progress.needsMore(stationary: true))
        XCTAssertFalse(progress.needsMore(stationary: false))
        XCTAssertNil(AutomaticCameraSetup.fullResolutionFailure(rgbAttempts: 300, rgbDrops: 0, rgbWithDepth: 149,
                                                               thermalSerious: false, expectedDepth: 150))
        XCTAssertNotNil(AutomaticCameraSetup.fullResolutionFailure(rgbAttempts: 300, rgbDrops: 0, rgbWithDepth: 120,
                                                                  thermalSerious: false, expectedDepth: 150))
    }
}
