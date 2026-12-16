import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class AdaptiveCaptureTests: XCTestCase {
    func testBriefTrackerGapNeedsTwoConsistentOverlappingObservations() {
        var gap = CapturePolicy.TrackingGap(started: 1)
        let original = CGRect(x: 0.2, y: 0.2, width: 0.35, height: 0.4)
        let near = original.offsetBy(dx: 0.02, dy: 0.01)
        XCTAssertFalse(gap.accepts(near, confidence: 0.8, last: original, time: 1.06))
        XCTAssertFalse(gap.accepts(nil, confidence: 0, last: original, time: 1.12))
        XCTAssertFalse(gap.accepts(near, confidence: 0.95, last: original, time: 1.2))
        XCTAssertFalse(gap.accepts(near.offsetBy(dx: 0.3, dy: 0), confidence: 1, last: original, time: 1.27))
        XCTAssertFalse(gap.accepts(near, confidence: 0.4, last: original, time: 1.33))
        XCTAssertFalse(gap.accepts(near, confidence: 0.8, last: original, time: 1.4))
        XCTAssertTrue(gap.accepts(original, confidence: 0.9, last: original, time: 1.47))
        XCTAssertFalse(gap.accepts(near, confidence: 1, last: original, time: 2))
    }

    func testRoundedShutterAtMotionLimitDoesNotBlockRecording() {
        for workflow in CaptureWorkflow.allCases {
            let target = AutomaticCameraSetup.motionBound(for: workflow)
            var check = CapturePolicy.LockReadback(started: 0)
            for i in 0...2 {
                // Build 154 accepted this as a matching request, then rejected
                // the same readback as over budget by more than 20 microseconds.
                let actual = target + 0.00005
                let problem = AutomaticCameraSetup.shutterProblem(actual: actual, requested: target, workflow: workflow)
                XCTAssertNil(problem)
                XCTAssertEqual(check.observe(at: Double(i) * 0.05, problems: [problem].compactMap { $0 }),
                               i == 2 ? .verified : .waiting)
            }
            XCTAssertNil(AutomaticCameraSetup.shutterProblem(actual: target * 1.0199, requested: target, workflow: workflow))
            for bad in [0, .nan, .infinity, target * 1.021, 1.0 / 30] {
                XCTAssertNotNil(AutomaticCameraSetup.shutterProblem(actual: bad, requested: target, workflow: workflow))
            }
            XCTAssertNotNil(AutomaticCameraSetup.shutterProblem(actual: target * 1.01,
                requested: target * 1.01, workflow: workflow))
        }
    }

    func testOvershootRetryPreservesExposureWithinSensorLimits() throws {
        func retry(_ actual: Double, minTime: Double = 0.0001, maxISO: Double = 1600) -> (seconds: Double, iso: Double)? {
            AutomaticCameraSetup.shorterLock(requested: 0.014, actual: actual, iso: 800,
                                             minimum: minTime, maxISO: maxISO)
        }
        XCTAssertNil(retry(0.01405))
        XCTAssertNil(retry(.nan))
        XCTAssertNil(retry(0.013))
        XCTAssertNil(retry(0.015, minTime: 0.014))
        let fix = try XCTUnwrap(retry(0.0145))
        XCTAssertEqual(fix.seconds, 0.0135, accuracy: 1e-9)
        XCTAssertEqual(fix.seconds * fix.iso, 0.014 * 800, accuracy: 1e-9)
        let limited = try XCTUnwrap(retry(1.0 / 30, maxISO: 810))
        XCTAssertEqual(limited.seconds, 0.0126, accuracy: 1e-9)
        XCTAssertEqual(limited.iso, 810)
    }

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
        for i in 0...10 {
            XCTAssertFalse(controller.ready(time: Double(i)/10, distance: 0.35, eligible: i != 5))
        }
        XCTAssertTrue((11...15).contains { controller.ready(time: Double($0)/10, distance: 0.35, eligible: true) })
        XCTAssertFalse(controller.ready(time: 2.6, distance: 0.35, eligible: true))
        let range = CaptureWarnings.FocusRange(focusMetres: 0.189, focalLengthMM: 6.7, fNumber: 1.78,
                                                focalPixelsPerWidth: 0.74, minimumFocusMetres: 0.20)
        XCTAssertEqual(range?.focusMetres, 0.20)
    }

    func testFocusProbeRejectsBackgroundAndSparseOrInvalidDepth() throws {
        func measure(_ values: [Float]) -> Double? {
            values.withUnsafeBytes { FocusDepth.foreground(Data($0), width: 25, height: 19) }
        }
        var scene = Array(repeating: Float(0.65), count: 475)
        XCTAssertNil(measure(scene))
        for y in 6...12 {
            for x in 8...16 { scene[25*y+x] = 0.34 }
        }
        XCTAssertEqual(try XCTUnwrap(measure(scene)), 0.34, accuracy: 0.001)
        var occluded = scene
        for i in 0..<75 { occluded[i] = 0.18 }
        XCTAssertNil(measure(occluded))
        for x in 11...13 { scene[25*9+x] = .nan }
        XCTAssertNil(measure(scene))
        XCTAssertNil(FocusDepth.foreground(Data(), width: 320, height: 240))
        XCTAssertNil(measure([Float](repeating: .infinity, count: 475)))
    }

    func testLostBoxAtReducedDepthRateCanRefocusFarAndBack() {
        var checkpoint = FocusCheckpoint()
        var anchor = 0.20
        var moves = [Double]()
        for i in 0..<100 {
            let z = i < 10 ? 0.16 : (i < 60 ? 0.34 : 0.18)
            let changed = FocusDepth.changed(from: anchor, to: z, minimum: 0.2, blurry: false)
            if checkpoint.ready(time: Double(i)/7.5, distance: max(z, 0.2), eligible: changed, usingCentre: true) {
                anchor = max(z, 0.2)
                moves.append(anchor)
            }
        }
        XCTAssertEqual(moves, [0.34, 0.20])
        XCTAssertFalse(FocusDepth.changed(from: nil, to: 0.34, minimum: 0.2, blurry: true))
        XCTAssertFalse(FocusDepth.changed(from: 0.2, to: 0.21, minimum: 0.2, blurry: false))
    }

    func testFocusDoesNotAccumulateAcrossStaleOrChangingEvidence() {
        var checkpoint = FocusCheckpoint()
        for i in 0..<60 {
            let t = Double(i) * 0.13 + Double(i/5) * 0.3
            XCTAssertFalse(checkpoint.ready(time: t, distance: 0.35, eligible: true, usingCentre: true))
        }
        for i in 0..<60 {
            XCTAssertFalse(checkpoint.ready(time: 20 + Double(i)/10, distance: 0.35,
                                            eligible: true, usingCentre: (i/4).isMultiple(of: 2)))
        }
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
