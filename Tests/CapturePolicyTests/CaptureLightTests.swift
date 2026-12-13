import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class CaptureLightTests: XCTestCase {
    func testClutterAndSmallHighlightsCannotDriveGain() {
        let dim = CaptureLight(mean: 20, dark: 0.1, bright: 0, p95: 35)
        let hot = CaptureLight(mean: 210, dark: 0, bright: 0.2, p95: 255)
        let shiny = CaptureLight(mean: 120, dark: 0.1, bright: 0.09, p95: 255)
        XCTAssertEqual(CaptureLight.Reading(centre: hot, subject: dim).direction, 0)
        XCTAssertEqual(CaptureLight.Reading(centre: hot, subject: shiny).direction, 0)
        XCTAssertEqual(CaptureLight.Reading(centre: hot, subject: hot).direction, -1)
        let dark = CaptureLight.Reading(centre: dim, subject: dim)
        XCTAssertEqual(dark.direction, 1)
        XCTAssertTrue(dark.needsTorch(meterISOSeconds: 30, workflow: .inHand))
        XCTAssertFalse(dark.needsTorch(meterISOSeconds: 3, workflow: .inHand))
        XCTAssertFalse(CaptureLight.Reading(centre: hot, subject: dim).needsTorch(meterISOSeconds: 30, workflow: .stationary))
    }

    func testLostTargetOrGapRestartsHold() {
        var p = CaptureLight.Persistence()
        for i in 0...4 { XCTAssertEqual(p.observe(1, at: Double(i)/10), 0) }
        XCTAssertEqual(p.observe(0, at: 0.5), 0)
        XCTAssertEqual(p.observe(1, at: 0.6), 0)
        XCTAssertEqual(p.observe(1, at: 1.2), 0)
        for i in 13...18 { _ = p.observe(1, at: Double(i)/10) }
        XCTAssertEqual(p.observe(1, at: 1.9), 1)
        XCTAssertEqual(p.observe(-1, at: 2), 0)
        XCTAssertEqual(p.observe(-1, at: .nan), 0)
    }

    func testSlewIsBoundedAndReadbackRequired() {
        for direction in [-1, 1] {
            var gain = CaptureLight.Gain(initialISO: 400)
            var iso = 400.0, last = -1.0
            for i in 0...300 {
                let t = Double(i) / 30
                if let next = gain.request(direction: direction, at: t, iso: iso, minimum: 50, maximum: 5200) {
                    XCTAssertGreaterThanOrEqual(t, 0.5)
                    XCTAssertGreaterThanOrEqual(t - last, 0.25)
                    XCTAssertLessThanOrEqual(abs(log2(next/iso)), 0.100001)
                    last = t
                    iso = next
                }
            }
            XCTAssertEqual(log2(iso/400), Double(direction)*1.5, accuracy: 1e-6)
        }
        var stalled = CaptureLight.Gain(initialISO: 400)
        let requests = (0...100).compactMap {
            stalled.request(direction: 1, at: Double($0)/30, iso: 400, minimum: 50, maximum: 415)
        }
        XCTAssertEqual(requests, [415])
        XCTAssertTrue(stalled.disabled)
    }

    func testFailedConfigurationCanRetryAndQuantizedISOAcknowledges() {
        var gain = CaptureLight.Gain(initialISO: 32)
        var requests = [Double]()
        for i in 0...70 {
            if let next = gain.request(direction: 1, at: Double(i)/30, iso: 32, minimum: 32, maximum: 800) {
                requests.append(next)
                gain.configurationFailed()
            }
        }
        XCTAssertGreaterThan(requests.count, 1)
        XCTAssertLessThan(requests.count, 10)
        XCTAssertFalse(gain.disabled)
        let sent = (71...90).compactMap {
            gain.request(direction: 1, at: Double($0)/30, iso: 32, minimum: 32, maximum: 800)
        }
        XCTAssertEqual(sent.count, 1) // the old ISO must not count as an acknowledgement
        guard let requested = sent.first else { return }
        XCTAssertNotNil(gain.request(direction: 1, at: 3.1, iso: requested - 0.95, minimum: 32, maximum: 800))
    }

    func testGyroHoldSurvivesLossOfBoxAndDistance() {
        var monitor = CaptureWarnings.Monitor()
        func motion(_ flow: Double?, gyro: Double) -> CaptureWarnings.Motion {
            .init(flowPxPerSecond: flow, gyroRadPerSecond: gyro, exposureSeconds: 0.01,
                  imageWidth: 1920, sharpnessRatio: nil)
        }
        XCTAssertFalse(monitor.motion(motion(1, gyro: 2), at: 0))
        monitor.resetDistance()
        XCTAssertTrue(monitor.motion(motion(nil, gyro: 2), at: 0.25))
        XCTAssertTrue(monitor.motion(motion(nil, gyro: 0), at: 0.5))
        XCTAssertFalse(monitor.motion(motion(nil, gyro: 0), at: 0.8))
    }

    func testOnlyStationaryLensCanAttemptTimeoutLock() {
        var steady = LensStability(), hunting = LensStability()
        for i in 0...10 {
            XCTAssertFalse(hunting.observe(Double(i)/100, at: Double(i)/20))
            XCTAssertEqual(steady.observe(0, at: Double(i)/20), i == 10)
        }
        XCTAssertFalse(steady.observe(0, at: 1.5))
        XCTAssertFalse(steady.observe(.nan, at: 1.55))
    }

    func testLowContrastAloneIsNotSpeed() {
        var m = CaptureWarnings.Monitor()
        let plain = CaptureWarnings.Motion(flowPxPerSecond: 1, gyroRadPerSecond: 0.01,
            exposureSeconds: 0.01, imageWidth: 1920, sharpnessRatio: 0.05)
        for i in 0...10 { XCTAssertFalse(m.motion(plain, at: Double(i)/10)) }
    }
}
