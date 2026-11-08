import Foundation
import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class CalibratedDistanceTests: XCTestCase {
    private var calibration: [String: Any] {
        ["source": "AVCameraCalibrationData", "version": 2, "pixel_origin": "top_left_pixel_corner",
         "registered_to_rgb": true, "depth_to_rgb_kind": "already_registered",
         "depth_to_rgb_direction": "depth_to_rgb", "depth_to_rgb_units": "m",
         "depth_to_rgb": [1.0,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
         "depth_intrinsics": [500.0,0,321, 0,505,239, 0,0,1], "depth_intrinsics_reference": [640,480],
         "intrinsics_reference": [640,480], "distortion_center": [321,239],
         "rectified": false, "distortion_lut": [0.0,0.01,0.04,0.08]]
    }
    private var info: [String: Any] {
        ["K": [110.0,0,70, 0,108,45, 0,0,1], "K_ref": [128,96], "K_pixel_origin": "top_left_pixel_corner"]
    }
    private var depth: Data {
        var values: [Float] = []
        values.reserveCapacity(64 * 48)
        for y in 0..<48 {
            for x in 0..<64 {
                let xMetres = Double(x) * 0.001
                let yMetres = Double(y) * 0.01
                values.append(Float(0.2 + xMetres + yMetres))
            }
        }
        return values.withUnsafeBytes { raw in Data(bytes: raw.baseAddress!, count: raw.count) }
    }
    private func remember(_ association: inout CalibratedDistance, time: Double = 1, metadata: [String: Any]? = nil) {
        association.remember(time: time, duration: 1/30, fps: 30, box: [0.25,0.2,0.7,0.8], width: 128, height: 96, info: metadata ?? info)
    }
    private func measure(_ association: CalibratedDistance, time: Double = 1, now: Double = 1+1/30,
                         cal: [String: Any]? = nil, data: Data? = nil) -> CalibratedDistance.Result {
        association.measure(depth: data ?? depth, width: 64, height: 48, time: time, now: now, calibration: cal ?? calibration)
    }

    func testOwnSampleCalibratedRayGoldenVector() throws {
        var association = CalibratedDistance(); remember(&association)
        let result = measure(association)
        // Independent Python scaled_K + RadialLUT + original rays, not normalized box scaling.
        XCTAssertEqual(result.valid, 702); XCTAssertEqual(result.sampled, 702)
        XCTAssertEqual(try XCTUnwrap(result.median), 0.4779999852180481, accuracy: 1e-7)
        let lens = try XCTUnwrap(CalibratedDistance.Lens(calibration))
        let q = lens.map(0, 0, width: 64, height: 48, inverse: true)
        let kd = try XCTUnwrap(CalibratedDistance.Intrinsics(calibration["depth_intrinsics"], reference: [640,480], width: 64, height: 48, origin: "top_left_pixel_corner"))
        let uv = lens.map(110*(q.0-kd.cx)/kd.fx+69.5, 108*(q.1-kd.cy)/kd.fy+44.5, width: 128, height: 96, inverse: false)
        XCTAssertEqual(uv.0, 0.05838843433791685, accuracy: 1e-5)
        XCTAssertEqual(uv.1, -6.0130381667099755, accuracy: 1e-5)
    }

    func testAssociationUsesOlderMeasuredRGBAndRejectsCarriedOrFutureROI() {
        var association = CalibratedDistance(); remember(&association)
        let exact = measure(association)
        XCTAssertEqual(exact.roiTime, 1); XCTAssertEqual(exact.depthTime, 1)
        XCTAssertEqual(exact.tolerance ?? 0, 1/60, accuracy: 1e-10)
        XCTAssertNil(measure(association, time: 1+1/30).median) // untracked RGB at every=2
        XCTAssertEqual(measure(association, time: 1+1/30).state, "roi_not_yet_available")
        XCTAssertNil(measure(association, time: 1, now: 1.3).median)
        XCTAssertNotNil(measure(association, time: 1, now: 1.1).median) // 100ms row offset, still exact historical match
        XCTAssertNil(measure(association, time: 0.9).median) // Never use a newer current ROI for old depth.
    }

    func testPerSampleCalibrationChangesAndNoPhysicalExtrinsicTwice() throws {
        var association = CalibratedDistance(); remember(&association)
        var changed = calibration
        changed["depth_intrinsics"] = [500.0,0,361, 0,505,239, 0,0,1]
        changed["distortion_lut"] = [0.0,-0.005,-0.01,-0.015]
        XCTAssertNotEqual(measure(association).median, measure(association, cal: changed).median)
        let lens = try XCTUnwrap(CalibratedDistance.Lens(changed))
        let p = lens.map(15, 12, width: 64, height: 48, inverse: false)
        let roundTrip = lens.map(p.0, p.1, width: 64, height: 48, inverse: true)
        XCTAssertEqual(roundTrip.0, 15, accuracy: 1e-5); XCTAssertEqual(roundTrip.1, 12, accuracy: 1e-5)
        changed["extrinsics_3x4"] = [1.0,0,0,42, 0,1,0,0, 0,0,1,0] // Physical metadata deliberately ignored.
        XCTAssertNotNil(measure(association, cal: changed).median)
        changed["depth_to_rgb"] = [1.0,0,0,0.042, 0,1,0,0, 0,0,1,0, 0,0,0,1]
        XCTAssertNil(measure(association, cal: changed).median)
    }

    func testUnavailableCalibrationAndSupportNeverUseNormalizedFallback() {
        var association = CalibratedDistance(); remember(&association)
        XCTAssertNil(measure(association, cal: [:]).median)
        var invalid = calibration; invalid["distortion_lut"] = [0.0,-2]
        XCTAssertNil(measure(association, cal: invalid).median)
        invalid = calibration; invalid["depth_intrinsics_reference"] = [640,400]
        XCTAssertNil(measure(association, cal: invalid).median)
        var cropped = CalibratedDistance()
        cropped.remember(time: 1, duration: 1/30, fps: 30, box: [0.25,0.2,0.7,0.8], width: 128, height: 72,
                         info: ["K": [110.0,0,70,0,108,35,0,0,1], "K_ref": [128,72], "K_pixel_origin": "top_left_pixel_corner"])
        XCTAssertEqual(measure(cropped).state, "lens_grid_aspect_mismatch")
        XCTAssertNil(measure(association, data: Data(count: 64*48*4)).median)
        XCTAssertNil(measure(association, data: Data(count: 2)).median)
        let nonfinite = association.measure(depth: depth, width: 64, height: 48, time: .nan, now: 1, calibration: calibration)
        XCTAssertTrue(JSONSerialization.isValidJSONObject(nonfinite.metadata))
        remember(&association, time: 1.01, metadata: [:])
        XCTAssertEqual(measure(association, time: 1.01).state, "rgb_K_unavailable")
        XCTAssertEqual(association.measure(depth: depth, width: 64, height: 48, time: 1, now: 1,
            calibration: calibration, flaggedDrop: true).state, "depth_flagged_drop")
    }

    func testBoundedHistoryResetsAndClockDiscontinuities() {
        var association = CalibratedDistance()
        for i in 0..<20 { remember(&association, time: 1+Double(i)/15) }
        XCTAssertLessThanOrEqual(association.history.count, 4)
        XCTAssertLessThanOrEqual((association.history.last?.time ?? 0)-(association.history.first?.time ?? 0), 0.2+1e-9)
        let generation = association.generation
        association.reset()
        XCTAssertTrue(association.history.isEmpty); XCTAssertEqual(association.generation, generation+1)
        XCTAssertNil(measure(association).median)
        remember(&association, time: 2); remember(&association, time: 1)
        XCTAssertEqual(association.history.count, 1)
        XCTAssertEqual(association.generation, generation+2)
    }

    func testCornerCentreBoundaryAndFloatMetadata() throws {
        let k = try XCTUnwrap(CalibratedDistance.Intrinsics([Float(500),0,320,0,500,240,0,0,1], reference: [640,480], width: 64, height: 48, origin: "top_left_pixel_corner"))
        XCTAssertEqual(k.cx, 31.5); XCTAssertEqual(k.cy, 23.5)
        XCTAssertNil(CalibratedDistance.Intrinsics([0.0,0,320,0,500,240,0,0,1], reference: [640,480], width: 64, height: 48, origin: "top_left_pixel_corner"))
        var realTypes = calibration
        realTypes["depth_intrinsics"] = [Float(500),0,321,0,505,239,0,0,1]
        realTypes["depth_intrinsics_reference"] = [CGFloat(640),CGFloat(480)]
        realTypes["intrinsics_reference"] = [CGFloat(640),CGFloat(480)]
        realTypes["distortion_center"] = [CGFloat(321),CGFloat(239)]
        realTypes["distortion_lut"] = [Float(0),Float(0.01),Float(0.04),Float(0.08)]
        var association = CalibratedDistance(); remember(&association)
        XCTAssertNotNil(measure(association, cal: realTypes).median)
    }
}
