import Foundation
import XCTest

#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class MetricRigidAlignmentTests: XCTestCase {
    typealias Alignment = MetricRigidAlignment
    typealias Point = Alignment.Point

    private let volume: [Point] = (0..<64).map { (i: Int) -> Point in
        let x: Double = Double(i % 4) * 0.035 - 0.0525
        let y: Double = Double((i / 4) % 4) * 0.028 - 0.042
        let z: Double = 0.30 + Double(i / 16) * 0.026
        return Point(x, y, z)
    }

    func testRecoversProperRotationAndTranslationWithOutliers() throws {
        let truth = RGBDWindowOptimizer.Pose.identity.updated([0.11, -0.09, 0.18, 0.015, 0.008, -0.009][...])
        let outliers = Set(volume.indices.filter { $0 % 3 == 1 })
        let observations = volume.enumerated().map { i, point -> Point in
            let expected = truth.transform(point)
            if outliers.contains(i) { return expected + Point(0.045, -0.065, 0.045) }
            let phase = Double(i)
            return expected + Point(0.0002 * sin(phase), 0.0002 * cos(phase), 0.0003 * sin(phase * 0.7))
        }
        let fit = try XCTUnwrap(Alignment.fit(source: volume, target: observations))
        let repeated = try XCTUnwrap(Alignment.fit(source: volume, target: observations))
        XCTAssertTrue(fit.pose.valid)
        XCTAssertEqual(fit.inlierIndices, volume.indices.filter { !outliers.contains($0) })
        XCTAssertEqual(repeated.inlierIndices, fit.inlierIndices)
        XCTAssertEqual(repeated.pose.rotation, fit.pose.rotation)
        XCTAssertEqual(repeated.pose.translation, fit.pose.translation)
        XCTAssertLessThan(fit.medianResidualM, 0.0005)
        for (actual, expected) in zip(fit.pose.rotation, truth.rotation) {
            XCTAssertEqual(actual, expected, accuracy: 0.002)
        }
        for axis in 0..<3 { XCTAssertEqual(fit.pose.translation[axis], truth.translation[axis], accuracy: 0.0005) }
    }

    func testRecoversPlanarGeometryWithTwoWideAxes() throws {
        let source = volume.prefix(16).map { $0 + Point(0, 0, 0.06) }
        let truth = RGBDWindowOptimizer.Pose.identity.updated([0.08, 0.04, 0.05, 0.009, 0.007, 0.006][...])
        let fit = try XCTUnwrap(Alignment.fit(source: source, target: source.map(truth.transform)))
        XCTAssertEqual(fit.inlierIndices, Array(source.indices))
        XCTAssertLessThan(fit.medianResidualM, 1e-12)
        for (actual, expected) in zip(fit.pose.rotation, truth.rotation) {
            XCTAssertEqual(actual, expected, accuracy: 1e-12)
        }
    }

    func testWideMotionRequiresExplicitlyRelaxedGates() throws {
        let angle = Double.pi - 0.002
        let truth = RGBDWindowOptimizer.Pose.identity.updated([angle, 0, 0, -0.04, 0.02, 0.72][...])
        let target = volume.map(truth.transform)
        XCTAssertNil(Alignment.fit(source: volume, target: target))
        var configuration = Alignment.Configuration()
        configuration.maximumRotationDegrees = 180
        configuration.maximumMedianDisplacementM = 1
        let fit = try XCTUnwrap(Alignment.fit(source: volume, target: target, configuration: configuration))
        XCTAssertEqual(fit.inlierIndices.count, volume.count)
        XCTAssertLessThan(fit.medianResidualM, 1e-12)
        for (actual, expected) in zip(fit.pose.rotation, truth.rotation) {
            XCTAssertEqual(actual, expected, accuracy: 1e-12)
        }
    }

    func testRejectsCollinearAndNarrowSupport() {
        let line = (0..<16).map { i in Point(Double(i) * 0.01, 0, 0.3) }
        XCTAssertNil(Alignment.fit(source: line, target: line))
        let stripe = line.enumerated().map { i, point in
            point + Point(0, (i % 2 == 0 ? -1 : 1) * 0.0005, 0)
        }
        XCTAssertNil(Alignment.fit(source: stripe, target: stripe))
    }

    func testRejectsFullDimensionalReflection() {
        let reflected = volume.map { Point(-$0.x, $0.y, $0.z) }
        XCTAssertNil(Alignment.fit(source: volume, target: reflected))
    }

    func testRejectsNonfiniteOversizedAndDistantInputs() {
        var invalid = volume
        invalid[0].z = Double.nan
        XCTAssertNil(Alignment.fit(source: volume, target: invalid))
        invalid[0] = Point(0, 0, 6)
        XCTAssertNil(Alignment.fit(source: volume, target: invalid))
        XCTAssertNil(Alignment.fit(source: volume, target: Array(volume.dropLast())))
        let tooMany = Array(repeating: Point(0, 0, 0.3), count: 501)
        XCTAssertNil(Alignment.fit(source: tooMany, target: tooMany))
        XCTAssertNil(Alignment.fit(source: volume, target: volume.map { $0 + Point(0.08, 0, 0) }))
    }
}
