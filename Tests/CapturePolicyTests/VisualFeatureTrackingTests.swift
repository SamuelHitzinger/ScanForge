import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class VisualFeatureTrackingTests: XCTestCase {
    private func texture(_ x: Double, _ y: Double) -> Float {
        Float(115 + 33 * sin(x * 0.31 + sin(y * 0.081)) * cos(y * 0.24)
              + 25 * sin(x * 0.13 + y * 0.19) + 21 * cos(x * 0.051 - y * 0.37))
    }

    private func image(width: Int = 192, height: Int = 160, dx: Double = 0, dy: Double = 0,
                       brightness: Float = 0) -> VisualFeatureTracking.Image {
        let pixels = (0..<(width * height)).map { i in
            texture(Double(i % width) - dx, Double(i / width) - dy) + brightness
        }
        return VisualFeatureTracking.Image(width: width, height: height, pixels: pixels)!
    }

    func testSubpixelTranslationWithBrightnessChangeAndBackwardCheck() {
        let a = image(), b = image(dx: 3.4, dy: -2.3, brightness: 17)
        let features = VisualFeatureTracking.detect(a, maximum: 100)
        XCTAssertGreaterThan(features.count, 30)
        let tracks = VisualFeatureTracking.track(features.map(\.point),
            from: .init(a), to: .init(b))
        XCTAssertGreaterThan(tracks.count, 30)
        let errors = tracks.map { track -> Double in
            let actual = track.point - features[track.index].point - SIMD2(3.4, -2.3)
            return sqrt(actual.x * actual.x + actual.y * actual.y)
        }.sorted()
        XCTAssertLessThan(errors[errors.count / 2], 0.12)
        XCTAssertLessThan(errors[Int(Double(errors.count - 1) * 0.9)], 0.25)
        XCTAssertTrue(tracks.allSatisfy { $0.forwardBackwardError <= 1 })
    }

    func testFlatTextureOcclusionAndMasksDoNotInventTracks() {
        let a = image()
        let flat = VisualFeatureTracking.Image(width: a.width, height: a.height,
            pixels: .init(repeating: 100, count: a.pixels.count))!
        XCTAssertTrue(VisualFeatureTracking.detect(flat).isEmpty)
        let points = VisualFeatureTracking.detect(a, maximum: 60).map(\.point)
        XCTAssertTrue(VisualFeatureTracking.track(points, from: .init(a), to: .init(flat)).isEmpty)
        XCTAssertTrue(VisualFeatureTracking.track(points, from: .init(a), to: .init(a),
            mask: .init(repeating: 0, count: a.pixels.count)).isEmpty)
        XCTAssertTrue(VisualFeatureTracking.detect(a, mask: [1]).isEmpty)
        XCTAssertNil(VisualFeatureTracking.Image(width: 100, height: 100, pixels: [1]))
    }

    func testDetectionIsBoundedAndSpatiallySeparated() {
        let a = image()
        let features = VisualFeatureTracking.detect(a, maximum: 25, spacing: 8)
        XCTAssertEqual(features.count, 25)
        for i in features.indices {
            for j in 0..<i {
                let d = features[i].point - features[j].point
                XCTAssertGreaterThan(d.x * d.x + d.y * d.y, 64)
            }
        }
    }

    func testDescriptorRotationAndMutualAmbiguityRejection() {
        let a = image(width: 160, height: 160)
        var rotated = [Float](repeating: 0, count: a.pixels.count)
        for y in 0..<160 {
            for x in 0..<160 { rotated[y * 160 + x] = a.pixels[(159 - x) * 160 + y] }
        }
        let b = VisualFeatureTracking.Image(width: 160, height: 160, pixels: rotated)!
        let p = SIMD2<Double>(73, 82), q = SIMD2<Double>(77, 73)
        let original = VisualFeatureTracking.describe(a, at: p)!
        let turned = VisualFeatureTracking.describe(b, at: q)!
        XCTAssertLessThanOrEqual(original.distance(to: turned), 2)
        let distractor = VisualFeatureTracking.describe(a, at: SIMD2(42, 113))!
        let matches = VisualFeatureTracking.match([original], [distractor, turned])
        XCTAssertEqual(matches.count, 1)
        XCTAssertEqual(matches.first?.1, 1)
        XCTAssertTrue(VisualFeatureTracking.match([original], [original, original]).isEmpty)
        XCTAssertNil(VisualFeatureTracking.describe(a, at: SIMD2(3, 3)))
    }
}
