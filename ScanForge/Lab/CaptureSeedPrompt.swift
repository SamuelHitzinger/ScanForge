import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// EdgeTAM prompt coordinates for the unmirrored native capture image.
struct CaptureSeedPrompt: Sendable {
    let coordinates: [Double]
    let labels: [Int32]
    var provenance: String { labels.count == 1 ? "tap" : "tap_roi" }

    init?(tap: CGPoint, instanceROI: CGRect?) {
        guard tap.x.isFinite, tap.y.isFinite else { return nil }
        let points: [CGPoint]
        if let roi = instanceROI, let box = Self.validated(roi, containing: tap) {
            points = [CGPoint(x: box.minX, y: box.minY), CGPoint(x: box.maxX, y: box.maxY), tap]
            labels = [2, 3, 1]
        } else {
            points = [tap]
            labels = [1]
        }
        // native_norm uses pixel edges. The prompt encoder adds its own half pixel.
        coordinates = points.flatMap { point in
            [point.x, point.y].map { min(1023, max(0, Double($0) * 1024 - 0.5)) }
        }
    }

    private static func validated(_ roi: CGRect, containing tap: CGPoint) -> CGRect? {
        guard roi.origin.x.isFinite, roi.origin.y.isFinite,
              roi.size.width.isFinite, roi.size.height.isFinite,
              roi.size.width > 0, roi.size.height > 0,
              roi.maxX.isFinite, roi.maxY.isFinite else { return nil }
        let box = roi.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        guard !box.isEmpty,
              box.minX <= tap.x, tap.x <= box.maxX,
              box.minY <= tap.y, tap.y <= box.maxY else { return nil }
        return box
    }
}
