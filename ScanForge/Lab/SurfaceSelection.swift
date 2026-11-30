import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// Surface mode (docs/SCAN-MODES.md, milestone 3): press and drag a rectangle over a flat region; only that region is
/// scanned, posed from the static world round it.
///
/// The rectangle is dragged on the preview. Its bounding box seeds the same box tracker a tapped object uses, and on
/// the first recorded frame the corners are placed again from the tracked box (the phone is held still in between).
/// That frame is the rectangle's frame: the recording's `seed` is the rectangle's centre on it (the PC prepares its
/// frames round the seed) and `scan_request` carries the four corners, plus the plane fitted to that frame's LiDAR
/// depth under the rectangle. The plane is an anchor the PC compares with its own fit; it is never required.
/// Coordinates are normalised in the native landscape image, origin top-left (`native_norm`), like the seed.
enum SurfaceSelection {
    static let schema = "scanforge-scan-request-v1"
    /// A drag shorter than this (normalised, either side) is not a region.
    static let minimumSide: CGFloat = 0.04

    struct Plane: Equatable {
        /// Unit normal in the camera frame of the native image (OpenCV: x right, y down, z forward), towards the camera.
        var normal: [Double]
        /// `normal . x = offset` for camera-frame points x on the plane (negative: the camera is on the normal's side).
        var offset: Double
        var rms: Double
        var inlierFraction: Double
        var points: Int
    }

    /// The display-space rectangle spanned by a press at `start` and a release at `end`, as its four corners in
    /// drawing order (start, then round). Nil when it is too small to be a region.
    static func displayCorners(start: CGPoint, end: CGPoint, viewSize: CGSize) -> [CGPoint]? {
        guard viewSize.width > 0, viewSize.height > 0,
              abs(end.x - start.x) / viewSize.width >= minimumSide,
              abs(end.y - start.y) / viewSize.height >= minimumSide else { return nil }
        return [start, CGPoint(x: end.x, y: start.y), end, CGPoint(x: start.x, y: end.y)]
    }

    /// Counter-clockwise order (in image coordinates, y down: clockwise on screen does not matter, only consistency)
    /// of four corners round their centre; nil when they do not form a convex quadrilateral of some area.
    static func ordered(_ corners: [CGPoint]) -> [CGPoint]? {
        guard corners.count == 4, corners.allSatisfy({ $0.x.isFinite && $0.y.isFinite && (0...1).contains($0.x)
                                                        && (0...1).contains($0.y) }) else { return nil }
        let c = centre(corners)
        let sorted = corners.sorted { atan2($0.y - c.y, $0.x - c.x) < atan2($1.y - c.y, $1.x - c.x) }
        var sign = 0.0
        for i in 0..<4 {
            let a = sorted[i], b = sorted[(i + 1) % 4], d = sorted[(i + 2) % 4]
            let cross = Double((b.x - a.x) * (d.y - b.y) - (b.y - a.y) * (d.x - b.x))
            guard abs(cross) > 1e-9 else { return nil }
            if sign == 0 { sign = cross } else if (cross > 0) != (sign > 0) { return nil }
        }
        return area(sorted) >= Double(minimumSide * minimumSide) ? sorted : nil
    }

    static func centre(_ corners: [CGPoint]) -> CGPoint {
        CGPoint(x: corners.map(\.x).reduce(0, +) / CGFloat(corners.count),
                y: corners.map(\.y).reduce(0, +) / CGFloat(corners.count))
    }

    static func area(_ polygon: [CGPoint]) -> Double {
        var sum = 0.0
        for i in polygon.indices {
            let a = polygon[i], b = polygon[(i + 1) % polygon.count]
            sum += Double(a.x * b.y - b.x * a.y)
        }
        return abs(sum) / 2
    }

    static func boundingBox(_ corners: [CGPoint]) -> CGRect {
        let xs = corners.map(\.x), ys = corners.map(\.y)
        return CGRect(x: xs.min() ?? 0, y: ys.min() ?? 0, width: (xs.max() ?? 0) - (xs.min() ?? 0),
                      height: (ys.max() ?? 0) - (ys.min() ?? 0))
    }

    /// Corners as fractions of `box` (0...1 inside it), to be placed again in a later box of the same region.
    static func relative(_ corners: [CGPoint], to box: CGRect) -> [CGPoint]? {
        guard box.width > 0, box.height > 0 else { return nil }
        return corners.map { CGPoint(x: ($0.x - box.minX) / box.width, y: ($0.y - box.minY) / box.height) }
    }

    /// The corners in `box`, kept inside the image; nil when the box left the image.
    static func place(_ relative: [CGPoint], in box: CGRect) -> [CGPoint]? {
        guard box.width > 0, box.height > 0 else { return nil }
        let placed = relative.map { CGPoint(x: box.minX + $0.x * box.width, y: box.minY + $0.y * box.height) }
        guard placed.allSatisfy({ (-0.02...1.02).contains($0.x) && (-0.02...1.02).contains($0.y) }) else { return nil }
        return placed.map { CGPoint(x: min(1, max(0, $0.x)), y: min(1, max(0, $0.y))) }
    }

    static func inside(_ p: CGPoint, _ polygon: [CGPoint]) -> Bool {
        var result = false
        var j = polygon.count - 1
        for i in polygon.indices {
            let a = polygon[i], b = polygon[j]
            if (a.y > p.y) != (b.y > p.y), p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x { result.toggle() }
            j = i
        }
        return result
    }

    /// The plane of the depth under the rectangle. `depth` is float32 metres, row-major `width` x `height`, registered
    /// to the native image (the same normalised coordinates); `K` (row-major 3x3) the native image's intrinsics for
    /// `reference` pixels. RANSAC with a fixed sequence (repeatable), then least squares on the inliers.
    static func planeFit(depth: [Float], width: Int, height: Int, corners: [CGPoint], K: [Double],
                         reference: (Double, Double), maximumSamples: Int = 6000) -> Plane? {
        guard width > 1, height > 1, depth.count == width * height, K.count == 9, reference.0 > 0, reference.1 > 0,
              corners.count >= 3 else { return nil }
        let sx = Double(width) / reference.0, sy = Double(height) / reference.1
        let fx = K[0] * sx, fy = K[4] * sy
        // AVFoundation's principal point refers to the top-left pixel CORNER; pixel centres are at +0.5.
        let cx = K[2] * sx - 0.5, cy = K[5] * sy - 0.5
        guard fx > 0, fy > 0 else { return nil }
        let box = boundingBox(corners)
        let x0 = max(0, Int(box.minX * CGFloat(width))), x1 = min(width, Int(ceil(box.maxX * CGFloat(width))))
        let y0 = max(0, Int(box.minY * CGFloat(height))), y1 = min(height, Int(ceil(box.maxY * CGFloat(height))))
        guard x1 > x0, y1 > y0 else { return nil }
        let step = max(1, Int((Double((x1 - x0) * (y1 - y0)) / Double(maximumSamples)).squareRoot()))
        var points: [SIMD3<Double>] = []
        var y = y0
        while y < y1 {
            var x = x0
            while x < x1 {
                let z = Double(depth[y * width + x])
                let p = CGPoint(x: (CGFloat(x) + 0.5) / CGFloat(width), y: (CGFloat(y) + 0.5) / CGFloat(height))
                if z.isFinite, z > 0, inside(p, corners) {
                    points.append(SIMD3((Double(x) - cx) / fx * z, (Double(y) - cy) / fy * z, z))
                }
                x += step
            }
            y += step
        }
        guard points.count >= 30 else { return nil }
        let depths = points.map(\.z).sorted()
        let band = max(0.004, 0.01 * depths[depths.count / 2])
        var state: UInt64 = 0x9E3779B97F4A7C15
        func next(_ n: Int) -> Int {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Int((state >> 33) % UInt64(n))
        }
        var best: (SIMD3<Double>, Double)?
        var bestCount = -1
        for _ in 0..<200 {
            let a = points[next(points.count)], b = points[next(points.count)], c = points[next(points.count)]
            var n = cross(b - a, c - a)
            let length = (n * n).sum().squareRoot()
            guard length > 1e-12 else { continue }
            n /= length
            let d = (n * a).sum()
            let count = points.reduce(0) { $0 + (abs(($1 * n).sum() - d) <= band ? 1 : 0) }
            if count > bestCount { bestCount = count; best = (n, d) }
        }
        guard let found = best else { return nil }
        let (n0, d0) = found
        let inliers = points.filter { abs(($0 * n0).sum() - d0) <= band }
        guard inliers.count >= 3, let fitted = smallestDirection(inliers) else { return nil }
        var n = fitted
        let mean = inliers.reduce(SIMD3<Double>(repeating: 0), +) / Double(inliers.count)
        var d = (n * mean).sum()
        if d > 0 { n = -n; d = -d }                      // the camera (origin) on the normal's side
        let rms = (inliers.map { pow(($0 * n).sum() - d, 2) }.reduce(0, +) / Double(inliers.count)).squareRoot()
        return Plane(normal: [n.x, n.y, n.z], offset: d, rms: rms,
                     inlierFraction: Double(inliers.count) / Double(points.count), points: points.count)
    }

    static func cross(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
    }

    /// Unit direction of least spread of the points (the normal of their best plane): the eigenvector of the smallest
    /// eigenvalue of their covariance, by inverse iteration.
    static func smallestDirection(_ points: [SIMD3<Double>]) -> SIMD3<Double>? {
        let mean = points.reduce(SIMD3<Double>(repeating: 0), +) / Double(points.count)
        var c = [[Double]](repeating: [0, 0, 0], count: 3)
        for p in points {
            let q = p - mean
            let v = [q.x, q.y, q.z]
            for i in 0..<3 { for j in 0..<3 { c[i][j] += v[i] * v[j] } }
        }
        let trace = c[0][0] + c[1][1] + c[2][2]
        guard trace > 0 else { return nil }
        for i in 0..<3 { c[i][i] += 1e-9 * trace }
        var v = SIMD3<Double>(0.3, 0.5, 0.8)
        for _ in 0..<50 {
            guard let solved = solve(c, v) else { return nil }
            let length = (solved * solved).sum().squareRoot()
            guard length > 0, length.isFinite else { return nil }
            v = solved / length
        }
        return v
    }

    private static func solve(_ m: [[Double]], _ b: SIMD3<Double>) -> SIMD3<Double>? {
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        guard abs(det) > 1e-30 else { return nil }
        func column(_ k: Int) -> Double {
            var a = m
            for i in 0..<3 { a[i][k] = [b.x, b.y, b.z][i] }
            return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])) / det
        }
        return SIMD3(column(0), column(1), column(2))
    }

    /// The recording's `seed` for a rectangle: its centre on the rectangle's frame (no prompt: there is no object).
    static func seedPoint(_ corners: [CGPoint]) -> CGPoint { centre(corners) }

    /// The recording's `scan_request` for one rectangle on the recorded frame `frameID` at `time`; nil unless the
    /// corners form a convex quadrilateral inside the image.
    static func scanRequest(frameID: Int, time: Double, corners: [CGPoint], plane: Plane?) -> [String: Any]? {
        guard frameID >= 0, time.isFinite, let corners = ordered(corners) else { return nil }
        var geometry: [String: Any] = ["corners": corners.map { [Double($0.x), Double($0.y)] }]
        if let plane, plane.normal.count == 3, plane.normal.allSatisfy(\.isFinite), plane.offset.isFinite,
           plane.rms.isFinite, plane.points >= 3 {
            geometry["plane"] = ["frame": "camera", "normal": plane.normal, "offset_m": plane.offset,
                                 "rms_m": plane.rms, "inlier_fraction": min(1, max(0, plane.inlierFraction)),
                                 "points": plane.points]
        }
        return [
            "schema": schema, "mode": "surface",
            "target": ["id": "surface-1", "kind": "static_world"],
            "tracking": ["source": "static_world"],
            "selections": [[
                "id": "r1", "kind": "rectangle", "frame_id": frameID, "t": time,
                "space": "native_norm", "image_revision": "native-v1", "geometry": geometry,
                "operation": "include", "roles": ["tracking", "output"], "scope": "region",
            ]],
            "calibration_groups": [["id": "g1", "frames": "all"]],
        ]
    }
}
