import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// A lasso round part of an object (docs/SCAN-MODES.md, milestone 3). The user taps the object as usual (the tap tracks
/// the whole object), then draws loops round the parts to keep. A part is the whole physical part, back and thickness
/// included (user answer 1), and only it is delivered; the whole object is tracked and reconstructed (user answer 2).
///
/// Each loop is drawn on the preview and kept as fractions of the tracked object's box; on the first recorded frame it
/// is placed in the box again (as the Surface rectangle is) and committed with the tap as the recording's
/// `scan_request`. Coordinates are normalised in the native landscape image (`native_norm`).
enum PartSelection {
    static let maxParts = 4
    static let maxVertices = 256
    /// A loop enclosing less than this (normalised area) is a stray stroke, not a part.
    static let minimumArea = 0.0004

    /// The drawn path, simplified (Douglas-Peucker, `tolerance` in normalised units) and validated as a simple loop
    /// inside the image; nil when it is too small, too short or crosses itself.
    static func loop(_ path: [CGPoint], tolerance: CGFloat = 0.004) -> [CGPoint]? {
        let inside = path.filter { $0.x.isFinite && $0.y.isFinite }
            .map { CGPoint(x: min(1, max(0, $0.x)), y: min(1, max(0, $0.y))) }
        guard inside.count >= 3 else { return nil }
        var simple = simplify(inside, tolerance: tolerance)
        if simple.count > 3, let first = simple.first, let last = simple.last,
           hypot(Double(first.x - last.x), Double(first.y - last.y)) < Double(tolerance) {
            simple.removeLast()
        }
        guard simple.count >= 3, simple.count <= maxVertices, SurfaceSelection.area(simple) >= minimumArea,
              !selfIntersecting(simple) else { return nil }
        return simple
    }

    static func simplify(_ points: [CGPoint], tolerance: CGFloat) -> [CGPoint] {
        guard points.count > 2 else { return points }
        var keep = [Bool](repeating: false, count: points.count)
        keep[0] = true
        keep[points.count - 1] = true
        var stack = [(0, points.count - 1)]
        while let range = stack.popLast() {
            let (a, b) = range
            guard b > a + 1 else { continue }
            var best = -1.0, index = a
            for i in (a + 1)..<b {
                let d = distance(points[i], points[a], points[b])
                if d > best { best = d; index = i }
            }
            if best > Double(tolerance) {
                keep[index] = true
                stack.append((a, index))
                stack.append((index, b))
            }
        }
        return points.enumerated().filter { keep[$0.offset] }.map(\.element)
    }

    private static func distance(_ p: CGPoint, _ a: CGPoint, _ b: CGPoint) -> Double {
        let dx = Double(b.x - a.x), dy = Double(b.y - a.y)
        let length = (dx * dx + dy * dy).squareRoot()
        guard length > 0 else { return hypot(Double(p.x - a.x), Double(p.y - a.y)) }
        return abs(dx * Double(a.y - p.y) - Double(a.x - p.x) * dy) / length
    }

    /// Whether two non-adjacent edges of the closed loop cross.
    static func selfIntersecting(_ loop: [CGPoint]) -> Bool {
        let n = loop.count
        func cross(_ o: CGPoint, _ a: CGPoint, _ b: CGPoint) -> Double {
            Double((a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x))
        }
        for i in 0..<n {
            let a = loop[i], b = loop[(i + 1) % n]
            var j = i + 2
            let last = i == 0 ? n - 2 : n - 1                 // edge n-1 touches edge 0
            while j <= last {
                defer { j += 1 }
                let c = loop[j], d = loop[(j + 1) % n]
                let d1 = cross(a, b, c), d2 = cross(a, b, d), d3 = cross(c, d, a), d4 = cross(c, d, b)
                if (d1 > 0) != (d2 > 0), (d3 > 0) != (d4 > 0), d1 != 0, d2 != 0, d3 != 0, d4 != 0 { return true }
            }
        }
        return false
    }

    /// The recording's `scan_request`: the tap that tracks the whole object (it is the recording's seed) and one
    /// output-only lasso per part, all on the recorded frame `frameID`. Nil without a part, or with an invalid one.
    static func scanRequest(frameID: Int, time: Double, tap: CGPoint, prompt: String?, parts: [[CGPoint]],
                            mode: String = "normal_object") -> [String: Any]? {
        guard ["normal_object", "small_object", "large_object"].contains(mode), frameID >= 0, time.isFinite,
              !parts.isEmpty, parts.count <= maxParts, (0...1).contains(tap.x), (0...1).contains(tap.y) else { return nil }
        let loops = parts.compactMap { loop($0, tolerance: 0) }
        guard loops.count == parts.count else { return nil }
        var tapSelection: [String: Any] = [
            "id": "s1", "kind": "tap", "frame_id": frameID, "t": time, "space": "native_norm",
            "image_revision": "native-v1", "geometry": ["point": [Double(tap.x), Double(tap.y)]],
            "operation": "include", "roles": ["tracking"], "scope": "whole_object",
        ]
        if let prompt, !prompt.isEmpty { tapSelection["prompt"] = prompt }
        let lassos: [[String: Any]] = loops.enumerated().map { index, loop in
            ["id": "p\(index + 1)", "kind": "lasso", "frame_id": frameID, "t": time, "space": "native_norm",
             "image_revision": "native-v1", "geometry": ["polygon": loop.map { [Double($0.x), Double($0.y)] }],
             "operation": "include", "roles": ["output"], "scope": "part"]
        }
        return [
            "schema": SurfaceSelection.schema, "mode": mode,
            "target": ["id": "target-1", "kind": "rigid_object"],
            "tracking": ["source": "selections"],
            "selections": [tapSelection] + lassos,
            "calibration_groups": [["id": "g1", "frames": "all"]],
        ]
    }
}
