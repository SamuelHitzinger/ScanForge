import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// Several tapped objects scanned as one rigid object (docs/SCAN-MODES.md, milestone 2).
///
/// The first tap selects the object as before. Further taps on the preview add objects that move together with it;
/// tapping inside an added object's box removes it. Each added object is followed by its own box tracker until the
/// first recorded frame, where every object's box centre is committed together: the recording's `seed` stays the
/// first object (unchanged for the PC), and `scan_request` lists every tap on that same frame. Coordinates are
/// normalised in the native landscape image, origin top-left (`native_norm`), like the seed.
enum MultiTapSelection {
    /// Objects of one scan, the first included (the PC segments each one separately).
    static let maxObjects = 8
    static let schema = "scanforge-scan-request-v1"

    /// Index of the added object whose box contains `point`, the last one drawn first; nil when none does.
    static func hit(_ point: CGPoint, boxes: [CGRect]) -> Int? {
        for index in boxes.indices.reversed() where boxes[index].contains(point) {
            return index
        }
        return nil
    }

    /// Whether another object may be added next to the first one and `added` others.
    static func canAdd(added: Int) -> Bool { added + 1 < maxObjects }

    /// The recording's `scan_request` for the first object at `points[0]` and the added ones after it, all on the
    /// recorded frame `frameID` at `time`; nil for a single object (the PC treats the seed alone as that request).
    /// The first selection repeats the seed exactly (frame, point, time, prompt), which the PC checks.
    /// `mode`: "normal_object" (the default), "small_object" or "large_object". A single tap in Normal needs no
    /// request (the PC treats the seed alone as that); in Small or Large it states the mode.
    static func scanRequest(frameID: Int, time: Double, points: [CGPoint], prompt: String?,
                            mode: String = "normal_object") -> [String: Any]? {
        guard ["normal_object", "small_object", "large_object"].contains(mode),
              points.count >= (mode == "normal_object" ? 2 : 1), points.count <= maxObjects, frameID >= 0, time.isFinite,
              points.allSatisfy({ $0.x.isFinite && $0.y.isFinite && (0...1).contains($0.x) && (0...1).contains($0.y) })
        else { return nil }
        let selections: [[String: Any]] = points.enumerated().map { index, point in
            var selection: [String: Any] = [
                "id": "s\(index + 1)", "kind": "tap", "frame_id": frameID, "t": time,
                "space": "native_norm", "image_revision": "native-v1",
                "geometry": ["point": [Double(point.x), Double(point.y)]],
                "operation": "include", "roles": ["tracking", "output"], "scope": "whole_object",
            ]
            if index == 0, let prompt, !prompt.isEmpty { selection["prompt"] = prompt }
            return selection
        }
        return [
            "schema": schema, "mode": mode,
            "target": ["id": "target-1", "kind": "rigid_object"],
            "tracking": ["source": "selections"],
            "selections": selections,
            "calibration_groups": [["id": "g1", "frames": "all"]],
        ]
    }
}
