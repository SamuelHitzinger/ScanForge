import CoreGraphics

/// The only boundary for preview/Vision -> bundle coordinates. native_norm spans image
/// edges: pixel centre (x,y) -> ((x+0.5)/width, (y+0.5)/height). Stored pixels are never
/// mirrored or rotated. Rear native landscape has the device bottom on image RIGHT.
/// A rear portrait preview rotates native pixels clockwise: (u,v) = (1-y,x).
enum HandheldCoordinates {
    enum Rotation { case none, clockwise, half, counterclockwise }

    static func displayPoint(_ p: CGPoint, rotation: Rotation, mirrored: Bool) -> CGPoint {
        let q: CGPoint
        switch rotation {
        case .none: q = p
        case .clockwise: q = CGPoint(x: 1 - p.y, y: p.x)
        case .half: q = CGPoint(x: 1 - p.x, y: 1 - p.y)
        case .counterclockwise: q = CGPoint(x: p.y, y: 1 - p.x)
        }
        return CGPoint(x: mirrored ? 1 - q.x : q.x, y: q.y)
    }

    static func nativePoint(_ p: CGPoint, rotation: Rotation, mirrored: Bool) -> CGPoint {
        let q = CGPoint(x: mirrored ? 1 - p.x : p.x, y: p.y)
        switch rotation {
        case .none: return q
        case .clockwise: return CGPoint(x: q.y, y: 1 - q.x)
        case .half: return CGPoint(x: 1 - q.x, y: 1 - q.y)
        case .counterclockwise: return CGPoint(x: 1 - q.y, y: q.x)
        }
    }

    /// Undo centring, aspect fill crop (or fit letterbox), mirror and rotation, in that order.
    static func previewTap(_ tap: CGPoint, view: CGSize, native: CGSize,
                           rotation: Rotation = .clockwise, mirrored: Bool = false,
                           aspectFill: Bool = true) -> CGPoint? {
        guard view.width > 0, view.height > 0, native.width > 0, native.height > 0 else { return nil }
        let size = displaySize(native, rotation: rotation)
        let scale = aspectFill ? max(view.width / size.width, view.height / size.height)
                               : min(view.width / size.width, view.height / size.height)
        let width = size.width * scale, height = size.height * scale
        let p = CGPoint(x: (tap.x - (view.width - width) / 2) / width,
                        y: (tap.y - (view.height - height) / 2) / height)
        guard p.x >= 0, p.x <= 1, p.y >= 0, p.y <= 1 else { return nil }
        return nativePoint(p, rotation: rotation, mirrored: mirrored)
    }

    static func displaySize(_ size: CGSize, rotation: Rotation) -> CGSize {
        switch rotation {
        case .none, .half: return size
        case .clockwise, .counterclockwise: return CGSize(width: size.height, height: size.width)
        }
    }

    /// Vision .up sees native pixels but has a lower-left origin. Box flip is self-inverse.
    static func visionBoxToNative(_ r: CGRect) -> CGRect {
        CGRect(x: r.minX, y: 1 - r.minY - r.height, width: r.width, height: r.height)
    }
    static func nativeBoxToVision(_ r: CGRect) -> CGRect { visionBoxToNative(r) }

    static func previewBox(_ r: CGRect, view: CGSize, native: CGSize,
                           rotation: Rotation, mirrored: Bool, aspectFill: Bool) -> CGRect {
        let a = displayPoint(CGPoint(x: r.minX, y: r.minY), rotation: rotation, mirrored: mirrored)
        let b = displayPoint(CGPoint(x: r.maxX, y: r.maxY), rotation: rotation, mirrored: mirrored)
        let size = displaySize(native, rotation: rotation)
        let scale = aspectFill ? max(view.width / size.width, view.height / size.height)
                               : min(view.width / size.width, view.height / size.height)
        let w = size.width * scale, h = size.height * scale
        return CGRect(x: (view.width - w) / 2 + min(a.x, b.x) * w,
                      y: (view.height - h) / 2 + min(a.y, b.y) * h,
                      width: abs(a.x - b.x) * w, height: abs(a.y - b.y) * h)
    }

    /// A native normalised point on the preview (the inverse of `previewTap`).
    static func previewPoint(_ p: CGPoint, view: CGSize, native: CGSize,
                             rotation: Rotation, mirrored: Bool, aspectFill: Bool) -> CGPoint {
        let a = displayPoint(p, rotation: rotation, mirrored: mirrored)
        let size = displaySize(native, rotation: rotation)
        let scale = aspectFill ? max(view.width / size.width, view.height / size.height)
                               : min(view.width / size.width, view.height / size.height)
        let w = size.width * scale, h = size.height * scale
        return CGPoint(x: (view.width - w) / 2 + a.x * w, y: (view.height - h) / 2 + a.y * h)
    }

    static func roi(_ r: CGRect) -> [Double] {
        let b = r.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        return [Double(b.minX), Double(b.minY), Double(b.maxX), Double(b.maxY)]
    }

    static func seed(frameID: Int, time: Double, point: CGPoint, prompt: String?) -> [String: Any] {
        var out: [String: Any] = ["frame_id": frameID, "t": time, "x": Double(point.x), "y": Double(point.y),
                                  "space": "native_norm", "image_revision": "native-v1"]
        if let prompt, !prompt.isEmpty { out["prompt"] = prompt }
        return out
    }
}
