import CoreGraphics
import CoreVideo
import Foundation
import Vision

/// Live capture feedback for the handheld scan (HANDHELD-PLAN §7), limited on purpose: the
/// tapped object's box from a `VNTrackObjectRequest`, whether it is in frame, blur / too fast
/// (sharpness + frame-difference flow inside the box; never "degrees turned") and distance
/// (median depth in the box). The box is written per frame as `roi`; it is feedback only,
/// never a mask. Runs on the capture queue, except the one-off seed segmentation.
///
/// Coordinates: normalised in the native landscape image, origin top-left, y down.
final class HandheldFeedback {
    struct State: Equatable {
        /// Last tracked box.
        var roi: CGRect?
        /// The tracker has the target in this frame.
        var tracking = false
        /// Seconds since the target was last tracked (0 while tracked).
        var lostSeconds = 0.0
        /// The box keeps a margin to the image edges.
        var inFrame = true
        var blurry = false
        var tooFast = false
        /// Median depth in the box (m).
        var distance: Double?
    }

    /// Provisional thresholds, pending real data (tune on the E1 clips).
    enum Limits {
        static let minConfidence: Float = 0.3
        static let edgeMargin: CGFloat = 0.02
        /// Sharpness below this share of the recent best (decaying over ~10 s) is "blurry".
        static let blurRatio = 0.35
        /// Normal flow in the box, native pixels per second (~3 px per frame at 30 fps).
        static let maxFlowPxPerSecond = 90.0
        /// Box centre speed, image heights per second.
        static let maxBoxSpeed = 0.6
        /// Tracker and measurements run on every n-th RGB frame.
        static let every = 2
        /// Grid cell (native pixels) of the frame-difference flow.
        static let cell = 16
    }

    private struct Grid {
        var values: [Float]
        var width: Int
        var height: Int
        var t: Double
    }

    private(set) var state = State()
    private let queue: DispatchQueue
    private let seedQueue = DispatchQueue(label: "scanforge.handheld.seed", qos: .userInitiated)
    private let segmenter = ObjectSegmenter()
    private var handler = VNSequenceRequestHandler()
    private var request: VNTrackObjectRequest?
    private var pendingSeed: CGPoint?
    private var seedCompletion: ((CGRect) -> Void)?
    private var seeding = false
    private var frameCount = 0
    private var lastSeen: Double?
    private var trackingSince: Double?
    private var lastCentre: (p: CGPoint, t: Double)?
    private var grid: Grid?
    private var best: (value: Double, t: Double)?

    /// `queue` is the capture source's queue (every frame arrives there).
    init(queue: DispatchQueue) {
        self.queue = queue
    }

    /// Starts following the object at `point` (any thread). The start box is the foreground
    /// instance under the tap on the next frame (Vision), or a fixed box around the tap;
    /// `completion` (capture queue) receives it.
    func seed(at point: CGPoint, completion: @escaping (CGRect) -> Void) {
        queue.async { [self] in
            pendingSeed = point
            seedCompletion = completion
        }
    }

    /// Stops tracking (any thread).
    func reset() {
        queue.async { [self] in
            pendingSeed = nil
            seedCompletion = nil
            request = nil
            grid = nil
            state = State()
        }
    }

    // MARK: - Frames (capture queue)

    func process(_ frame: inout RGBDRecordingWriter.Frame) {
        guard let pb = frame.pixelBuffer, let t = frame.rgbTime else { return }
        if let point = pendingSeed, !seeding { startSeed(point, pixelBuffer: pb, time: t) }
        guard let request else { return }
        frameCount += 1
        guard frameCount % Limits.every == 0 else { return }

        var box: CGRect?
        do {
            try handler.perform([request], on: pb, orientation: .up)
            if let observation = request.results?.first as? VNDetectedObjectObservation {
                request.inputObservation = observation
                if observation.confidence >= Limits.minConfidence { box = Self.flipY(observation.boundingBox) }
            }
        } catch {
            // The tracker gave up (e.g. its box left the image): restart it from the last box.
            if let last = state.roi { startTracker(last, time: t, keepLost: true) }
        }

        guard let b = box, b.width > 0.01, b.height > 0.01, b.midX > 0, b.midX < 1, b.midY > 0, b.midY < 1 else {
            state.tracking = false
            state.lostSeconds = lastSeen.map { max(0, t - $0) } ?? 0
            state.blurry = false
            state.tooFast = false
            lastCentre = nil
            return
        }
        let roi = b.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        let m = Limits.edgeMargin
        state.roi = roi
        state.tracking = true
        state.lostSeconds = 0
        state.inFrame = b.minX >= m && b.minY >= m && b.maxX <= 1 - m && b.maxY <= 1 - m
        lastSeen = t
        frame.info["roi"] = [Double(roi.minX), Double(roi.minY), Double(roi.maxX), Double(roi.maxY)]
        measure(pb, box: roi, time: t, depth: frame.depth, depthSize: frame.depthSize)
    }

    private func measure(_ pb: CVPixelBuffer, box: CGRect, time t: Double, depth: Data?, depthSize: (Int, Int)?) {
        let aspect = Double(CVPixelBufferGetWidth(pb)) / Double(max(CVPixelBufferGetHeight(pb), 1))
        var tooFast = false
        let centre = CGPoint(x: box.midX, y: box.midY)
        if let last = lastCentre, t > last.t {
            let dx = Double(centre.x - last.p.x) * aspect, dy = Double(centre.y - last.p.y)
            tooFast = (dx * dx + dy * dy).squareRoot() / (t - last.t) > Limits.maxBoxSpeed
        }
        lastCentre = (centre, t)

        if let luma = Self.luma(pb, box: box, previous: grid) {
            if let flow = luma.flowCells, let previous = grid, t > previous.t {
                let pxPerSecond = flow * Double(Limits.cell) / (t - previous.t)
                tooFast = tooFast || pxPerSecond > Limits.maxFlowPxPerSecond
            }
            grid = Grid(values: luma.grid, width: luma.gridWidth, height: luma.gridHeight, t: t)
            // Recent best sharpness, forgotten over ~10 s so a plainer side doesn't read as blur.
            let decayed = best.map { $0.value * exp(-(t - $0.t) / 10) } ?? 0
            best = (max(decayed, luma.sharpness), t)
            let settled = trackingSince.map { t - $0 > 1 } ?? false
            state.blurry = settled && luma.sharpness < Limits.blurRatio * (best?.value ?? 0)
        }
        state.tooFast = tooFast
        if let depth, let size = depthSize {
            state.distance = Self.medianDepth(depth, width: size.0, height: size.1, box: box)
        }
    }

    // MARK: - Seed + tracker

    private func startSeed(_ point: CGPoint, pixelBuffer: CVPixelBuffer, time: Double) {
        pendingSeed = nil
        seeding = true
        let completion = seedCompletion
        seedCompletion = nil
        // Segment a copy so the camera's buffer isn't held for the ~0.2 s the request takes.
        let copy = LabCaptureSource.deepCopy(pixelBuffer)
        let aspect = Double(CVPixelBufferGetWidth(pixelBuffer)) / Double(max(CVPixelBufferGetHeight(pixelBuffer), 1))
        let segmenter = self.segmenter
        let queue = self.queue
        seedQueue.async { [weak self] in
            let found = copy.flatMap { HandheldFeedback.instanceBox(segmenter, $0, at: point) }
            let box = found ?? HandheldFeedback.fallbackBox(at: point, aspect: aspect)
            queue.async {
                guard let self else { return }
                self.seeding = false
                guard self.pendingSeed == nil else { return }  // tapped again meanwhile: that tap wins
                self.startTracker(box, time: time, keepLost: false)
                completion?(box)
            }
        }
    }

    private func startTracker(_ box: CGRect, time: Double, keepLost: Bool) {
        let r = VNTrackObjectRequest(detectedObjectObservation: VNDetectedObjectObservation(boundingBox: Self.flipY(box)))
        r.trackingLevel = .accurate
        request = r
        handler = VNSequenceRequestHandler()
        if !keepLost {
            lastSeen = time
            trackingSince = time
            lastCentre = nil
            best = nil
            grid = nil
            state = State(roi: box, tracking: true)
        }
    }

    /// The foreground instance (Vision, rear-camera orientation) under the tap, as a native box.
    private static func instanceBox(_ segmenter: ObjectSegmenter, _ pb: CVPixelBuffer, at p: CGPoint) -> CGRect? {
        guard let result = try? segmenter.analyze(pixelBuffer: pb, classify: false) else { return nil }
        // ObjectSegmenter works in the portrait image (sensor rotated 90° clockwise).
        let id = result.instanceID(at: HandheldGeometry.portraitPoint(fromNative: p))
        guard id != 0, let instance = result.instances.first(where: { $0.index == id }) else { return nil }
        let box = HandheldGeometry.nativeRect(fromPortrait: instance.boundingBox)
        // A box covering most of the view is the table or the background, not the object.
        return box.width * box.height < 0.6 ? box : nil
    }

    private static func fallbackBox(at p: CGPoint, aspect: Double) -> CGRect {
        let h = 0.3, w = 0.3 / max(aspect, 0.1)
        let x = min(max(Double(p.x) - w / 2, 0), 1 - w)
        let y = min(max(Double(p.y) - h / 2, 0), 1 - h)
        return CGRect(x: x, y: y, width: w, height: h)
    }

    /// Vision boxes have their origin bottom-left; ours top-left (the flip is its own inverse).
    private static func flipY(_ r: CGRect) -> CGRect {
        CGRect(x: r.minX, y: 1 - r.maxY, width: r.width, height: r.height)
    }

    // MARK: - Measurements

    private struct Luma {
        var sharpness: Double
        var grid: [Float]
        var gridWidth: Int
        var gridHeight: Int
        /// Normal flow inside the box since `previous`, in grid cells.
        var flowCells: Double?
    }

    /// Laplacian variance inside the box (full resolution, subsampled to ~20k points) and a
    /// 16 px block-average grid of the whole frame; with the previous grid, the frame-difference
    /// normal flow Σ|It|·|∇I| / Σ|∇I|² over the box's cells. Luma plane of a bi-planar buffer.
    private static func luma(_ pb: CVPixelBuffer, box: CGRect, previous: Grid?) -> Luma? {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard CVPixelBufferGetPlaneCount(pb) >= 2, let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return nil }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let row = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let y = base.assumingMemoryBound(to: UInt8.self)
        let x0 = max(1, Int(box.minX * CGFloat(w))), x1 = min(w - 2, Int(box.maxX * CGFloat(w)))
        let y0 = max(1, Int(box.minY * CGFloat(h))), y1 = min(h - 2, Int(box.maxY * CGFloat(h)))
        guard x1 > x0 + 4, y1 > y0 + 4 else { return nil }

        let step = max(1, Int((Double((x1 - x0) * (y1 - y0)) / 20_000).squareRoot()))
        var sum = 0.0, sumSq = 0.0, n = 0.0
        var yy = y0
        while yy < y1 {
            let r = yy * row
            var xx = x0
            while xx < x1 {
                let lap = 4 * Int(y[r + xx]) - Int(y[r + xx - 1]) - Int(y[r + xx + 1]) - Int(y[r - row + xx]) - Int(y[r + row + xx])
                let v = Double(lap)
                sum += v
                sumSq += v * v
                n += 1
                xx += step
            }
            yy += step
        }
        let mean = sum / max(n, 1)
        let sharpness = sumSq / max(n, 1) - mean * mean

        let cell = Limits.cell
        let gw = w / cell, gh = h / cell
        guard gw > 2, gh > 2 else { return nil }
        var values = [Float](repeating: 0, count: gw * gh)
        for gy in 0..<gh {
            for gx in 0..<gw {
                var acc = 0
                for sy in stride(from: 2, to: cell, by: 4) {
                    let r = (gy * cell + sy) * row + gx * cell
                    for sx in stride(from: 2, to: cell, by: 4) { acc += Int(y[r + sx]) }
                }
                values[gy * gw + gx] = Float(acc) / 16
            }
        }

        var flow: Double?
        if let previous, previous.width == gw, previous.height == gh {
            let cx0 = max(1, x0 / cell), cx1 = min(gw - 2, x1 / cell)
            let cy0 = max(1, y0 / cell), cy1 = min(gh - 2, y1 / cell)
            var num = 0.0, den = 0.0
            if cx1 > cx0 && cy1 > cy0 {
                for gy in cy0...cy1 {
                    for gx in cx0...cx1 {
                        let i = gy * gw + gx
                        let dx = Double(values[i + 1] - values[i - 1]) / 2
                        let dy = Double(values[i + gw] - values[i - gw]) / 2
                        let g2 = dx * dx + dy * dy
                        guard g2 > 4 else { continue }
                        num += abs(Double(values[i] - previous.values[i])) * g2.squareRoot()
                        den += g2
                    }
                }
            }
            if den > 0 { flow = num / den }
        }
        return Luma(sharpness: sharpness, grid: values, gridWidth: gw, gridHeight: gh, flowCells: flow)
    }

    /// Median valid depth (m) inside the box; depth is registered to the RGB image, so the
    /// normalised box applies directly.
    private static func medianDepth(_ depth: Data, width: Int, height: Int, box: CGRect) -> Double? {
        let x0 = max(0, Int(box.minX * CGFloat(width))), x1 = min(width, Int(box.maxX * CGFloat(width)))
        let y0 = max(0, Int(box.minY * CGFloat(height))), y1 = min(height, Int(box.maxY * CGFloat(height)))
        guard x1 > x0, y1 > y0 else { return nil }
        let step = max(1, Int((Double((x1 - x0) * (y1 - y0)) / 4000).squareRoot()))
        var values: [Float] = []
        depth.withUnsafeBytes { raw in
            let f = raw.bindMemory(to: Float.self)
            guard f.count >= width * height else { return }
            var yy = y0
            while yy < y1 {
                var xx = x0
                while xx < x1 {
                    let v = f[yy * width + xx]
                    if v.isFinite && v > 0 { values.append(v) }
                    xx += step
                }
                yy += step
            }
        }
        guard values.count >= 10 else { return nil }
        values.sort()
        return Double(values[values.count / 2])
    }
}

/// Conversions between the portrait preview (the native rear image shown with orientation
/// `.right`, i.e. rotated 90° clockwise) and the native landscape image. All normalised 0...1,
/// origin top-left, y down (corner convention: 0..1 spans the whole image).
/// Portrait (u, v) shows native (x, y) = (v, 1 - u); the phone's bottom edge (gravity when
/// upright) is native +x, matching bundle.py's R_CAM_FROM_DEVICE["back"].
enum HandheldGeometry {
    static func nativePoint(fromPortrait p: CGPoint) -> CGPoint {
        CGPoint(x: p.y, y: 1 - p.x)
    }

    static func portraitPoint(fromNative p: CGPoint) -> CGPoint {
        CGPoint(x: 1 - p.y, y: p.x)
    }

    static func nativeRect(fromPortrait r: CGRect) -> CGRect {
        CGRect(x: r.minY, y: 1 - r.maxX, width: r.height, height: r.width)
    }

    static func portraitRect(fromNative r: CGRect) -> CGRect {
        CGRect(x: 1 - r.maxY, y: r.minX, width: r.height, height: r.width)
    }
}
