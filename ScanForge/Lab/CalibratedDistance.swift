import Foundation

/// Advisory rear-AVF distance only. No images, depth buffers or poses are retained.
/// Integer pixel centres on both grids; native_norm ROI spans pixel edges.
/// See docs/CAPTURE-INPUT-QUALITY.md for the explicitly experimental RGB lens model.
struct CalibratedDistance {
    static let version = 1
    static let historySeconds = 0.2
    static let displaySeconds = 0.15
    struct Intrinsics {
        let fx: Double, fy: Double, cx: Double, cy: Double
        init?(_ raw: Any?, reference: Any?, width: Int, height: Int, origin: String?) {
            guard let k = CalibratedDistance.numbers(raw), k.count == 9,
                  let ref = CalibratedDistance.numbers(reference), ref.count == 2,
                  k.allSatisfy({ $0.isFinite }), ref.allSatisfy({ $0.isFinite && $0 > 0 }),
                  width > 0, height > 0, k[0] > 0, k[4] > 0,
                  abs(k[1]) < 1e-8, abs(k[3]) < 1e-8,
                  abs(k[6]) < 1e-8, abs(k[7]) < 1e-8, abs(k[8] - 1) < 1e-8,
                  origin == "top_left_pixel_corner" else { return nil }
            let sx = Double(width) / ref[0], sy = Double(height) / ref[1]
            guard abs(sx / sy - 1) < 0.01 else { return nil } // Unknown crop: do not invent one.
            fx = sx * k[0]; fy = sy * k[4]
            cx = sx * k[2] - 0.5; cy = sy * k[5] - 0.5
            guard fx.isFinite, fy.isFinite, fx > 0, fy > 0, cx.isFinite, cy.isFinite else { return nil }
        }
    }
    struct ROI {
        let time: Double, tolerance: Double
        let box: [Double]
        let width: Int, height: Int
        let k: Intrinsics?
    }
    struct Result {
        var state: String
        var roiTime: Double?
        var depthTime: Double?
        var tolerance: Double?
        var median: Double?
        var sampled = 0
        var valid = 0
        var metadata: [String: Any] {
            var out: [String: Any] = ["version": CalibratedDistance.version, "state": state,
                "sampled_n": sampled, "valid_n": valid,
                "model": "rear-own-ray-v1"] // Full assumptions live once in the manifest policy.
            if let roiTime { out["roi_rgb_pts"] = roiTime }
            if let depthTime { out["depth_timestamp"] = depthTime }
            if let roiTime, let depthTime { out["rgb_minus_depth_s"] = roiTime - depthTime }
            if let tolerance { out["tolerance_s"] = tolerance }
            if let median { out["median_z_m"] = median }
            return out
        }
    }
    private(set) var history: [ROI] = []
    private(set) var generation = 0

    mutating func reset() { history.removeAll(keepingCapacity: true); generation += 1 }

    mutating func remember(time: Double, duration: Double?, fps: Double, box: [Double], width: Int, height: Int, info: [String: Any]) {
        guard time.isFinite, box.count == 4, box.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 1 }),
              box[2] > box[0], box[3] > box[1] else { return }
        if let last = history.last, time <= last.time { reset() }
        history.removeAll { time - $0.time > Self.historySeconds }
        let interval = duration.flatMap { $0.isFinite && $0 > 0 ? $0 : nil } ?? (fps.isFinite && fps > 0 ? 1 / fps : 1 / 30)
        history.append(ROI(time: time, tolerance: min(0.025, interval / 2), box: box, width: width, height: height,
            k: Intrinsics(info["K"], reference: info["K_ref"], width: width, height: height, origin: info["K_pixel_origin"] as? String)))
        if history.count > 4 { history.removeFirst(history.count - 4) }
    }

    func measure(depth: Data?, width: Int, height: Int, time: Double?, now: Double,
                 calibration: [String: Any]?, flaggedDrop: Bool = false) -> Result {
        var result = Result(state: "no_depth", depthTime: time.flatMap { $0.isFinite ? $0 : nil })
        if flaggedDrop { result.state = "depth_flagged_drop"; return result }
        guard let depth, let time, time.isFinite, now.isFinite else { return result }
        guard now >= time - 1e-9, now - time <= Self.historySeconds else { result.state = "depth_outside_history"; return result }
        guard let roi = history.min(by: { abs($0.time-time) < abs($1.time-time) }),
              abs(roi.time-time) <= roi.tolerance + 1e-9, now - roi.time <= Self.historySeconds else {
            result.state = history.last.map { time > $0.time } == true ? "roi_not_yet_available" : "no_roi_within_tolerance"
            return result
        }
        result.roiTime = roi.time; result.tolerance = roi.tolerance
        guard let rgb = roi.k else { result.state = "rgb_K_unavailable"; return result }
        guard width > 0, height > 0, width <= 4096, height <= 4096, depth.count == width * height * 4,
              let cal = calibration, cal["source"] as? String == "AVCameraCalibrationData",
              (cal["version"] as? NSNumber)?.intValue == 2,
              cal["registered_to_rgb"] as? Bool == true,
              cal["depth_to_rgb_kind"] as? String == "already_registered",
              cal["depth_to_rgb_direction"] as? String == "depth_to_rgb", cal["depth_to_rgb_units"] as? String == "m",
              let transform = Self.numbers(cal["depth_to_rgb"]), transform.count == 16,
              transform.enumerated().allSatisfy({ $0.element.isFinite && abs($0.element - ($0.offset % 5 == 0 ? 1 : 0)) < 1e-8 }),
              let kd = Intrinsics(cal["depth_intrinsics"], reference: cal["depth_intrinsics_reference"],
                  width: width, height: height, origin: cal["pixel_origin"] as? String),
              let lens = Lens(cal) else { result.state = "depth_cal_unavailable_or_invalid"; return result }
        guard abs((Double(roi.width)/Double(roi.height))/(lens.rw/lens.rh)-1) < 0.01,
              abs((Double(width)/Double(height))/(lens.rw/lens.rh)-1) < 0.01 else {
            result.state = "lens_grid_aspect_mismatch"; return result
        }
        // Bound all per-sample work to <=4096 original depth pixels. No interpolation,
        // filling or physical LiDAR extrinsic: registered depth already shares RGB's frame.
        var step = max(1, Int(ceil(sqrt(Double(width * height) / 4096))))
        while ((width+step-1)/step) * ((height+step-1)/step) > 4096 { step += 1 }
        var values: [Float] = []
        depth.withUnsafeBytes { raw in
            for y in stride(from: 0, to: height, by: step) {
                for x in stride(from: 0, to: width, by: step) {
                    let rect = lens.map(Double(x), Double(y), width: width, height: height, inverse: true)
                    let rx = (rect.0-kd.cx)/kd.fx, ry = (rect.1-kd.cy)/kd.fy
                    let uv = lens.map(rgb.fx*rx+rgb.cx, rgb.fy*ry+rgb.cy, width: roi.width, height: roi.height, inverse: false)
                    let u = (uv.0+0.5)/Double(roi.width), v = (uv.1+0.5)/Double(roi.height)
                    guard u >= roi.box[0], u < roi.box[2], v >= roi.box[1], v < roi.box[3] else { continue }
                    result.sampled += 1
                    let z = raw.loadUnaligned(fromByteOffset: (y * width + x) * 4, as: Float.self)
                    if z.isFinite && z > 0 { values.append(z) }
                }
            }
        }
        result.valid = values.count
        guard values.count >= 10, values.count * 2 >= result.sampled else { result.state = "insufficient_valid_support"; return result }
        values.sort()
        result.median = Double(values[values.count / 2]); result.state = "measured_experimental_rgb_model"
        return result
    }

    static func numbers(_ value: Any?) -> [Double]? { (value as? [NSNumber])?.map { $0.doubleValue } }

    /// Forward Apple LUT: rectified -> distorted in its RAW CORNER reference domain.
    /// Numerically invert the monotone forward table, matching capture_calibration.py.
    struct Lens {
        let values: [Double], cx: Double, cy: Double, rw: Double, rh: Double, radius: Double
        init?(_ cal: [String: Any]) {
            guard cal["pixel_origin"] as? String == "top_left_pixel_corner",
                  let ref = CalibratedDistance.numbers(cal["intrinsics_reference"]), ref.count == 2,
                  ref.allSatisfy({ $0.isFinite && $0 > 0 }),
                  let center = CalibratedDistance.numbers(cal["distortion_center"]), center.count == 2,
                  center.allSatisfy({ $0.isFinite }) else { return nil }
            rw = ref[0]; rh = ref[1]; cx = center[0]; cy = center[1]
            radius = hypot(max(cx, rw-cx), max(cy, rh-cy))
            guard radius.isFinite, radius > 0 else { return nil }
            if cal["rectified"] as? Bool == true { values = [0, 0] }
            else {
                guard let lut = CalibratedDistance.numbers(cal["distortion_lut"]), lut.count >= 2, lut.count <= 2048,
                      lut.allSatisfy({ $0.isFinite && 1 + $0 > 0 }) else { return nil }
                values = lut
            }
            let dr = radius / Double(values.count - 1)
            for i in 0..<(values.count - 1) {
                let slope = (values[i+1]-values[i])/dr
                guard 1+values[i]+Double(i)*dr*slope > 0,
                      1+values[i+1]+Double(i+1)*dr*slope > 0 else { return nil }
            }
        }
        func magnification(_ r: Double) -> Double {
            let index = min(Double(values.count-1), max(0, r/radius*Double(values.count-1)))
            let i = min(values.count-2, Int(index)), weight = index-Double(i)
            return 1 + values[i]*(1-weight) + values[i+1]*weight
        }
        func map(_ x: Double, _ y: Double, width: Int, height: Int, inverse: Bool) -> (Double, Double) {
            let dx = (x+0.5)*rw/Double(width)-cx, dy = (y+0.5)*rh/Double(height)-cy
            let r = hypot(dx, dy)
            guard r.isFinite else { return (.nan, .nan) }
            var scale = magnification(r)
            if inverse && r > 0 {
                var lo = 0.0, hi = max(radius, r/(1+values[values.count-1]))
                for _ in 0..<28 {
                    let mid = (lo+hi)/2
                    if mid*magnification(mid) < r { lo = mid } else { hi = mid }
                }
                scale = (lo+hi)/2/r
            }
            return ((cx+dx*scale)*Double(width)/rw-0.5, (cy+dy*scale)*Double(height)/rh-0.5)
        }
    }
}
