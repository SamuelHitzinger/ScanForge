import Foundation

/// Preview-only signals. Row averages are compared between adjacent frames so
/// a stationary striped subject cannot trigger a flicker correction by itself.
struct CaptureMeter {
    private var previous: [Double] = []
    private var previousTime = -Double.infinity
    private var measurements: [(t: Double, speed: Double?, band: Bool)] = []

    mutating func add(rows: [Double], speed: Double?, time: Double) {
        guard time.isFinite, rows.count >= 12, rows.allSatisfy(\.isFinite) else { return }
        if time <= previousTime || time - previousTime > 0.15 { self = Self() }
        defer { previous = rows; previousTime = time }
        guard previous.count == rows.count else { return }
        let delta = zip(rows, previous).map { $0.0 - $0.1 }
        let mean = delta.reduce(0, +) / Double(delta.count)
        let residual = delta.map { $0 - mean }
        let energy = residual.reduce(0) { $0 + $1 * $1 }
        let smooth = zip(residual, residual.dropFirst()).reduce(0.0) { $0 + $1.0 * $1.1 }
        let valid = speed.flatMap { $0.isFinite && $0 >= 0 ? $0 : nil }
        let band = energy > Double(rows.count) * 9 && smooth > energy * 0.65 && (valid ?? 1) < 0.06
        measurements.removeAll { time - $0.t > 0.65 }
        measurements.append((time, valid, band))
    }

    var speed: Double? {
        let values = measurements.compactMap { $0.speed }.sorted()
        guard values.count >= 6 else { return nil }
        return values[values.count * 9 / 10]
    }

    var banding: Bool {
        measurements.count >= 8 && measurements.filter { $0.band }.count * 2 >= measurements.count
    }

    // Local mains is only a hint after observed stripes. Never assume a frequency
    // from scene brightness. Unsupported regions keep the motion-safe shutter.
    static func mains(_ region: String?) -> Int? {
        switch region {
        case "US", "CA", "MX", "KR", "TW", "BR": return 60
        case "CH", "DE", "AT", "FR", "IT", "GB", "ES", "NL", "BE", "AU", "NZ", "IN", "CN", "SE", "PL": return 50
        default: return nil
        }
    }

    static func shutter(brightness: Double, minimum: Double, maximum: Double, minISO: Double,
                        speed: Double?, mains: Int?, workflow: CaptureWorkflow) -> Double {
        let original = min(maximum, max(minimum, brightness / AutomaticCameraSetup.preferredISO))
        guard let speed, speed.isFinite, speed >= 0 else { return original }
        // The tap is usually steadier than the orbit. Reserve headroom for
        // later motion, especially when the subject will turn independently.
        let bound = min(maximum, CaptureWarnings.maxBlurWidthFraction / max(speed, 0.001))
        if let mains, mains == 50 || mains == 60 {
            let snapped = 0.5 / Double(mains)
            if snapped >= minimum, snapped <= bound, brightness >= minISO * snapped { return snapped }
        }
        let knee = workflow == .stationary ? 0.005 : 0.004
        let quiet = min(knee, brightness / minISO)
        return max(minimum, min(bound, max(original, quiet)))
    }
}

/// Count useful time in half-second windows. A missing box is unknown, never a
/// failed window. For a standing object also count distinct camera directions.
struct ScanProgress {
    static func usable(trusted: Bool, moving: Bool, clipped: Bool, blurry: Bool) -> Bool? {
        guard trusted else { return nil }
        return !moving && !clipped && !blurry
    }
    private var lastBucket = -1
    private var accepted = false
    private(set) var good = 0
    private(set) var sampled = 0
    private var views: [[Double]] = []
    var directions: Int { views.count }
    mutating func observe(elapsed: Double, usable: Bool, attitude: [Double]?) {
        guard elapsed.isFinite, elapsed >= 0, elapsed < 600 else { return }
        let bucket = Int(elapsed * 2)
        guard bucket >= lastBucket else { return }
        if bucket != lastBucket { lastBucket = bucket; sampled += 1; accepted = false }
        guard usable, !accepted else { return }
        accepted = true
        good += 1
        guard let q = attitude, q.count == 4, q.allSatisfy(\.isFinite),
              abs(q.reduce(0) { $0 + $1 * $1 } - 1) < 0.02 else { return }
        // Camera forward axis in the CoreMotion reference frame. Ignore roll.
        let x = q[0], y = q[1], z = q[2], w = q[3]
        let axis = [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
        if !views.contains(where: { v in v[0]*axis[0] + v[1]*axis[1] + v[2]*axis[2] > 0.9848 }) {
            views.append(axis)
        }
    }
    func needsMore(stationary: Bool) -> Bool {
        sampled >= 60 && (good < 96 || (stationary && directions > 0 && directions < 22))
    }
}

/// Require a sustained change in measured distance and visible defocus before
/// attempting a single AF sweep. Brief occlusions and shaking reset the hold.
struct FocusCheckpoint {
    static func measured(_ info: [String: Any]) -> Bool { info["roi_flow_px_per_s"] != nil }
    private var since: Double?
    private var anchor = 0.0
    private var last = -Double.infinity
    private var previous = -Double.infinity
    private var count = 0
    mutating func ready(time: Double, distance: Double?, eligible: Bool) -> Bool {
        defer { previous = time }
        guard eligible, let distance, distance.isFinite, distance > 0, time.isFinite,
              count < 3, time - last >= 6 else { since = nil; return false }
        if since == nil || time <= previous || time - previous > 0.16 || abs(distance - anchor) > distance * 0.06 {
            since = time
            anchor = distance
        }
        guard let since, time - since >= 1.2 else { return false }
        last = time
        count += 1
        self.since = nil
        return true
    }
}

/// Trade shutter time against ISO without changing nominal brightness. Never
/// lengthen the exposure on the basis of a still phone alone in an in-hand scan.
struct MotionShutter {
    private var demand = CaptureLight.Persistence()
    private var changed = -Double.infinity

    mutating func step(at t: Double, motion: Double?, seconds: Double, initial: Double, bound: Double,
                       iso: Double, minISO: Double, maxISO: Double) -> Double? {
        guard let motion, motion.isFinite, motion >= 0, seconds > 0, initial > 0,
              minISO > 0, maxISO >= minISO, iso.isFinite && iso > 0 else {
            demand = CaptureLight.Persistence()
            return nil
        }
        let blur = seconds * motion
        let direction = blur > 0.0018 ? -1 : (blur < 0.0007 && iso > minISO * 1.25 ? 1 : 0)
        let held = demand.observe(direction, at: t)
        guard held != 0, t - changed >= 0.6 else { return nil }
        let proposed = seconds * exp2(Double(held) / 4)
        let low = max(0.001, initial / 2, seconds * iso / maxISO)
        let high = min(bound, initial * 2, seconds * iso / minISO)
        guard high >= low else { return nil }
        let next = min(high, max(low, proposed))
        guard Double(held) * (next - seconds) > seconds * 0.06 else { return nil }
        changed = t
        return next
    }
}
