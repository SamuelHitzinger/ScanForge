import Foundation

/// Sampled full-range Y, independent of Vision. Absolute thresholds are provisional.
struct CaptureLight {
    let mean: Double
    let dark: Double
    let bright: Double
    let p95: Int

    // Require widespread clipping AND a very bright subject. Small reflections, white
    // backgrounds behind a dark object and ordinary low-contrast surfaces should do nothing.
    var direction: Int {
        if bright > 0.08 && mean > 185 { return -1 }
        if p95 < 50 || (dark > 0.20 && mean < 45 && bright < 0.005) { return 1 }
        return 0
    }

    struct Reading {
        let centre: CaptureLight
        let subject: CaptureLight
        var direction: Int { centre.direction == subject.direction ? centre.direction : 0 }

        func needsTorch(meterISOSeconds: Double, workflow: CaptureWorkflow) -> Bool {
            meterISOSeconds.isFinite && meterISOSeconds > AutomaticCameraSetup.motionBound(for: workflow)
                * AutomaticCameraSetup.darkISO && centre.mean < 110 && subject.mean < 110
                && centre.bright < 0.01 && subject.bright < 0.005
        }
    }

    /// Hold one direction across consecutive samples. Treat discontinuities, a lost
    /// target and conflicting readings as new evidence, never as elapsed hold time.
    struct Persistence {
        private var since = 0.0
        private var previous = -Double.infinity
        private var direction = 0

        mutating func observe(_ value: Int, at time: Double) -> Int {
            guard time.isFinite else { self = Self(); return 0 }
            if direction != value || time <= previous || time - previous > 0.15 {
                direction = value
                since = time
            }
            previous = time
            return time - since >= 0.5 ? direction : 0
        }
    }

    /// Control gain relative to the initial shutter. The caller converts the
    /// readback and request into equivalent ISO when shutter time changes.
    struct Gain {
        let initialISO: Double
        private var persistence = Persistence()
        private var lastChange = -Double.infinity
        private var pending: Double?
        private(set) var disabled = false

        init(initialISO: Double) { self.initialISO = initialISO }

        // No command reached the sensor. Keep the rate limit so contention cannot
        // cause a configuration attempt on every frame, but expect no readback.
        var awaitingReadback: Bool { pending != nil }
        mutating func configurationFailed() { pending = nil }

        mutating func request(direction: Int, at time: Double, iso: Double, minimum: Double, maximum: Double) -> Double? {
            guard !disabled, [initialISO, iso, minimum, maximum].allSatisfy({ $0.isFinite && $0 > 0 }),
                  minimum <= maximum, time.isFinite else { return nil }
            let held = persistence.observe(direction, at: time)
            if let pending {
                guard abs(iso - pending) <= max(1, pending * 0.035) else {
                    if time - lastChange > 1 { disabled = true }
                    return nil
                }
                self.pending = nil
            }
            guard held == 1 || held == -1, time - lastChange >= 0.25 else { return nil }
            let lower = max(minimum, initialISO / exp2(1.5))
            let upper = min(maximum, initialISO * exp2(1.5))
            guard lower <= upper else { return nil }
            let target = min(upper, max(lower, iso * exp2(0.1 * Double(held))))
            // The unchanged ISO must always lie outside the readback tolerance.
            guard (target - iso) * Double(held) > max(2, target * 0.035) else { return nil }
            lastChange = time
            pending = target
            return target
        }
    }
}

/// A fluctuating auto-adjustment flag needn't prevent taking a lock. A lens that is
/// still travelling must never qualify. The ordinary post-lock verification still runs.
struct LensStability {
    private var samples: [(time: Double, position: Double)] = []

    mutating func observe(_ position: Double, at time: Double) -> Bool {
        guard time.isFinite, position.isFinite, (0...1).contains(position) else {
            samples.removeAll()
            return false
        }
        if let last = samples.last, time <= last.time || time - last.time > 0.15 { samples.removeAll() }
        samples.removeAll { time - $0.time > 0.65 }
        samples.append((time, position))
        guard let first = samples.first, time - first.time >= 0.5 else { return false }
        let positions = samples.map(\.position)
        return (positions.max() ?? 1) - (positions.min() ?? 0) <= 0.008
    }
}
