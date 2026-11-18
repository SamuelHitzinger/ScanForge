import Foundation

enum SurfaceCoverageState: Int, CaseIterable {
    case unknown, red, yellow, green

    var key: String {
        switch self {
        case .unknown: return "unknown"
        case .red: return "red"
        case .yellow: return "yellow"
        case .green: return "green"
        }
    }
}

enum SurfaceCoveragePolicy {
    static let capacity = 300_000
    static let maxDepthM: Float = 3
    static let minAngleDegrees = 25.0
    static let maxIncidenceDegrees = 70.0
    static let minBaselineM: Float = 0.01
    static let maxMotionBlurPX = 4.8
    static let minimumTranslationEigenRatio: Float = 0.02
    static let maximumPairingDeltaS = 0.025

    static func voxelSize(focusDistanceM: Double?) -> Float {
        focusDistanceM.map { $0.isFinite && $0 > 0.6 } == true ? 0.04 : 0.01
    }

    /// Pick only callbacks with their own motion measurement. In particular, a 5 Hz
    /// timer must not phase-lock to the unmeasured half of a 30 Hz RGB stream.
    static func samplingReady(time: Double, previous: Double, period: Double, blur: Double?) -> Bool {
        guard time.isFinite, period.isFinite, period > 0,
              let blur, blur.isFinite, blur >= 0 else { return false }
        return time - previous >= period - 1e-6
    }

    /// Prefer measured motion quality without starving pose updates when the target
    /// ROI is absent. One callback of grace also breaks a 5 Hz / 30 Hz phase lock.
    static func visualSamplingReady(time: Double, previous: Double, period: Double,
                                    fps: Double, blur: Double?) -> Bool {
        guard time.isFinite, period.isFinite, period > 0, fps.isFinite, fps > 0,
              time - previous >= period - 1e-6 else { return false }
        // Odd sensor-frame strides already alternate the measured/unmeasured
        // callbacks. Preserve their pose cadence instead of needlessly waiting.
        let stride = (period * fps).rounded()
        if stride < 10_000, Int(stride) % 2 == 1 { return true }
        return blur.map { $0.isFinite && $0 >= 0 } == true
            || time - previous >= period + 1 / fps - 1e-6
    }

    /// Synchronized callbacks can carry a depth timestamp from the previous RGB
    /// frame. Associate by timestamps of writer-admitted RGB metadata only.
    struct RGBHistory<Metadata> {
        struct Sample {
            let time: Double
            let tolerance: Double
            let metadata: Metadata
        }

        static var capacity: Int { 8 }
        static var seconds: Double { 0.2 }

        private(set) var samples: [Sample] = []

        mutating func remember(at time: Double, duration: Double?, fps: Double, metadata: Metadata) {
            guard time.isFinite, samples.last.map({ time > $0.time }) ?? true else { return }
            prune(at: time)
            let interval = duration.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
                ?? (fps.isFinite && fps > 0 ? 1 / fps : 1 / 30)
            samples.append(Sample(time: time, tolerance: min(maximumPairingDeltaS, interval / 2), metadata: metadata))
            if samples.count > Self.capacity { samples.removeFirst(samples.count - Self.capacity) }
        }

        mutating func prune(at time: Double) {
            guard time.isFinite else { return }
            samples.removeAll { time - $0.time > Self.seconds }
        }

        func nearest(to depthTime: Double) -> Sample? {
            guard depthTime.isFinite,
                  let nearest = samples.min(by: { abs(depthTime - $0.time) < abs(depthTime - $1.time) }),
                  abs(depthTime - nearest.time) <= nearest.tolerance + 1e-9 else { return nil }
            return nearest
        }
    }

    static func qualifies(point: SIMD3<Float>, normal: SIMD3<Float>, camera: SIMD3<Float>, forward: SIMD3<Float>,
                          sharp: ClosedRange<Float>?, normalMarginDegrees: Double = 0) -> Bool {
        guard let sharp, normalMarginDegrees.isFinite, (0..<45).contains(normalMarginDegrees) else { return false }
        let ray = camera - point
        let axial = -dot(ray, forward)
        return axial > 0 && axial <= maxDepthM && sharp.contains(axial)
            && dot(normal, ray) > Float(cos((maxIncidenceDegrees - normalMarginDegrees) * .pi / 180)) * sqrt(dot(ray, ray))
    }

    /// One history per fixed surface anchor. Comparing to every retained centre
    /// ensures all three counted views are pairwise independent.
    struct ViewHistory {
        private var first = SIMD3<Float>.zero
        private var second = SIMD3<Float>.zero
        private var firstMargin = 0.0
        private var secondMargin = 0.0
        private(set) var state: SurfaceCoverageState = .unknown
        private(set) var goodObservations: UInt16 = 0

        mutating func observe(centre: SIMD3<Float>, anchor: SIMD3<Float>, viewMarginDegrees: Double = 0) {
            let ray = centre - anchor
            guard dot(ray, ray) > 0, dot(ray, ray).isFinite,
                  viewMarginDegrees.isFinite, (0..<45).contains(viewMarginDegrees) else { return }
            if goodObservations < .max { goodObservations += 1 }
            switch state {
            case .unknown:
                first = centre
                firstMargin = viewMarginDegrees
                state = .red
            case .red:
                guard independent(centre, from: first, anchor: anchor, margin: viewMarginDegrees + firstMargin) else { return }
                second = centre
                secondMargin = viewMarginDegrees
                state = .yellow
            case .yellow:
                guard independent(centre, from: first, anchor: anchor, margin: viewMarginDegrees + firstMargin),
                      independent(centre, from: second, anchor: anchor, margin: viewMarginDegrees + secondMargin) else { return }
                state = .green
            case .green: break
            }
        }

        private func independent(_ centre: SIMD3<Float>, from prior: SIMD3<Float>, anchor: SIMD3<Float>, margin: Double) -> Bool {
            let ray = centre - anchor, priorRay = prior - anchor, displacement = centre - prior
            let scale = sqrt(dot(ray, ray)) * sqrt(dot(priorRay, priorRay))
            let baseline = minBaselineM - 1e-9
            return dot(displacement, displacement) >= baseline * baseline && scale > 0
                && dot(ray, priorRay) <= Float(cos((minAngleDegrees + margin) * .pi / 180)) * scale
        }
    }

    private static func dot(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float {
        a.x * b.x + a.y * b.y + a.z * b.z
    }

    /// Extreme eigenvalues of a real symmetric 3 × 3 translation information matrix,
    /// evaluated before introducing the rotation prior or dividing by sample count.
    static func eigenRatio(xx: Double, xy: Double, yy: Double, xz: Double, yz: Double, zz: Double) -> Float? {
        let mean = (xx + yy + zz) / 3
        guard mean.isFinite, mean > 0 else { return nil }
        let a = xx - mean, b = yy - mean, c = zz - mean
        let spread = sqrt((a * a + b * b + c * c + 2 * (xy * xy + xz * xz + yz * yz)) / 6)
        guard spread.isFinite else { return nil }
        if spread <= mean * 1e-12 { return 1 }
        let u = a / spread, v = b / spread, w = c / spread
        let x = xy / spread, y = xz / spread, z = yz / spread
        let determinant = u * v * w + 2 * x * y * z - u * z * z - v * y * y - w * x * x
        let phase = acos(max(-1, min(1, determinant / 2))) / 3
        let largest = mean + 2 * spread * cos(phase)
        let smallest = mean + 2 * spread * cos(phase + 2 * .pi / 3)
        return largest > 0 ? Float(max(0, smallest / largest)) : nil
    }
}
