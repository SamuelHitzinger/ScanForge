import Foundation

/// Pure policy decisions, shared with the small platform-independent test package.
enum CaptureExposurePolicy: String, CaseIterable, Identifiable {
    case legacy, cap8, cap4
    var id: String { rawValue }
    var title: String {
        switch self {
        case .legacy: return "Legacy (default)"
        case .cap8: return "8 ms ceiling (experimental)"
        case .cap4: return "4 ms ceiling (experimental)"
        }
    }
    var requestedSeconds: Double? {
        switch self { case .legacy: return nil; case .cap8: return 0.008; case .cap4: return 0.004 }
    }
    func ceiling(minimum: Double, maximum: Double) -> Double? {
        guard let requestedSeconds else { return nil }
        guard minimum.isFinite, maximum.isFinite, minimum > 0, maximum >= minimum else { return nil }
        return min(max(requestedSeconds, minimum), maximum)
    }
}

enum CaptureWorkflow: String, CaseIterable, Identifiable {
    case inHand = "in_hand", stationary = "static"
    var id: String { rawValue }
    var title: String { self == .inHand ? "In hand" : "Stationary object" }
}

enum CapturePolicy {
    static let version = 2
    static let payloadLimit = 64 * 1024 * 1024
    static let maxPreparationAttempts = 3
    static let preparationBudgetSeconds = 30.0
    struct RateRange {
        let minimum: Double
        let maximum: Double
    }
    struct FormatCandidate {
        let index: Int
        let width: Int
        let height: Int
        let binned: Bool
        let rate: Double
    }
    static func formatRank(_ f: FormatCandidate) -> [Int] {
        let tier = f.width == 1920 && f.height == 1440 ? 0
            : (f.width * 3 == f.height * 4 && f.width <= 1920 ? 1 : 2)
        return [tier, -(f.width * f.height), f.binned ? 1 : 0, f.index]
    }
    static func preferredFormat(_ formats: [FormatCandidate]) -> Int? {
        let at30 = formats.filter { abs($0.rate - 30) < 0.001 }
        return (at30.isEmpty ? formats : at30).min { formatRank($0).lexicographicallyPrecedes(formatRank($1)) }?.index
    }
    struct PayloadBudget {
        let limit: Int
        private(set) var bytes = 0
        init(limit: Int = CapturePolicy.payloadLimit) { precondition(limit > 0); self.limit = limit }
        mutating func reserve(_ count: Int) -> Bool {
            guard count >= 0, count <= limit - bytes else { return false }
            bytes += count
            return true
        }
        mutating func release(_ count: Int) { precondition(count >= 0 && count <= bytes); bytes -= count }
    }
    /// Intersections only; preserves fixed and fractional rates. Ties favour the lower rate.
    static func pairedRate(rgb: [RateRange], depth: [RateRange], target: Double = 30,
                           allowUnreportedDepthRanges: Bool = false) -> Double? {
        // A compatible format with unreported depth rates follows the system's
        // video-derived depth scheduling; delivered depth may be slower (Apple API).
        let depthRanges = depth.isEmpty && allowUnreportedDepthRanges ? rgb : depth
        let candidates = rgb.flatMap { r in depthRanges.compactMap { d -> Double? in
            let lo = max(r.minimum, d.minimum), hi = min(r.maximum, d.maximum)
            guard lo.isFinite, hi.isFinite, lo > 0, lo <= hi else { return nil }
            return min(max(target, lo), hi)
        } }
        return candidates.min { a, b in
            abs(a - target) == abs(b - target) ? a < b : abs(a - target) < abs(b - target)
        }
    }

    struct Settle {
        enum Outcome: Equatable { case waiting, ready, timedOut }
        let started: Double
        private var stableSince: Double?
        init(started: Double) { self.started = started }
        mutating func observe(at time: Double, adjusting: Bool) -> Outcome {
            if time - started > 5 { return .timedOut }
            if adjusting { stableSince = nil } else if stableSince == nil { stableSince = time }
            if time - started >= 2, let stableSince, time - stableSince >= 0.3 { return .ready }
            return time - started >= 5 ? .timedOut : .waiting
        }
    }

    static func lockVerified(focus: Bool, exposure: Bool, whiteBalance: Bool,
                             adjusting: Bool, duration: Double, ceiling: Double?) -> Bool {
        focus && exposure && whiteBalance && !adjusting && duration.isFinite && duration > 0
            && (ceiling.map { duration <= $0 + 0.00001 } ?? true)
    }
}
