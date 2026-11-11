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
        lockProblems(LockSample(focus: focus, exposure: exposure, whiteBalance: whiteBalance,
                                adjustingFocus: adjusting, adjustingExposure: false, adjustingWhiteBalance: false,
                                duration: duration, ceiling: ceiling, observedCeiling: nil)).isEmpty
    }

    /// One device readback after the focus/exposure/white-balance lock request.
    struct LockSample {
        var focus: Bool
        var exposure: Bool
        var whiteBalance: Bool
        var adjustingFocus: Bool
        var adjustingExposure: Bool
        var adjustingWhiteBalance: Bool
        var duration: Double
        /// Requested exposure ceiling (seconds), nil for the legacy policy.
        var ceiling: Double?
        /// Device-reported active maximum exposure; checked only when a ceiling was requested.
        var observedCeiling: Double?
    }

    /// Why a readback is not (yet) a verified lock; empty means verified.
    static func lockProblems(_ s: LockSample) -> [String] {
        var problems: [String] = []
        if !s.focus { problems.append("focus not locked") }
        if !s.exposure { problems.append("exposure not locked") }
        if !s.whiteBalance { problems.append("white balance not locked") }
        if s.adjustingFocus { problems.append("focus still adjusting") }
        if s.adjustingExposure { problems.append("exposure still adjusting") }
        if s.adjustingWhiteBalance { problems.append("white balance still adjusting") }
        if !(s.duration.isFinite && s.duration > 0) { problems.append("exposure duration unavailable") }
        if let ceiling = s.ceiling {
            if s.duration.isFinite, s.duration > ceiling + 0.00001 { problems.append("exposure above the requested ceiling") }
            if let observed = s.observedCeiling, !(observed.isFinite && observed <= ceiling + 0.00001) {
                problems.append("exposure ceiling did not survive readback")
            }
        }
        return problems
    }

    /// Polls the lock readback instead of judging a single sample: a lock requested while the
    /// camera is finishing an adjustment reports "adjusting" for a short while (dim light makes
    /// this longer). Verified after two consecutive clean samples `stableSeconds` apart; the
    /// lock is requested once more at `relockAfter`; failure only after `timeout`.
    struct LockReadback {
        enum Outcome: Equatable { case waiting, verified, relock, failed }
        static let interval = 0.05
        let started: Double
        let stableSeconds: Double
        let relockAfter: Double
        let timeout: Double
        private(set) var samples = 0
        private(set) var relocked = false
        private var cleanSince: Double?
        init(started: Double, stableSeconds: Double = 0.1, relockAfter: Double = 1.0, timeout: Double = 2.5) {
            self.started = started
            self.stableSeconds = stableSeconds
            self.relockAfter = relockAfter
            self.timeout = timeout
        }
        mutating func observe(at time: Double, problems: [String]) -> Outcome {
            samples += 1
            if problems.isEmpty {
                if cleanSince == nil { cleanSince = time }
                if let cleanSince, time - cleanSince >= stableSeconds - 1e-9 { return .verified }
            } else {
                cleanSince = nil
            }
            // At the deadline a clean readback still counts; only a remaining problem fails.
            if time - started >= timeout { return problems.isEmpty ? .verified : .failed }
            if !relocked, !problems.isEmpty, time - started >= relockAfter {
                relocked = true
                return .relock
            }
            return .waiting
        }
    }
}
