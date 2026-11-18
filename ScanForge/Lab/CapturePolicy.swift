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

/// Colour resolution of a rear LiDAR recording (2026-11-18, EXISTING-PRODUCTS.md R2 A/B trial). Both formats pair
/// with 320×240 LiDAR depth at 30 fps on the iPhone 16 Pro Max (2026-11-08 capabilities.json). 1920×1440 stays the
/// default until the A/B result is in; 4032×3024 is the unbinned full sensor readout.
enum CaptureResolution: String, CaseIterable, Identifiable {
    case standard = "1920x1440", full = "4032x3024"
    var id: String { rawValue }
    var width: Int { self == .standard ? 1920 : 4032 }
    var height: Int { self == .standard ? 1440 : 3024 }
    var title: String { self == .standard ? "1920 × 1440 (default)" : "4032 × 3024 (A/B trial)" }
}

/// Why a recording was made, within one project (capture group). Written to the manifest as `pass_role`.
enum CapturePassRole: String {
    /// The project's first recording.
    case first
    /// The object was turned over after an earlier pass, to show its underside (EXISTING-PRODUCTS.md R7).
    case flip
    /// A replacement for the latest recording, which stays on disk. Only the trigger: the manifest records the role of
    /// the pass it replaces and `replaces_pass_id`.
    case retake
}

/// The two capture warnings (2026-11-18, EXISTING-PRODUCTS.md R5 subset): "moving too fast" and "too close". Nothing
/// else is added, so that the capture does not change during the printed-benchmark test series. The thresholds come
/// from six real recordings (docs/CAPTURE-INPUT-QUALITY.md, "Capture warnings (2026-11-18)"): views whose predicted
/// blur passed about 6 px (1920 px) lost SfM observations (standing: 44 % weak at 8-12 px), in-hand already from 4-6 px.
enum CaptureWarnings {
    static let version = 1
    /// Predicted blur inside the object box (normal flow × exposure) as a share of the image width: 4.8 px at 1920,
    /// 10.1 px at 4032, i.e. the same physical motion warns the same at both resolutions.
    static let maxBlurWidthFraction = 0.0025
    /// The phone's rotation during one exposure, |gyro| × exposure (rad). Raw rate does not work: 1.1 rad/s did no harm
    /// at 8 ms, 0.6 rad/s did at 30 ms. Blind to an object turned in the hand; the blur term covers that.
    static let maxGyroBlurRadians = 0.015
    /// Sharpness inside the box below this share of the recent best (decaying over 10 s) is blur (the earlier
    /// "blurry" rule, now part of "moving too fast").
    static let minSharpnessRatio = 0.35
    /// A term counts once it has held this long: the server keeps the steadiest frame of every 0.2 s, so shorter
    /// bursts cost nothing.
    static let holdSeconds = 0.25
    /// A warning, once shown, stays at least this long (no flicker).
    static let minimumShowSeconds = 0.5
    /// Too close: the median object distance over `distanceWindowSeconds` below the lens's minimum focus distance plus
    /// this margin (0.21 m on the iPhone 16 Pro Max: edge width rose 3.7-4.6 px at 0.20-0.21 m, 1.6-1.8 px at 0.21-0.22).
    static let nearFocusMarginMetres = 0.010
    static let distanceWindowSeconds = 0.5
    /// Used when the lens reports no minimum focus distance.
    static let fallbackNearMetres = 0.21

    /// The raw "too fast" terms of one measurement (nil inputs never warn).
    struct Motion {
        var blur = false, gyro = false, sharpness = false
        init(flowPxPerSecond: Double?, gyroRadPerSecond: Double?, exposureSeconds: Double?, imageWidth: Int,
             sharpnessRatio: Double?) {
            if let exposure = exposureSeconds, exposure.isFinite, exposure > 0 {
                if let flow = flowPxPerSecond, flow.isFinite, flow >= 0, imageWidth > 0 {
                    blur = flow * exposure / Double(imageWidth) > CaptureWarnings.maxBlurWidthFraction
                }
                if let rate = gyroRadPerSecond, rate.isFinite, rate >= 0 {
                    gyro = rate * exposure > CaptureWarnings.maxGyroBlurRadians
                }
            }
            if let ratio = sharpnessRatio, ratio.isFinite { sharpness = ratio < CaptureWarnings.minSharpnessRatio }
        }
    }

    static func nearLimit(minimumFocusMetres: Double?) -> Double {
        guard let minimum = minimumFocusMetres, minimum.isFinite, minimum > 0 else { return fallbackNearMetres }
        return minimum + nearFocusMarginMetres
    }

    /// One term held for `holdSeconds` before it counts; cleared at once.
    struct Hold {
        private var since: Double?
        init() {}
        mutating func update(_ raw: Bool, at time: Double) -> Bool {
            guard raw, time.isFinite else { since = nil; return false }
            if since == nil { since = time }
            return time - (since ?? time) >= CaptureWarnings.holdSeconds - 1e-9
        }
    }

    /// Both warnings over time: feed every measurement, read what to show.
    struct Monitor {
        private var blur = Hold(), gyro = Hold(), sharpness = Hold()
        private var fastShownUntil = -Double.infinity
        private var closeShownUntil = -Double.infinity
        private var distances: [(t: Double, d: Double)] = []
        init() {}

        /// "Moving too fast" after this measurement.
        mutating func motion(_ m: Motion, at time: Double) -> Bool {
            let held = [blur.update(m.blur, at: time), gyro.update(m.gyro, at: time), sharpness.update(m.sharpness, at: time)]
            if held.contains(true) { fastShownUntil = time + CaptureWarnings.minimumShowSeconds }
            return time < fastShownUntil
        }

        /// "Too close" after this distance reading (nil: no reading; the window still moves on).
        mutating func distance(_ metres: Double?, minimumFocusMetres: Double?, at time: Double) -> Bool {
            guard time.isFinite else { return false }
            if let metres, metres.isFinite, metres > 0 { distances.append((time, metres)) }
            distances.removeAll { time - $0.t > CaptureWarnings.distanceWindowSeconds }
            if !distances.isEmpty {
                let sorted = distances.map(\.d).sorted()
                let median = sorted.count % 2 == 1 ? sorted[sorted.count / 2]
                    : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
                if median < CaptureWarnings.nearLimit(minimumFocusMetres: minimumFocusMetres) {
                    closeShownUntil = time + CaptureWarnings.minimumShowSeconds
                }
            }
            return time < closeShownUntil
        }

        mutating func reset() { self = Monitor() }
    }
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
    /// The format for a requested resolution. Standard keeps the rule above (and its fallbacks). Full takes only an
    /// exact, unbinned 4032×3024 format at 30 fps (lowest index among equals) and is nil otherwise: an A/B arm is
    /// never silently recorded at another size or from a binned readout.
    static func preferredFormat(_ formats: [FormatCandidate], resolution: CaptureResolution) -> Int? {
        guard resolution == .full else { return preferredFormat(formats) }
        return formats.filter { $0.width == resolution.width && $0.height == resolution.height && !$0.binned
            && abs($0.rate - 30) < 0.001 }.map(\.index).min()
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
