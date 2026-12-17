import Foundation

/// Pure policy decisions, shared with the small platform-independent test package.
enum CaptureExposurePolicy: String, CaseIterable, Identifiable {
    case automatic, legacy, cap8, cap4
    var id: String { rawValue }
    var title: String {
        switch self {
        case .automatic: return "Automatic"
        case .legacy: return "Legacy lock"
        case .cap8: return "≤ 8 ms"
        case .cap4: return "≤ 4 ms"
        }
    }
    var requestedSeconds: Double? {
        switch self { case .automatic, .legacy: return nil; case .cap8: return 0.008; case .cap4: return 0.004 }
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
    var title: String { self == .inHand ? "In hand" : "Stationary" }
}

/// Colour resolution of a rear LiDAR recording. Automatic selection uses the exact unbinned full readout when
/// eligible. Both sizes paired with 320×240 LiDAR depth at 30 fps on the tested iPhone 16 Pro Max.
enum CaptureResolution: String, CaseIterable, Identifiable {
    case automatic, standard = "1920x1440", full = "4032x3024"
    var id: String { rawValue }
    var width: Int { self == .full ? 4032 : 1920 }
    var height: Int { self == .full ? 3024 : 1440 }
    var title: String {
        switch self {
        case .automatic: return "Automatic"
        case .standard: return "1920 × 1440"
        case .full: return "4032 × 3024"
        }
    }
}

enum AutomaticCameraSetup {
    static let version = 3
    static let preferredISO = 400.0
    static let darkISO = 1600.0
    static let minimumShutter = 0.001
    static let maximumRGBDropFraction = 0.005
    static let minimumDepthFraction = 0.85

    enum LightAdvice: String {
        case good, moreLight = "more_light", tooDark = "too_dark"

        var text: String {
            switch self {
            case .good: return "Good light"
            case .moreLight: return "More light would help"
            case .tooDark: return "Too dark"
            }
        }
    }

    struct Exposure {
        let brightness: Double
        let motionBound: Double
        let lightShutter: Double
        let shutter: Double
        let isoUnclamped: Double
        let iso: Double
        let reason: String
        let lightAdvice: LightAdvice
    }

    /// Provisional limits derived from the observed flow at 1920 px and a 2.4 px blur budget.
    /// The stationary limit rounds 9.6 ms to 10 ms. Both values need device validation.
    static func motionBound(for workflow: CaptureWorkflow) -> Double {
        workflow == .stationary ? 0.010 : 0.014
    }

    // The motion budget constrains the request. A camera can only deliver
    // discrete exposure times. Use the same tolerance for both comparisons.
    static func shutterMatches(_ actual: Double, requested: Double) -> Bool {
        guard actual.isFinite, actual > 0, requested.isFinite, requested > 0 else { return false }
        return abs(actual - requested) <= max(0.00002, requested * 0.02)
    }

    static func shutterProblem(actual: Double, requested: Double, workflow: CaptureWorkflow) -> String? {
        guard requested <= motionBound(for: workflow) + 1e-9 else { return "requested shutter exceeds motion bound" }
        return shutterMatches(actual, requested: requested) ? nil : "custom shutter did not match the request"
    }

    // On a real overshoot, request a shorter exposure once and compensate
    // with ISO. Never feed an invalid measurement back into the camera.
    static func shorterLock(requested: Double, actual: Double, iso: Double,
                            minimum: Double, maxISO: Double) -> (seconds: Double, iso: Double)? {
        guard requested.isFinite, requested > 0, actual.isFinite, actual > requested,
              !shutterMatches(actual, requested: requested), minimum.isFinite, minimum > 0,
              iso.isFinite, iso > 0, maxISO.isFinite, maxISO >= iso else { return nil }
        let seconds = max(minimum, requested - min(actual - requested, requested * 0.1))
        guard seconds < requested else { return nil }
        return (seconds, min(maxISO, iso * requested / seconds))
    }

    static func exposure(meterSeconds: Double, meterISO: Double, meterOffset: Double, workflow: CaptureWorkflow,
                         minSeconds: Double, maxSeconds: Double, minISO: Double, maxISO: Double,
                         motionPerWidth: Double? = nil, mainsHz: Int? = nil) -> Exposure? {
        let brightness = meterSeconds * meterISO
        let motionBound = motionBound(for: workflow)
        let maximum = min(maxSeconds, motionBound)
        guard meterSeconds.isFinite, meterSeconds > 0, meterISO.isFinite, meterISO > 0,
              brightness.isFinite, brightness > 0,
              minSeconds.isFinite, minSeconds > 0, maxSeconds.isFinite, maximum >= minSeconds,
              minISO.isFinite, minISO > 0, maxISO.isFinite, maxISO >= minISO else { return nil }
        let minimum = min(maximum, max(minSeconds, minimumShutter))
        let lightShutter = brightness / preferredISO
        let preferredShutter = CaptureMeter.shutter(brightness: brightness, minimum: minimum, maximum: maximum,
            minISO: minISO, speed: motionPerWidth, mains: mainsHz, workflow: workflow)
        let shutterAtMinISO = brightness / minISO
        // Keep metered brightness in bright scenes even if this requires a shutter faster than 1 ms.
        let minimumISOBinds = shutterAtMinISO < preferredShutter
        let shutter = minimumISOBinds ? max(minSeconds, shutterAtMinISO) : preferredShutter
        let isoUnclamped = brightness / shutter
        guard isoUnclamped.isFinite else { return nil }
        let iso = min(maxISO, max(minISO, isoUnclamped))
        let tooDark = isoUnclamped > darkISO || isoUnclamped > maxISO || meterOffset < -1
        let advice: LightAdvice = tooDark ? .tooDark : (iso > max(preferredISO, minISO) + 0.01 ? .moreLight : .good)
        let reason: String
        if tooDark { reason = "low_light" }
        else if minimumISOBinds { reason = "minimum_iso_bright_light" }
        else if lightShutter > maximum { reason = maximum < motionBound ? "hardware_max_shutter" : "motion_bound" }
        else if lightShutter < minimum { reason = "minimum_shutter" }
        else { reason = "metered_light" }
        return Exposure(brightness: brightness, motionBound: motionBound, lightShutter: lightShutter,
                        shutter: shutter, isoUnclamped: isoUnclamped, iso: iso, reason: reason, lightAdvice: advice)
    }

    static func resolutionFallback(previousFailure: String?, thermalEligible: Bool,
                                   fullAvailable: Bool, enoughStorage: Bool) -> String? {
        if let previousFailure { return previousFailure }
        if !thermalEligible { return "thermal_state" }
        if !fullAvailable { return "full_format_unavailable" }
        if !enoughStorage { return "insufficient_full_resolution_storage" }
        return nil
    }

    static func fullResolutionFailure(rgbAttempts: Int, rgbDrops: Int, rgbWithDepth: Int,
                                      thermalSerious: Bool, expectedDepth: Double? = nil) -> String? {
        if thermalSerious { return "previous_full_thermal" }
        guard rgbAttempts > 0 else { return nil }
        if Double(rgbDrops) / Double(rgbAttempts) > maximumRGBDropFraction { return "previous_full_rgb_drops" }
        let rgbDelivered = rgbAttempts - rgbDrops
        let expected = expectedDepth ?? Double(rgbDelivered)
        if expected > 0, Double(rgbWithDepth) / expected < minimumDepthFraction {
            return "previous_full_depth_gaps"
        }
        return nil
    }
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

/// Capture warnings retain the measured motion/lens-distance limits and add provisional locked-focus guidance.
/// The motion thresholds come
/// from six real recordings (docs/CAPTURE-INPUT-QUALITY.md, "Capture warnings (2026-11-18)"): views whose predicted
/// blur passed about 6 px (1920 px) lost SfM observations (standing: 44 % weak at 8-12 px), in-hand already from 4-6 px.
enum CaptureWarnings {
    static let version = 3
    /// Predicted blur inside the object box (normal flow × exposure) as a share of the image width: 4.8 px at 1920,
    /// 10.1 px at 4032, i.e. the same physical motion warns the same at both resolutions.
    static let maxBlurWidthFraction = 0.0025
    /// The phone's rotation during one exposure, |gyro| × exposure (rad). Raw rate does not work: 1.1 rad/s did no harm
    /// at 8 ms, 0.6 rad/s did at 30 ms. Blind to an object turned in the hand; the blur term covers that.
    static let maxGyroBlurRadians = 0.015
    /// Sharpness inside the box below this share of the recent best (decaying over 10 s) is blur (the earlier
    /// "blurry" rule). A plainer surface can also lose sharpness, so this alone cannot establish motion.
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

    /// Estimated thin-lens defocus range, normalized by RGB width for consistent warnings at both resolutions.
    struct FocusRange {
        let focusMetres: Double
        let focalLengthMM: Double
        let fNumber: Double
        let focalPixelsPerWidth: Double
        let near: Double
        let far: Double?

        init?(focusMetres: Double, focalLengthMM: Double, fNumber: Double, focalPixelsPerWidth: Double,
              minimumFocusMetres: Double?) {
            guard [focusMetres, focalLengthMM, fNumber, focalPixelsPerWidth].allSatisfy({ $0.isFinite && $0 > 0 })
            else { return nil }
            let blurPerDioptre = focalPixelsPerWidth * (focalLengthMM / 1_000) / fNumber
            let tolerance = CaptureWarnings.maxBlurWidthFraction / blurPerDioptre
            let floor = minimumFocusMetres.flatMap { $0.isFinite && $0 > 0 ? $0 : nil } ?? 0
            let opticalDistance = max(focusMetres, floor)
            let focusDioptre = 1 / opticalDistance
            guard tolerance.isFinite, tolerance > 0, focusDioptre.isFinite else { return nil }
            self.focusMetres = opticalDistance
            self.focalLengthMM = focalLengthMM
            self.fNumber = fNumber
            self.focalPixelsPerWidth = focalPixelsPerWidth
            near = max(CaptureWarnings.nearLimit(minimumFocusMetres: minimumFocusMetres), 1 / (focusDioptre + tolerance))
            far = focusDioptre > tolerance ? 1 / (focusDioptre - tolerance) : nil
        }
    }

    enum DistanceWarning: Equatable { case nearLensLimit, nearerThanFocus, fartherThanFocus }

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
        private var blur = Hold(), gyro = Hold()
        private var fastShownUntil = -Double.infinity
        private var closeShownUntil = -Double.infinity
        private var focusHold = Hold()
        private var focusCandidate: DistanceWarning?
        private var focusShown: DistanceWarning?
        private var focusShownUntil = -Double.infinity
        private var lastDistanceAt: Double?
        private var distances: [(t: Double, d: Double)] = []
        init() {}

        /// "Moving too fast" after this measurement.
        mutating func motion(_ m: Motion, at time: Double) -> Bool {
            let held = [blur.update(m.blur, at: time), gyro.update(m.gyro, at: time)]
            if held.contains(true) { fastShownUntil = time + CaptureWarnings.minimumShowSeconds }
            return time < fastShownUntil
        }

        /// "Too close" after this distance reading (nil: no reading; the window still moves on).
        mutating func distance(_ metres: Double?, minimumFocusMetres: Double?, at time: Double) -> Bool {
            warningForDistance(metres, minimumFocusMetres: minimumFocusMetres, focusRange: nil, at: time) == .nearLensLimit
        }

        mutating func warningForDistance(_ metres: Double?, minimumFocusMetres: Double?,
                                         focusRange: FocusRange?, at time: Double) -> DistanceWarning? {
            guard time.isFinite else { return nil }
            let validDistance = metres.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
            if let validDistance {
                if let lastDistanceAt, time - lastDistanceAt > 0.15 { focusHold = Hold() }
                lastDistanceAt = time
                distances.append((time, validDistance))
            }
            distances.removeAll { time - $0.t > CaptureWarnings.distanceWindowSeconds }
            var candidate: DistanceWarning?
            if !distances.isEmpty {
                let sorted = distances.map(\.d).sorted()
                let median = sorted.count % 2 == 1 ? sorted[sorted.count / 2]
                    : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
                if median < CaptureWarnings.nearLimit(minimumFocusMetres: minimumFocusMetres) {
                    closeShownUntil = time + CaptureWarnings.minimumShowSeconds
                } else if let focusRange {
                    if median < focusRange.near { candidate = .nearerThanFocus }
                    else if let far = focusRange.far, median > far { candidate = .fartherThanFocus }
                }
            }
            if candidate != focusCandidate { focusHold = Hold(); focusCandidate = candidate }
            if validDistance != nil, focusHold.update(candidate != nil, at: time) {
                focusShown = candidate
                focusShownUntil = time + CaptureWarnings.minimumShowSeconds
            }
            if time < closeShownUntil { return .nearLensLimit }
            return time < focusShownUntil ? focusShown : nil
        }

        mutating func resetDistance() {
            distances.removeAll()
            closeShownUntil = -.infinity
            focusHold = Hold()
            focusCandidate = nil
            focusShown = nil
            focusShownUntil = -.infinity
            lastDistanceAt = nil
        }

        mutating func reset() { self = Monitor() }
    }
}

enum CapturePolicy {
    static let version = 2
    static let payloadLimit = 64 * 1024 * 1024
    static let maxPreparationAttempts = 3
    static let preparationBudgetSeconds = 30.0

    /// Give the existing Vision sequence a short chance to recover. Never
    /// create an observation from an unverified centre or a different object.
    struct TrackingGap {
        let started: Double
        private var candidate: CGRect?
        private var previousTime: Double?

        init(started: Double) { self.started = started }

        func active(at time: Double) -> Bool { (0...0.8).contains(time - started) }

        private func overlap(_ a: CGRect, _ b: CGRect) -> CGFloat {
            let intersection = a.intersection(b)
            guard !intersection.isNull, !intersection.isEmpty else { return 0 }
            let area = intersection.width * intersection.height
            return area / (a.width * a.height + b.width * b.height - area)
        }

        mutating func accepts(_ box: CGRect?, confidence: Float, last: CGRect, time: Double) -> Bool {
            guard active(at: time), let box, confidence >= 0.65, overlap(box, last) >= 0.55 else {
                candidate = nil
                previousTime = nil
                return false
            }
            defer { candidate = box; previousTime = time }
            guard let candidate, let previousTime, time > previousTime, time - previousTime <= 0.2 else { return false }
            return overlap(box, candidate) >= 0.75
        }
    }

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
