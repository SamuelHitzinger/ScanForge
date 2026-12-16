import AudioToolbox
import AVFoundation
import Observation
import UIKit

/// What the scan keeps (docs/SCAN-MODES.md). Object: the tapped object(s); Surface: a flat region dragged over.
enum CaptureScanMode: String, CaseIterable, Identifiable {
    case normalObject = "normal_object", smallObject = "small_object", largeObject = "large_object", surface, scene
    var id: String { rawValue }
    var title: String {
        switch self {
        case .normalObject: return "Object"
        case .smallObject: return "Small (<4 cm)"
        case .largeObject: return "Large"
        case .surface: return "Surface"
        case .scene: return "Scene"
        }
    }
    /// Tapped objects: every mode but Surface and Scene.
    var isObject: Bool { self != .surface && self != .scene }
    /// The PC experiment switch this mode needs (SCANFORGE_HH_MODES; docs/SCAN-MODES.md), shown on the setup form.
    var pcSwitch: String? { self == .normalObject ? nil : "PC: SCANFORGE_HH_MODES=\(rawValue)" }
}

@MainActor
@Observable
final class HandheldCaptureModel {
    enum State { case intro, tapSeed, countdown, ready, upright, scanning, finishing, done, failed }
    static let tapCopy = "Tap the object"
    static let dragCopy = "Drag over the region"
    static let uprightCopy = "Hold upright and still"

    private(set) var state: State = .intro
    private(set) var live = LabLive()
    private(set) var countdown: Int?
    /// Current capture warning; empty when there is none.
    private(set) var feedbackText = ""
    private(set) var error: String?
    private(set) var scanElapsed = 0.0
    var prompt = ""
    var sensor = HandheldSensor.current
    var exposurePolicy: CaptureExposurePolicy = .automatic
    var allowTorchAssist = true
    private var refocusChoice: Bool?
    var allowRefocus: Bool {
        get { refocusChoice ?? (workflow == .inHand && scanMode == .normalObject) }
        set { refocusChoice = newValue }
    }
    var appleLog = false
    var extendForQuality = true
    private var mayExtend: Bool { sensor == .avfLiDAR && scanMode.isObject && extendForQuality }
    private var scanLimit: Double { HandheldConfig.scanSeconds(scene: isScene) + (mayExtend ? 30 : 0) }
    private var progress = ScanProgress()
    private(set) var extending = false
    var workflow: CaptureWorkflow = .inHand
    /// Surface scans stand still and are walked over: the stationary workflow, no in-hand segmentation.
    var scanMode: CaptureScanMode = .normalObject {
        didSet { if scanMode == .surface || scanMode == .scene { workflow = .stationary } }
    }
    private var isScene: Bool { scanMode == .scene }
    /// Surface mode: the dragged corners as fractions of the tracked box, placed again on the recorded frame.
    private var surfaceRelative: [CGPoint]?
    /// Lassoed parts of the object (fractions of its tracked box), placed again on the recorded frame.
    private(set) var partRelative: [[CGPoint]] = []
    /// The next drag on the preview draws a part's loop instead of doing nothing.
    private(set) var drawingPart = false
    static let sceneCopy = "Tap far away to focus"
    var selectionCopy: String { scanMode == .surface ? Self.dragCopy : scanMode == .scene ? Self.sceneCopy : Self.tapCopy }
    var resolution: CaptureResolution = .automatic
    var globalToneMappingEnabled = true
    private(set) var fullResolutionSuspension = UserDefaults.standard.string(forKey: HandheldConfig.fullResolutionSuspensionKey)
    private(set) var lightAdvice: String?
    private var selectedDimensions: (width: Int, height: Int)?
    /// Why the next recording is made: the project's first pass, a flip pass after the object was turned over, or a
    /// retake that replaces the latest pass.
    private(set) var passRole: CapturePassRole = .first
    private var passID = UUID()
    private var selectedPoint: CGPoint?
    private(set) var preparationRetry = false
    private var preparationStartedAt: Double?
    private var preparationAttempts: [[String: Any]] = []
    private var preparationObserving = false
    // Parked pending reliable on-device validation. Normal builds must ignore old
    // enabled preferences, including the legacy overlay's model-installed default.
    // Opt-in development builds can retain the controls and existing implementation.
    #if SCANFORGE_EXPERIMENTAL_LIVE_COVERAGE
    static let experimentalLiveCoverageAvailable = true
    #else
    static let experimentalLiveCoverageAvailable = false
    #endif

    var liveGuidanceEnabled = UserDefaults.standard.bool(forKey: "handheldLiveGuidance") {
        didSet { UserDefaults.standard.set(liveGuidanceEnabled, forKey: "handheldLiveGuidance") }
    }
    private(set) var guidance = LiveGuidance.Snapshot()
    var surfaceCoverageEnabled = UserDefaults.standard.bool(forKey: "handheldSurfaceCoverage") {
        didSet { UserDefaults.standard.set(surfaceCoverageEnabled, forKey: "handheldSurfaceCoverage") }
    }
    var usesSurfaceViewMap: Bool {
        Self.experimentalLiveCoverageAvailable && surfaceCoverageEnabled && sensor == .avfLiDAR
    }
    var usesLegacyLiveGuidance: Bool {
        Self.experimentalLiveCoverageAvailable && liveGuidanceEnabled && !usesSurfaceViewMap
    }
    var scanInstruction: String {
        if scanMode == .surface {
            return "Move slowly along the region"
        }
        if isScene {
            return "Walk slowly; end where you started"
        }
        switch workflow {
        case .stationary: return "Move round the object slowly"
        case .inHand: return "Turn the object slowly"
        }
    }
    private(set) var surfaceCoverage = SurfaceCoverageSnapshot()
    private var coveragePipeline: CaptureCoverage?
    private(set) var installingModels = false
    private(set) var modelStatus = LiveModelStore.installed ? "EdgeTAM installed" : "EdgeTAM not installed — Phase 1 ROI feedback"
    private var livePipeline: LiveGuidance?
    private var liveLostAt: Double?
    private(set) var starting = false
    private let store: ProjectStore
    let projectID: UUID
    private var source: LabCaptureSource?
    private var recordingID: UUID?
    private var pendingRecording: (() throws -> RGBDRecordingWriter)?
    private var recordingStarted = false
    private var awaitingRecordedSeed = false
    /// The recorded seed (and the taps of every added object) was handed to the source for this recording.
    private var recordedSeedRequested = false
    /// Objects being added (their box is still being found); recording waits for them.
    private var pendingObjectAdditions = 0
    private var sequence: Task<Void, Never>?
    private var watchdog: Task<Void, Never>?
    private var startedAt = 0.0
    private var lastFrameAt = 0.0
    private var scanStart: Double?
    private var selectedAt: Double?
    private var edgeSince: Double?
    private var phases: [[String: Any]] = []
    private var rgbFormat: [String: Any] = [:]
    private let speech = AVSpeechSynthesizer()
    private var lastCue = ""
    private var lastCueAt = 0.0

    init(projectID: UUID, store: ProjectStore) {
        self.projectID = projectID
        self.store = store
        prompt = store.project(id: projectID)?.prompt ?? ""
        if let latest = store.project(id: projectID)?.handheld, latest.hasRecording {
            // Opened from the project with a recording: the next recording is a flip pass of the same object.
            passRole = .flip
            // ... recorded the way the pass before it was (standing or in hand), unless changed on the intro screen.
            let folder = store.paths(for: projectID).handheldBundle(latest.bundleFolder)
            let manifest = HandheldFiles.manifest(folder)
            inheritCameraChoices(from: manifest)
            if let raw = manifest?["workflow"] as? String, let previous = CaptureWorkflow(rawValue: raw) {
                workflow = previous
            }
        }
    }

    /// "Flip · 4032 × 3024", shown while recording so the A/B arm is never in doubt.
    var captureLabel: String {
        let size = selectedDimensions.map { "\($0.width) × \($0.height)" } ?? resolution.title
        switch passRole {
        case .first: return size
        case .flip: return "Flip · \(size)"
        case .retake: return "Retake · \(size)"
        }
    }

    var isRecording: Bool {
        recordingStarted && isCapturing
    }

    var isCapturing: Bool {
        state == .tapSeed || state == .countdown || state == .ready || state == .upright || state == .scanning
    }

    /// Objects of this scan: the selected one and those added by further taps (docs/SCAN-MODES.md, multi-tap).
    var objectCount: Int { 1 + (live.feedback?.companions.count ?? 0) }
    /// Added objects need the box trackers; the experimental in-hand surface map follows one object only.
    var canAddObjects: Bool {
        scanMode.isObject && partRelative.isEmpty && !drawingPart && state == .ready && !isRecording && !(usesSurfaceViewMap && workflow == .inHand)
    }
    /// Number (2...) of the first added object whose tracker lost it, if any.
    var lostObjectNumber: Int? {
        live.feedback?.companions.firstIndex(where: { !$0.tracking }).map { $0 + 2 }
    }

    var readyToRecord: Bool {
        // A box that lost the object still allows Record: the PC's tracker follows it from the last box (2026-12-13 scans).
        guard state == .ready, isScene || live.feedback?.roi != nil, lostObjectNumber == nil,
              pendingObjectAdditions == 0 else { return false }
        if usesSurfaceViewMap && workflow == .inHand {
            return guidance.segmentation.state == .tracking && guidance.segmentation.mask != nil
        }
        return true
    }

    func start() {
        guard state == .intro, !starting else { return }
        starting = true
        error = nil
        sequence = Task { [weak self] in
            let allowed = await AVCaptureDevice.requestAccess(for: .video)
            guard let self, !Task.isCancelled else { return }
            guard allowed else { self.starting = false; self.error = "Allow camera access in Settings to record a scan."; return }
            if self.usesSurfaceViewMap && self.workflow == .inHand && !LiveModelStore.installed {
                guard let config = PCServerConfig.load() else {
                    self.starting = false
                    self.error = "Pair with the PC to install object tracking before using the in-hand mesh."
                    return
                }
                self.modelStatus = "Installing object tracking for the in-hand mesh…"
                do { try await Task.detached { try await LiveModelStore.install(config: config) }.value }
                catch { self.starting = false; self.error = "Object tracking installation failed: \(error.localizedDescription)"; return }
                guard !Task.isCancelled else { return }
                self.modelStatus = "EdgeTAM installed"
            }
            self.starting = false
            self.begin()
        }
    }

    private func begin() {
        guard let project = store.project(id: projectID) else { return }
        let arkit = sensor == .arkitSceneDepth
        let isRearLiDAR = sensor == .avfLiDAR
        var formats = arkit ? LabFormat.arFormats() : (sensor.labMode.captureDevice().map(LabFormat.avFormats(for:)) ?? [])
        let log = isRearLiDAR && appleLog
        if isRearLiDAR { formats = formats.filter { $0.avFormat?.supportedColorSpaces.contains(log ? .appleLog : .sRGB) == true } }
        let logFormat = formats.first { candidate in
            guard let av = candidate.avFormat else { return false }
            return candidate.width == 3840 && candidate.height == 2160 && candidate.fps == 30
                && CMFormatDescriptionGetMediaSubType(av.formatDescription) == kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange
        }
        if log && logFormat == nil {
            error = "4K Apple Log with paired LiDAR is unavailable. Turn off Apple Log to use normal capture."
            return
        }
        let requested: CaptureResolution = isRearLiDAR ? resolution : .standard
        let free = HandheldFiles.freeBytes()
        let reserveDetail = isRearLiDAR && exposurePolicy == .automatic
        let thermal = ProcessInfo.processInfo.thermalState
        let fullFormat = isRearLiDAR ? HandheldConfig.pickFormat(formats, arkit: false, resolution: .full) : nil
        let fallback = requested == .automatic ? AutomaticCameraSetup.resolutionFallback(
            previousFailure: fullResolutionSuspension, thermalEligible: thermal == .nominal || thermal == .fair,
            fullAvailable: fullFormat != nil, enoughStorage: fullFormat.map {
                free >= HandheldConfig.sizeEstimate(for: $0, arkit: false, fineDetail: reserveDetail).storageNeeded(scene: isScene, extend: mayExtend)
            } ?? false) : nil
        let selectedResolution = requested == .automatic ? (fallback == nil ? CaptureResolution.full : .standard) : requested
        // Eligibility failures must really fall back to a smaller pair. Preserve existing compatible-size
        // fallbacks for manual standard and the experimental sensors.
        let selectedFormats = requested == .automatic && selectedResolution == .standard
            ? formats.filter { $0.width <= CaptureResolution.standard.width && $0.height <= CaptureResolution.standard.height }
            : formats
        guard let format = log ? logFormat : (selectedResolution == .full ? fullFormat
                : HandheldConfig.pickFormat(selectedFormats, arkit: arkit, resolution: selectedResolution)) else {
            error = requested == .full
                ? "4032 × 3024 with sRGB and LiDAR depth at 30 fps is unavailable. Choose 1920 × 1440."
                : "The selected depth camera is not available on this device."
            return
        }
        let estimate = HandheldConfig.sizeEstimate(for: format, arkit: arkit, fineDetail: reserveDetail)
        guard free >= estimate.storageNeeded(scene: isScene, extend: mayExtend) else {
            error = "Not enough free storage. Recording and its upload archive need about \(ByteCountFormatter.string(fromByteCount: estimate.storageNeeded(scene: isScene, extend: mayExtend), countStyle: .file))."
            return
        }
        guard thermal.rawValue < ProcessInfo.ThermalState.serious.rawValue else {
            error = "Let the phone cool down before recording."
            return
        }
        HandheldSensor.current = sensor
        // Pass bookkeeping (2026-11-18): a flip pass keeps the pass before it in the project; a retake replaces it.
        let previous = project.handheld
        let previousFolder = previous.map { store.paths(for: projectID).handheldBundle($0.bundleFolder) }
        let previousManifest = previousFolder.flatMap { HandheldFiles.manifest($0) }
        var previousPassID = previous?.passID ?? previousManifest?["pass_id"] as? String
        var replacesPassID: String?
        // A retake keeps the role of the pass it replaces (a retaken flip pass is still the flip pass).
        var manifestRole = passRole
        var passIndex = 1
        switch passRole {
        case .first:
            passIndex = project.earlierPasses.count + 1
        case .flip:
            passIndex = project.earlierPasses.count + (previous?.hasRecording == true ? 2 : 1)
        case .retake:
            passIndex = previous?.passIndex ?? project.earlierPasses.count + 1
            manifestRole = (previous?.passRole).flatMap(CapturePassRole.init(rawValue:)) ?? (passIndex > 1 ? .flip : .first)
            if manifestRole == .retake { manifestRole = passIndex > 1 ? .flip : .first }
            replacesPassID = previousPassID
            previousPassID = previousManifest?["previous_pass_id"] as? String
        }
        let recorded = "\(format.width)x\(format.height)"
        selectedDimensions = (format.width, format.height)
        let folderName = UUID().uuidString
        let folder = store.paths(for: projectID).handheldBundle(folderName)
        let fps = HandheldConfig.fps(for: format, arkit: arkit)
        rgbFormat = ["codec": "hevc", "lossy": true, "width": format.width, "height": format.height,
                     "fps": fps, "stabilization": arkit ? "uncontrolled (ARKit)" : "off",
                     "camera": sensor == .frontTrueDepth ? "front_truedepth" : "back_wide", "auto_macro": false,
                     "locks": ["focus": false, "exposure": false, "white_balance": false]]
        if log { rgbFormat["encoding"] = "apple_log_10bit_bt2020" }
        var captureSettings: [String: Any] = ["version": 1, "resolution": recorded, "resolution_requested": requested.rawValue,
            "resolution_default": isRearLiDAR ? CaptureResolution.automatic.rawValue : CaptureResolution.standard.rawValue,
            "video_bitrate_bps": RGBDRecordingWriter.videoBitrate(width: format.width, height: format.height, fps: fps),
            "video_bits_per_pixel_frame": 0.25,
            "warnings": ["version": CaptureWarnings.version,
                         "kinds": isRearLiDAR ? ["moving_too_fast", "too_close", "too_close_for_focus", "too_far_for_focus"]
                             : ["moving_too_fast", "too_close"],
                         "max_blur_width_fraction": CaptureWarnings.maxBlurWidthFraction,
                         "max_gyro_blur_rad": CaptureWarnings.maxGyroBlurRadians,
                         "min_sharpness_ratio": CaptureWarnings.minSharpnessRatio,
                         "hold_s": CaptureWarnings.holdSeconds, "minimum_show_s": CaptureWarnings.minimumShowSeconds,
                         "near_focus_margin_m": CaptureWarnings.nearFocusMarginMetres,
                         "distance_window_s": CaptureWarnings.distanceWindowSeconds]]
        if isRearLiDAR {
            let automaticExposure = exposurePolicy == .automatic
            let automaticResolution = !log && requested == .automatic
            captureSettings["auto_setup"] = ["version": AutomaticCameraSetup.version,
                "source": automaticExposure && automaticResolution && globalToneMappingEnabled ? "automatic" : "manual",
                "exposure_source": automaticExposure ? "automatic" : "manual",
                "exposure_policy": exposurePolicy.rawValue, "workflow": workflow.rawValue,
                "torch_preference": allowTorchAssist, "refocus_at_pauses": allowRefocus && scanMode.isObject && automaticExposure,
                "extend_for_quality": mayExtend,
                "allow_torch_assist": allowTorchAssist && automaticExposure && !isScene,
                "frame_quality": "v1 full-range Y, central third of each axis, 48x36 points, flat diagonal residual noise proxy",
                "resolution_source": automaticResolution ? "automatic" : "manual",
                "resolution_requested": requested.rawValue, "resolution_selected": log ? "apple_log_4k" : selectedResolution.rawValue,
                "resolution_configured": recorded, "resolution_readback": "awaiting_first_rgb",
                "resolution_reason": automaticResolution ? (fallback ?? "full_eligible") : "manual_choice",
                "resolution_validation": "provisional_device_validation_pending",
                "thermal_state_at_selection": thermal.rawValue, "storage_available_bytes": free,
                "storage_required_bytes": estimate.storageNeeded(scene: isScene, extend: mayExtend),
                "global_tone_mapping": ["requested": globalToneMappingEnabled, "state": "awaiting_camera"],
                "flicker": ["state": "not_evaluated", "decision": "shutter_unchanged", "reason": "requires_device_validation"]]
        }
        var manifest: [String: Any] = [
            "format": "scanforge-rgbd", "version": 1, "capture_mode": "handheld",
            "mode": sensor.rawValue, "clock_domain": "host_uptime_s", "app": HandheldConfig.appInfo,
            "created": ISO8601DateFormatter().string(from: Date()), "device": LabCapabilities.deviceInfo(),
            "phases": [[String: Any]](), "rgb_format": rgbFormat,
            // Pixels stay unmirrored; only HandheldPreview mirrors the front-camera display.
            "orientation": ["sensor": "landscape_native", "mirrored": false, "preview_mirrored": sensor == .frontTrueDepth,
                            "interface": "portrait", "camera_position": sensor == .frontTrueDepth ? "front" : "back"],
            "size_estimate": estimate.manifest.merging([
                "seconds_max": Int(scanLimit),
                "recording_seconds_max": Int(HandheldConfig.maxRecordingSeconds(scene: isScene, extend: mayExtend))
            ]) { _, new in new },
            "workflow": workflow.rawValue, "capture_group_id": projectID.uuidString, "pass_id": passID.uuidString,
            "pass_index": passIndex, "pass_role": manifestRole.rawValue,
            "capture_settings": captureSettings,
            "capture_policy": ["version": CapturePolicy.version, "exposure": isRearLiDAR ? exposurePolicy.rawValue : "uncontrolled_experimental_source",
                "origin_boundary": "documented_depth_corner; RGB_attachment_assumed_corner_experimental; raw_metadata_retained",
                "default": "automatic", "physical_validation": "unvalidated", "synchronizer_main": "video"],
        ]
        if let previousPassID, manifestRole != .first { manifest["previous_pass_id"] = previousPassID }
        if let replacesPassID { manifest["replaces_pass_id"] = replacesPassID }
        do {
            var info = HandheldInfo(bundleFolder: folderName, bundleState: .recording, sensor: sensor.rawValue)
            info.passID = passID.uuidString
            info.passIndex = passIndex
            info.passRole = manifestRole.rawValue
            info.resolution = recorded
            let preparedPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
            let preservePrevious = passRole == .flip
            let expectedPreviousBundle = previous?.bundleFolder
            let preparedManifest = manifest
            pendingRecording = { [store, projectID] in
                guard let current = store.project(id: projectID),
                      let updated = current.startingHandheldPass(info, expectedPreviousBundle: expectedPreviousBundle,
                          preservePrevious: preservePrevious, prompt: preparedPrompt) else {
                    throw NSError(domain: "ScanForgeCapture", code: 1,
                        userInfo: [NSLocalizedDescriptionKey: "The previous pass changed. Reopen capture before recording."])
                }
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                let capabilities = try JSONSerialization.data(withJSONObject: LabCapabilities.report(), options: [.sortedKeys])
                try capabilities.write(to: folder.appendingPathComponent("capabilities.json"), options: .atomic)
                let writer = try RGBDRecordingWriter(folder: folder, manifest: preparedManifest, fps: fps)
                try store.save(updated)
                store.activeHandheldProjectID = projectID
                return writer
            }
            let source: LabCaptureSource
            if arkit { source = ARKitLabSource(mode: sensor.labMode, format: format, filtered: false) }
            else if sensor == .frontTrueDepth { source = SelfieCaptureSource(mode: sensor.labMode, format: format, filtered: false) }
            else { source = AVFLabSource(mode: sensor.labMode, format: format, filtered: false) }
            source.profile = .handheld
            source.exposurePolicy = isRearLiDAR ? exposurePolicy : .legacy
            source.handheldSettings = captureSettings
            source.handheldWorkflow = workflow
            if let rear = source as? AVFLabSource {
                rear.scanMode = scanMode
                rear.allowTorchAssist = allowTorchAssist
                rear.allowRefocus = allowRefocus
                rear.appleLog = log
            }
            source.requestedGlobalToneMapping = globalToneMappingEnabled
            source.feedback = HandheldFeedback(queue: source.queue, calibratedRear: sensor == .avfLiDAR, fps: fps)
            if sensor == .avfLiDAR {
                source.setManifestValue("live_distance_policy", ["version": CalibratedDistance.version,
                    "association": "measured_RGB_ROI_history; half_RGB_sample_duration_or_selected_rate; capped_25ms; no_interpolation",
                    "history": "4_ROIs_max_200ms; display_max_150ms; no_depth_or_image_buffering",
                    "geometry": "own_sample_depth_K_LUT_rays; associated_RGB_K; identity_registered_extrinsic",
                    "RGB_model": "experimental_corner_origin_and_same_depth_sample_LUT; not_physical_registration_validation",
                    "seed_fallback": "10cm_box_at_assumed_30cm_if_Vision_instance_mask_unavailable; no_uncalibrated_callback_depth",
                    "support": "at_most_4096_original_samples; minimum_10_positive_and_50_percent_valid; advisory_ROI_not_mask"])
            }
            let useSurfaceMap = usesSurfaceViewMap
            let useLegacyGuidance = usesLegacyLiveGuidance
            let needsInHandSegmentation = useSurfaceMap && workflow == .inHand
            let segmentationAvailable = LiveModelStore.installed
            if useLegacyGuidance || (needsInHandSegmentation && segmentationAvailable) {
                let pipeline = LiveGuidance(front: sensor == .frontTrueDepth,
                    legacyTrackingEnabled: useLegacyGuidance)
                livePipeline = pipeline
                source.feedback?.liveGuidance = pipeline
                if useLegacyGuidance || needsInHandSegmentation {
                    pipeline.onUpdate = { [weak self, weak pipeline] snapshot in
                        Task { @MainActor in
                            guard let self, let pipeline, self.livePipeline === pipeline, self.isCapturing else { return }
                            self.guidance = snapshot
                            if useLegacyGuidance && self.state == .scanning && self.sensor != .frontTrueDepth {
                                self.cue(snapshot.coverage.prompt)
                            }
                        }
                    }
                }
            }
            if useSurfaceMap {
                let coverage = CaptureCoverage(workflow: workflow, fps: fps, segmentationAvailable: segmentationAvailable)
                if needsInHandSegmentation {
                    livePipeline?.onSegmentationScheduled = { [weak coverage] time in
                        coverage?.scheduleSegmentation(at: time)
                    }
                    livePipeline?.onSegmentationResult = { [weak coverage, weak source] result in
                        source?.acceptRecordingSegmentation(result)
                        coverage?.submitSegmentation(result)
                    }
                }
                coveragePipeline = coverage
                source.coverage = coverage
                surfaceCoverage = coverage.current()
                source.setManifestValue("coverage", coverage.manifest())
                coverage.onUpdate = { [weak self, weak coverage] _ in
                    Task { @MainActor in
                        guard let self, let coverage, self.coveragePipeline === coverage, self.isCapturing else { return }
                        // Cross-queue notifications can arrive out of order. Read the
                        // current state so an older frame cannot undo a newer pause.
                        let snapshot = coverage.current()
                        self.surfaceCoverage = snapshot
                        if self.state == .scanning { self.cue(snapshot.prompt) }
                    }
                }
            }
            source.onLive = { [weak self, weak source] live in Task { @MainActor in
                guard let self, let source, self.source === source else { return }
                self.apply(live)
            } }
            source.onInterrupted = { [weak self, weak source] in Task { @MainActor in
                guard let self, let source, self.source === source else { return }
                self.stop(reason: "interrupted")
            } }
            source.onTimeLimit = { [weak self, weak source] in Task { @MainActor in
                guard let self, let source, self.source === source else { return }
                self.stop(reason: "time_limit")
            } }
            source.onError = { [weak self, weak source] error in Task { @MainActor in
                guard let self, let source, self.source === source else { return }
                self.error = error
                self.stop(reason: "interrupted")
            } }
            source.onWriteFailure = { [weak self, weak source] error in Task { @MainActor in
                guard let self, let source, self.source === source else { return }
                self.error = error
                self.stop(reason: "failed")
            } }
            self.source = source
            source.start()
            state = .tapSeed
            startedAt = HostClock.now()
            lastFrameAt = startedAt
            UIApplication.shared.isIdleTimerDisabled = true
            cue(selectionCopy, force: true)
            watchdog = Task { [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    guard !Task.isCancelled, let self, self.isCapturing else { return }
                    self.tick()
                }
            }
        } catch {
            store.activeHandheldProjectID = nil
            self.error = "Couldn't start recording: \(error.localizedDescription)"
            state = .failed
        }
    }

    func select(point: CGPoint, frame: LabSeedFrame) {
        if canAddObjects {
            toggleObject(point: point, frame: frame)
            return
        }
        if isScene {
            selectScene(focus: point, frame: frame)
            return
        }
        guard scanMode.isObject, state == .tapSeed, let source, frame.recordingID == source.previewID, frame.id < 0 else { return }
        state = .countdown
        selectedAt = HostClock.now()
        preparationStartedAt = selectedAt
        selectedPoint = point
        preparationRetry = false
        phase("settle")
        source.focus(at: point)
        source.selectPreviewSeed(frame, point: point) { [weak self, weak source] in
            Task { @MainActor in
                guard let self, let source, self.source === source else { return }
                self.beginCountdown()
            }
        }
    }

    /// Surface mode: the user dragged over a region (four corners, native normalised) on the preview image `frame`.
    /// Its bounding box seeds the box tracker; focus and exposure settle on its centre, as after a tap.
    func selectRegion(corners: [CGPoint], frame: LabSeedFrame) {
        guard scanMode == .surface, state == .tapSeed, let source, frame.recordingID == source.previewID, frame.id < 0,
              let ordered = SurfaceSelection.ordered(corners) else {
            if scanMode == .surface, state == .tapSeed { cue("Drag a larger rectangle", force: true) }
            return
        }
        let box = SurfaceSelection.boundingBox(ordered)
        guard let relative = SurfaceSelection.relative(ordered, to: box) else { return }
        surfaceRelative = relative
        let centre = SurfaceSelection.seedPoint(ordered)
        state = .countdown
        selectedAt = HostClock.now()
        preparationStartedAt = selectedAt
        selectedPoint = centre
        preparationRetry = false
        phase("settle")
        source.focus(at: centre)
        source.selectPreviewRegion(frame, box: box) { [weak self, weak source] in
            Task { @MainActor in
                guard let self, let source, self.source === source else { return }
                self.beginCountdown()
            }
        }
    }

    /// Scene mode: a tap only says where to focus; nothing is followed. Focus, exposure and white balance settle and
    /// lock as after any selection.
    private func selectScene(focus point: CGPoint, frame: LabSeedFrame) {
        guard state == .tapSeed, let source, frame.recordingID == source.previewID, frame.id < 0 else { return }
        state = .countdown
        selectedAt = HostClock.now()
        preparationStartedAt = selectedAt
        selectedPoint = point
        preparationRetry = false
        phase("settle")
        source.focus(at: point)
        source.selectPreviewScene(frame) { [weak self, weak source] in
            Task { @MainActor in
                guard let self, let source, self.source === source else { return }
                self.beginCountdown()
            }
        }
    }

    /// A part of the object can be lassoed (one object only: not together with added objects).
    var canSelectParts: Bool {
        scanMode.isObject && state == .ready && !isRecording && (live.feedback?.companions.isEmpty ?? true)
            && partRelative.count < PartSelection.maxParts
    }

    func togglePartDrawing() {
        guard canSelectParts || drawingPart else { return }
        drawingPart.toggle()
        source?.setPreviewCompanionsOpen(canAddObjects)
        if drawingPart { cue("Draw round the part", force: true) }
    }

    /// A loop drawn round part of the object (native normalised points) on the preview.
    func addPart(path: [CGPoint]) {
        defer { drawingPart = false; source?.setPreviewCompanionsOpen(canAddObjects) }
        guard canSelectParts, let roi = live.feedback?.roi, live.feedback?.tracking == true,
              let loop = PartSelection.loop(path), let relative = SurfaceSelection.relative(loop, to: roi) else {
            cue("Loop not usable; draw a larger one", force: true)
            return
        }
        partRelative.append(relative)
        cue("Part \(partRelative.count) selected", force: true)
    }

    func clearParts() {
        partRelative.removeAll()
        drawingPart = false
        source?.setPreviewCompanionsOpen(canAddObjects)
    }

    /// The lassoed parts on the current tracked box, for drawing.
    var partOutlines: [[CGPoint]] {
        guard let roi = live.feedback?.roi else { return [] }
        return partRelative.compactMap { SurfaceSelection.place($0, in: roi) }
    }

    /// Surface mode: the region's corners on the current tracked box, or nil.
    var surfaceCorners: [CGPoint]? {
        guard scanMode == .surface, let relative = surfaceRelative, let roi = live.feedback?.roi else { return nil }
        return SurfaceSelection.place(relative, in: roi)
    }

    /// In Ready: a tap inside an added object's box removes it; elsewhere it adds the object under the tap.
    private func toggleObject(point: CGPoint, frame: LabSeedFrame) {
        guard let source, frame.recordingID == source.previewID, frame.id < 0 else { return }
        let boxes = live.feedback?.companions.map(\.roi) ?? []
        if let index = MultiTapSelection.hit(point, boxes: boxes) {
            source.removePreviewCompanion(at: index)
            return
        }
        if let roi = live.feedback?.roi, roi.contains(point) { return }      // the first object again
        guard MultiTapSelection.canAdd(added: boxes.count) else {
            cue("At most \(MultiTapSelection.maxObjects) objects", force: true)
            return
        }
        pendingObjectAdditions += 1
        source.addPreviewCompanion(frame, point: point) { [weak self] added in
            Task { @MainActor in
                guard let self else { return }
                self.pendingObjectAdditions = max(0, self.pendingObjectAdditions - 1)
                guard !self.isRecording else { return }
                self.cue(added ? "Object \(self.objectCount) added" : "Not added; tap again",
                         force: true)
            }
        }
    }

    private func beginCountdown() {
        guard state == .countdown, let source else { return }
        preparationObserving = true
        sequence = Task { [weak self] in
            guard let self else { return }
            let attemptStarted = HostClock.now()
            // Focus/exposure/WB settle for at least two seconds after the tap.
            let wait = self.sensor == .avfLiDAR ? 0 : max(0, 2 - (HostClock.now() - (self.selectedAt ?? HostClock.now())))
            try? await Task.sleep(nanoseconds: UInt64(wait * 1_000_000_000))
            guard !Task.isCancelled, self.state == .countdown else { return }
            let locks: [String: Any] = await withCheckedContinuation { continuation in
                source.lockForCapture { continuation.resume(returning: $0) }
            }
            guard !Task.isCancelled, self.state == .countdown else { return }
            self.preparationObserving = false
            source.feedback?.resetDistanceAssociation(reason: "preparation_lock_completed")
            self.rgbFormat["locks"] = locks
            source.setManifestValue("rgb_format", self.rgbFormat)
            self.preparationAttempts.append(["attempt": self.preparationAttempts.count + 1,
                "started": attemptStarted, "finished": HostClock.now(), "locks": locks])
            source.setManifestValue("preparation_attempts", self.preparationAttempts)
            self.closePhase()
            if self.sensor == .avfLiDAR, locks["verified"] as? Bool != true {
                self.error = locks["error"] as? String ?? "Camera preparation failed. Hold still and retry."
                self.preparationRetry = true
                // Preparation is preview-only. Keep the selected target and allow retry.
                source.setManifestValue("preparation_state", "retry_available")
                if self.preparationAttempts.count >= CapturePolicy.maxPreparationAttempts {
                    self.error = "Camera preparation failed after \(CapturePolicy.maxPreparationAttempts) attempts: \(self.error ?? "lock verification failed")"
                    self.stop(reason: "failed")
                }
                return
            }
            let focusReady = locks["focus"] as? Bool == true || (self.sensor == .frontTrueDepth && locks["fixed_focus"] as? Bool == true)
            guard focusReady, locks["exposure"] as? Bool == true,
                  locks["white_balance"] as? Bool == true else {
                self.error = "The camera could not lock focus, exposure and white balance. Retake using rear AVFoundation LiDAR."
                self.stop(reason: "failed")
                return
            }
            self.error = nil
            source.setManifestValue("preparation_state", "ready")
            if let exposure = locks["automatic_exposure"] as? [String: Any] {
                self.lightAdvice = exposure["light_advice_text"] as? String
            }
            self.state = .ready
            source.setPreviewCompanionsOpen(self.canAddObjects)
            self.cue("Camera ready", force: true)
        }
    }

    func startRecording() {
        guard readyToRecord, let source, let pendingRecording else { return }
        do {
            let writer = try pendingRecording()
            self.pendingRecording = nil
            recordingID = writer.recordingID
            recordingStarted = true
            awaitingRecordedSeed = true
            recordedSeedRequested = false
            pendingObjectAdditions = 0
            source.setPreviewCompanionsOpen(false)
            startedAt = HostClock.now()
            state = .countdown
            lightAdvice = nil
            phases = []
            source.beginRecording(writer)
            if usesSurfaceViewMap && workflow == .inHand {
                let identity = writer.recordingID
                source.awaitTrackedRecordingSeed(prompt: prompt) { [weak self, weak source] accepted in
                    Task { @MainActor in
                        guard let self, let source, self.source === source,
                              self.isRecording, self.recordingID == identity else { return }
                        guard accepted else {
                            self.error = "Object tracking failed on the recorded image. Select the object again before recording."
                            self.stop(reason: "failed")
                            return
                        }
                        self.awaitingRecordedSeed = false
                        self.startRecordedCountdown()
                    }
                }
            }
            source.setManifestValue("preview_selection", ["time": selectedAt ?? startedAt,
                "x": Double(selectedPoint?.x ?? 0), "y": Double(selectedPoint?.y ?? 0),
                "recording_requested_at": startedAt, "preview_is_recorded": false])
            phase("settle")
            source.setRecordingDeadline(startedAt + HandheldConfig.maxRecordingSeconds(scene: isScene, extend: mayExtend))
        } catch {
            self.error = "Couldn't start recording: \(error.localizedDescription)"
            stop(reason: "failed")
        }
    }

    private func startRecordedCountdown() {
        guard isRecording, state == .countdown, let source else { return }
        sequence = Task { [weak self] in
            guard let self else { return }
            for n in stride(from: 3, through: 1, by: -1) {
                self.countdown = n
                self.cue(String(n), force: true)
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                guard !Task.isCancelled else { return }
            }
            self.countdown = nil
            self.lightAdvice = nil
            self.closePhase()
            self.state = .upright
            self.phase("upright")
            self.cue(Self.uprightCopy, force: true)
            try? await Task.sleep(nanoseconds: 2_000_000_000)
            guard !Task.isCancelled else { return }
            self.closePhase()
            self.state = .scanning
            self.coveragePipeline?.activate()
            self.progress = ScanProgress()
            self.extending = false
            self.scanStart = HostClock.now()
            self.phase("scan")
            source.setRecordingDeadline((self.scanStart ?? HostClock.now()) + self.scanLimit, scanning: true)
            self.cue(self.scanInstruction, force: true)
        }
    }

    func retryPreparation() {
        guard state == .countdown, preparationRetry, preparationAttempts.count < CapturePolicy.maxPreparationAttempts,
              let source, let selectedPoint else { return }
        preparationRetry = false
        error = nil
        lightAdvice = nil
        selectedAt = HostClock.now()
        source.focus(at: selectedPoint)
        closePhase()
        phase("settle")
        beginCountdown()
    }

    func chooseObjectAgain() {
        guard isCapturing, !isRecording else { return }
        stop()
        start()
    }

    private func phase(_ name: String) {
        source?.feedback?.resetDistanceAssociation(reason: "phase_\(name)")
        let now = HostClock.now()
        phases.append(["name": name, "t0": now, "t1": now])
        source?.setManifestValue("phases", phases)
    }

    private func closePhase() {
        guard !phases.isEmpty else { return }
        let now = HostClock.now()
        phases[phases.count - 1]["t1"] = scanStart.map { min(now, $0 + scanLimit) } ?? now
        source?.setManifestValue("phases", phases)
    }

    private func apply(_ live: LabLive) {
        guard isCapturing else { return }
        self.live = live
        if state == .scanning, let start = scanStart, let t = live.frameTime, let usable = live.usableSample {
            progress.observe(elapsed: t - start, usable: usable, attitude: live.attitude)
        }
        if usesSurfaceViewMap && workflow == .inHand, let livePipeline {
            guidance = livePipeline.snapshot()
        }
        if live.frameTime != nil { lastFrameAt = HostClock.now() }
        if isScene, awaitingRecordedSeed, !recordedSeedRequested, let frame = live.seedFrame, frame.id >= 0,
           frame.recordingID == recordingID, let source {
            // The first recorded frame anchors the recording for the PC; it names no object.
            recordedSeedRequested = true
            source.selectSceneAnchor(frame) { [weak self, weak source] in
                Task { @MainActor in
                    guard let self, let source, self.source === source else { return }
                    self.awaitingRecordedSeed = false
                    self.startRecordedCountdown()
                }
            }
            return
        }
        if awaitingRecordedSeed, !recordedSeedRequested, let number = lostObjectNumber {
            // An added object's tracker never re-acquires it: its tap cannot be placed on a recorded frame.
            error = "Object \(number) was lost before recording began. Choose the objects again."
            stop(reason: "failed")
            return
        }
        if awaitingRecordedSeed, !recordedSeedRequested, !(usesSurfaceViewMap && workflow == .inHand),
           let frame = live.seedFrame, frame.id >= 0,
           frame.recordingID == recordingID, let source, let roi = live.feedback?.roi,
           live.feedback?.tracking == true || HostClock.now() - startedAt > 1.5 {
            // After a 1.5 s grace the last box anchors the recording even when the live tracker lost the object:
            // the user is aiming at it, and the PC's tracker takes it from there.
            // A fresh encoded frame anchors the PC bundle. The earlier preview
            // tap is never assigned a recording frame ID or timestamp. Every added object's
            // box centre on this same frame goes with it (multi-tap).
            let point = CGPoint(x: roi.midX, y: roi.midY)
            let companions = (live.feedback?.companions ?? []).map { CGPoint(x: $0.roi.midX, y: $0.roi.midY) }
            recordedSeedRequested = true
            if scanMode == .surface {
                // The region on this recorded frame: the dragged corners placed in the tracked box.
                guard let relative = surfaceRelative, let corners = SurfaceSelection.place(relative, in: roi) else {
                    error = "The selected region left the view before recording began. Select it again."
                    stop(reason: "failed")
                    return
                }
                source.selectSurface(frame, corners: corners) { [weak self, weak source] accepted in
                    Task { @MainActor in
                        guard let self, let source, self.source === source else { return }
                        guard accepted else {
                            self.error = "The selected region could not be placed on the recording. Select it again."
                            self.stop(reason: "failed")
                            return
                        }
                        self.awaitingRecordedSeed = false
                        self.startRecordedCountdown()
                    }
                }
                return
            }
            let parts = partRelative.compactMap { SurfaceSelection.place($0, in: roi) }
            guard parts.count == partRelative.count else {
                error = "A selected part left the view before recording began. Select it again."
                stop(reason: "failed")
                return
            }
            source.selectSeed(frame, point: point, prompt: prompt, companions: companions,
                              mode: scanMode.rawValue, parts: parts) { [weak self, weak source] in
                Task { @MainActor in
                    guard let self, let source, self.source === source else { return }
                    self.awaitingRecordedSeed = false
                    self.startRecordedCountdown()
                }
            }
        }
        guard let feedback = live.feedback, selectedAt != nil else { return }
        if isScene {
            // Nothing is followed in a scene: only motion and light advice; no object loss, no automatic stop.
            feedbackText = feedback.tooFast ? "Too fast" : live.exposureWarning ?? ""
            if state == .scanning { cue(feedbackText) }
            return
        }
        var tracking = feedback.tracking
        var lostSeconds = feedback.lostSeconds
        if usesLegacyLiveGuidance, livePipeline != nil,
           guidance.segmentation.state == .tracking || guidance.segmentation.state == .lost {
            tracking = guidance.segmentation.mask.map { HostClock.now() >= $0.time && HostClock.now() - $0.time < 0.35 } ?? false
            if tracking { liveLostAt = nil }
            else if liveLostAt == nil { liveLostAt = HostClock.now() }
            lostSeconds = liveLostAt.map { HostClock.now() - $0 } ?? 0
        }
        let text: String
        let distance = feedback.freshDistance(at: HostClock.now())
        let noun = scanMode == .surface ? "region" : "object"
        // Vision can also pin a box to the edge indefinitely (1,741 frames in the
        // composite in-hand take). Give a brief framing cue, then keep gyro/light advice.
        let now = HostClock.now()
        if feedback.inFrame || !tracking || !isRecording { edgeSince = nil }
        else if edgeSince == nil { edgeSince = now }
        let cameraAdvice = feedback.tooFast ? "Too fast" : live.exposureWarning ?? ""
        if !tracking && lostSeconds > 0 {
            text = state == .ready && readyToRecord ? "Live tracking paused. You can still record." : cameraAdvice
        } else if let edgeSince, now - edgeSince >= 2 { text = cameraAdvice }
        else if !feedback.inFrame { text = "Keep the whole \(noun) in view" }
        else if feedback.tooFast { text = "Too fast" }
        else if feedback.tooCloseForFocus { text = "Too close for focus" }
        else if feedback.tooClose {
            text = String(format: "Too close (min %.0f cm)", 100 * (live.nearFocusMetres ?? CaptureWarnings.fallbackNearMetres))
        }
        else if feedback.tooFarForFocus { text = "Too far for focus" }
        else if sensor != .avfLiDAR, let distance, distance > HandheldConfig.experimentalFarAdviceMetres {
            text = "Move closer"
        }
        else if let warning = live.exposureWarning { text = warning }
        else { text = "" }
        feedbackText = text
        if state == .scanning { cue(text) }
        // No automatic stop on a lost live box (it stopped recordings the PC could still use).
    }

    private func tick() {
        let now = HostClock.now()
        if ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue {
            stop(reason: "thermal")
        } else if HandheldFiles.freeBytes() < HandheldConfig.minFreeWhileRecording {
            stop(reason: "storage")
        } else if now - lastFrameAt > 5 {
            error = "The camera stopped delivering frames. Retake to continue."
            stop(reason: "interrupted")
        } else if !isRecording, state == .countdown, countdown == nil, lightAdvice == nil, let preparationStartedAt,
                  now - preparationStartedAt >= CapturePolicy.preparationBudgetSeconds {
            error = "Camera preparation exceeded its 30-second budget. Retake to try again."
            stop(reason: "failed")
        } else if isRecording && awaitingRecordedSeed && now - startedAt > 10 {
            error = "The selected object was lost before recording could start. Please select it again."
            stop(reason: "failed")
        } else if !isRecording, state == .countdown, !preparationObserving, preparationAttempts.isEmpty, countdown == nil, let selectedAt, now - selectedAt > 15 {
            error = "Object selection or camera locking timed out. Retake to try again."
            stop(reason: "failed")
        } else if isRecording && now - startedAt >= HandheldConfig.maxRecordingSeconds(scene: isScene, extend: mayExtend) {
            stop(reason: "time_limit")
        } else if let scanStart {
            scanElapsed = now - scanStart
            if scanElapsed >= HandheldConfig.scanSeconds(scene: isScene) {
                if mayExtend && scanElapsed < scanLimit && progress.needsMore(stationary: workflow == .stationary) {
                    if !extending { cue("Keep going for more detail", force: true) }
                    extending = true
                } else { stop(reason: "time_limit") }
            }
        }
        if isRecording, state == .upright || state == .scanning || (state == .countdown && countdown == nil) { closePhase() }
    }

    func stop(reason: String = "user") {
        guard isCapturing, let source else { return }
        sequence?.cancel()
        watchdog?.cancel()
        livePipeline?.stop()
        if !isRecording {
            _ = coveragePipeline?.stop()
            source.stop()
            self.source = nil; livePipeline = nil; coveragePipeline = nil; pendingRecording = nil
            UIApplication.shared.isIdleTimerDisabled = false
            speech.stopSpeaking(at: .immediate)
            let previousError = error
            resetForNextRecording()
            if reason == "failed" || reason == "interrupted" { error = previousError; state = .failed }
            return
        }
        source.setManifestValue("scan_progress", ["sampled_windows": progress.sampled, "usable_windows": progress.good,
            "camera_directions": progress.directions, "extended": extending, "limit_s": scanLimit] as [String: Any])
        if let coveragePipeline { source.setManifestValue("coverage", coveragePipeline.stop()) }
        if reason != "interrupted" { closePhase() }
        state = .finishing
        countdown = nil
        speech.stopSpeaking(at: .immediate)
        AudioServicesPlaySystemSound(1114)
        let status = reason == "interrupted" ? "interrupted" : (reason == "failed" ? "failed" : "complete")
        if let error {
            source.setManifestValue(reason == "failed" || reason == "interrupted" ? "failure_reason_detail" : "stop_detail", error)
        }
        // Keep the model/store alive through the finite close, even if this view disappears.
        source.endRecording(status: status, stopReason: reason) { [self] failure, resolutionFailure in
            Task { @MainActor in
                if let resolutionFailure {
                    fullResolutionSuspension = resolutionFailure
                    UserDefaults.standard.set(resolutionFailure, forKey: HandheldConfig.fullResolutionSuspensionKey)
                }
                self.finished(failure: failure)
            }
        }
        source.stop()
    }

    private func finished(failure: String?) {
        error = failure ?? error
        store.activeHandheldProjectID = nil
        UIApplication.shared.isIdleTimerDisabled = false
        source = nil
        livePipeline = nil
        coveragePipeline = nil
        live.seedFrame = nil
        guard var project = store.project(id: projectID), var info = project.handheld else { state = .failed; return }
        let folder = store.paths(for: projectID).handheldBundle(info.bundleFolder)
        if let manifest = HandheldFiles.manifest(folder) {
            HandheldFiles.update(&info, from: manifest, folder: folder)
            if let health = manifest["full_resolution_health"] as? [String: Any],
               let reason = health["fallback_reason"] as? String {
                fullResolutionSuspension = reason
                UserDefaults.standard.set(reason, forKey: HandheldConfig.fullResolutionSuspensionKey)
            }
            if manifest["seed"] == nil { error = error ?? "The tapped frame was not committed. Retake and select the object." }
        } else { info.bundleState = .failed }
        project.handheld = info
        project.status = .captured
        project.errorMessage = failure ?? error
        do { try store.save(project) } catch { self.error = error.localizedDescription }
        state = .done
        recordingStarted = false
    }

    /// Records the object again after it was turned over (EXISTING-PRODUCTS.md R7): the pass just recorded stays in
    /// the project with its own upload and PC job; the new recording is the next pass of the same capture group.
    func recordFlipPass() {
        guard state == .done else { return }
        let latest = store.project(id: projectID)?.handheld
        guard latest?.hasRecording == true else { retake(); return }
        if let latest {
            let folder = store.paths(for: projectID).handheldBundle(latest.bundleFolder)
            inheritCameraChoices(from: HandheldFiles.manifest(folder))
        }
        resetForNextRecording()
        passRole = .flip
    }

    func retake() {
        guard state == .done || state == .failed else { return }
        resetForNextRecording()
        // Replaces the latest pass (its files stay on disk); a project without any recording starts with its first.
        passRole = store.project(id: projectID)?.handheld == nil ? .first : .retake
    }

    private func resetForNextRecording() {
        // A new UUID recording leaves the previous recording/archive on disk until deletion.
        progress = ScanProgress(); extending = false
        phases = []; scanStart = nil; selectedAt = nil; scanElapsed = 0
        pendingRecording = nil; recordingStarted = false; awaitingRecordedSeed = false
        passID = UUID(); selectedPoint = nil; preparationRetry = false
        preparationStartedAt = nil; preparationAttempts = []
        preparationObserving = false
        lightAdvice = nil; selectedDimensions = nil
        edgeSince = nil
        live = LabLive(); error = nil; state = .intro
        guidance = LiveGuidance.Snapshot()
        surfaceCoverage = SurfaceCoverageSnapshot()
        liveLostAt = nil
    }

    func resetAutomaticResolution() {
        fullResolutionSuspension = nil
        UserDefaults.standard.removeObject(forKey: HandheldConfig.fullResolutionSuspensionKey)
    }

    private func inheritCameraChoices(from manifest: [String: Any]?) {
        let settings = manifest?["capture_settings"] as? [String: Any]
        if let setup = settings?["auto_setup"] as? [String: Any] {
            appleLog = (manifest?["rgb_format"] as? [String: Any])?["encoding"] as? String == "apple_log_10bit_bt2020"
            if let extend = setup["extend_for_quality"] as? Bool { extendForQuality = extend }
            if let refocus = setup["refocus_at_pauses"] as? Bool { allowRefocus = refocus }
            if let allow = (setup["torch_preference"] ?? setup["allow_torch_assist"]) as? Bool { allowTorchAssist = allow }
            if let raw = setup["resolution_requested"] as? String, let choice = CaptureResolution(rawValue: raw) {
                resolution = choice
            }
            if let raw = setup["exposure_policy"] as? String, let choice = CaptureExposurePolicy(rawValue: raw) {
                exposurePolicy = choice
            }
            if let tone = setup["global_tone_mapping"] as? [String: Any], let requested = tone["requested"] as? Bool {
                globalToneMappingEnabled = requested
            }
        } else {
            // A new project gets Automatic. Continuing an existing pass keeps its
            // recorded arm, including historical 1920/Legacy baselines.
            let rawResolution = settings?["resolution_requested"] as? String ?? settings?["resolution"] as? String
            if let rawResolution, let choice = CaptureResolution(rawValue: rawResolution) { resolution = choice }
            if let policy = manifest?["capture_policy"] as? [String: Any], let raw = policy["exposure"] as? String,
               let choice = CaptureExposurePolicy(rawValue: raw) {
                exposurePolicy = choice
            }
        }
    }

    func installLiveModels() {
        guard !installingModels, let config = PCServerConfig.load() else {
            modelStatus = "Pair this phone with the PC in Settings first."
            return
        }
        installingModels = true
        modelStatus = "Downloading and compiling EdgeTAM…"
        Task { [weak self] in
            do {
                try await Task.detached { try await LiveModelStore.install(config: config) }.value
                self?.modelStatus = "EdgeTAM installed"
                self?.liveGuidanceEnabled = UserDefaults.standard.bool(forKey: "handheldLiveGuidance")
            } catch { self?.modelStatus = error.localizedDescription }
            self?.installingModels = false
        }
    }

    func shutdown() {
        if isCapturing { stop(reason: "interrupted") }
        if starting { sequence?.cancel(); starting = false }
    }

    private func cue(_ text: String, force: Bool = false) {
        let now = HostClock.now()
        // No warning: forget the last one so it is spoken again when it comes back (the 5 s spacing still holds).
        guard !text.isEmpty else { lastCue = ""; return }
        guard force || (text != lastCue && now - lastCueAt >= 5 && !speech.isSpeaking) else { return }
        lastCue = text; lastCueAt = now
        if force { speech.stopSpeaking(at: .immediate) }
        AudioServicesPlaySystemSound(1103)
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        speech.speak(utterance)
    }
}
