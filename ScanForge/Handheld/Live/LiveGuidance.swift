import CoreGraphics
import Foundation

/// Independent single-flight workers. Capture never waits for inference or ICP.
final class LiveGuidance {
    struct Snapshot {
        var segmentation = LiveSegmenter.Snapshot()
        var icp = DepthICP.Snapshot()
        var coverage = CoverageMap()
        var captureFrames = 0
        var captureDeliveryMS = 0.0
        var icpFrames = 0
        var icpDropped = 0
    }
    let segmenter = LiveSegmenter()
    private let icp = DepthICP()
    private var coverage = CoverageMap()
    private let queue = DispatchQueue(label: "scanforge.live.icp", qos: .userInitiated)
    private let gate = DispatchSemaphore(value: 1)
    private let lock = NSLock()
    private var current = Snapshot()
    private var stopped = false
    private var segmentationGeneration: UInt64 = 0
    private var segmentationScheduledHandler: ((Double) -> Void)?
    private var segmentationResultHandler: ((LiveSegmenter.FrameResult) -> Void)?
    private var lastSegmentationPublish = -Double.infinity
    private let front: Bool
    private let legacyTrackingEnabled: Bool
    private var lastTime = 0.0
    private var lastPublish = 0.0
    private var usingMask = false
    /// Set before capture starts. The recipient must hop to MainActor for UI changes.
    var onUpdate: ((Snapshot) -> Void)?
    /// Called on the capture queue before an admitted RGB propagation is handed to EdgeTAM.
    /// The recording writer still decides whether this RGB sample may be used by coverage.
    var onSegmentationScheduled: ((Double) -> Void)? {
        get { lock.lock(); defer { lock.unlock() }; return segmentationScheduledHandler }
        set { lock.lock(); segmentationScheduledHandler = newValue; lock.unlock() }
    }
    /// Called on the single-flight EdgeTAM queue once per completed inference, including a
    /// rejected input. The callback should only attempt a bounded join or schedule work.
    var onSegmentationResult: ((LiveSegmenter.FrameResult) -> Void)? {
        get { lock.lock(); defer { lock.unlock() }; return segmentationResultHandler }
        set { lock.lock(); segmentationResultHandler = newValue; lock.unlock() }
    }

    init(front: Bool = false, legacyTrackingEnabled: Bool = true) {
        self.front = front
        self.legacyTrackingEnabled = legacyTrackingEnabled
        coverage = CoverageMap(front: front)
    }

    func snapshot() -> Snapshot {
        lock.lock(); var value = current; lock.unlock()
        value.segmentation = segmenter.snapshot()
        return value
    }
    func seed(_ prompt: LiveSegmenter.SeedPrompt, frame: LabSeedFrame) {
        lock.lock()
        guard !stopped else { lock.unlock(); return }
        segmentationGeneration &+= 1
        let generation = segmentationGeneration
        lock.unlock()
        segmenter.seed(prompt, frame: frame) { [weak self] result in
            self?.publishSegmentation(result, generation: generation)
        }
        guard legacyTrackingEnabled else { return }
        queue.async { [self] in
            icp.reset(); coverage = CoverageMap(front: front); usingMask = false
            lastTime = 0; lastPublish = 0
        }
    }
    func stop() {
        lock.lock(); stopped = true; lock.unlock()
        segmenter.stop()
    }
    func submit(_ frame: RGBDRecordingWriter.Frame, feedback: HandheldFeedback.State) {
        lock.lock()
        let active = !stopped
        let generation = segmentationGeneration
        if frame.pixelBuffer != nil {
            current.captureFrames += 1
            if let time = frame.rgbTime { current.captureDeliveryMS = max(0, HostClock.now() - time) * 1000 }
        }
        lock.unlock()
        guard active, let time = frame.rgbTime else { return }
        if let pb = frame.pixelBuffer {
            segmenter.submit(pb, time: time, onScheduled: { [weak self] in
                self?.publishSegmentationScheduled(time, generation: generation)
            }) { [weak self] result in
                self?.publishSegmentation(result, generation: generation)
            }
        }
        guard legacyTrackingEnabled else { return }
        guard gate.wait(timeout: .now()) == .success else {
            lock.lock(); current.icpDropped += 1; lock.unlock(); return
        }
        // Depth is value-owned Data; strip RGB so ICP never retains camera buffers.
        var withoutRGB = frame
        withoutRGB.pixelBuffer = nil
        let depthFrame = withoutRGB
        queue.async { [self] in
            defer { gate.signal() }
            lock.lock(); let active = !stopped; lock.unlock()
            guard active else { return }
            let segmentation = segmenter.snapshot()
            let mask = segmentation.mask
            let fresh = mask.map { time >= $0.time && time - $0.time < 0.35 } ?? false
            let segmenterLost = segmentation.state == .lost || segmentation.state == .stopped
            // The ROI can include a hand/background. Never register a masked object to
            // that provisional reference or retain its points in the masked preview.
            if fresh && !usingMask {
                icp.reset(); coverage = CoverageMap(front: front); usingMask = true
            }
            // ROI is the fallback only before a live mask exists / when models are absent.
            let visible = mask != nil ? fresh : (feedback.tracking && !segmenterLost && !usingMask)
            let wasTracking = icp.snapshot.tracking
            _ = icp.process(depthFrame, mask: fresh ? mask : nil, roi: feedback.roi, targetVisible: visible)
            // At most 5 updates/s; bin dwell should not depend on sensor/inference FPS.
            if time - lastTime >= 0.2 || !icp.snapshot.tracking {
                coverage.update(cameraToObject: icp.snapshot.cameraToObject, tracking: icp.snapshot.tracking)
                lastTime = time
            }
            lock.lock()
            current.segmentation = segmentation; current.icp = icp.snapshot; current.coverage = coverage
            current.icpFrames += 1
            let result = current
            let publish = !stopped && (time - lastPublish >= 0.2 || wasTracking != icp.snapshot.tracking)
            lock.unlock()
            if publish { lastPublish = time; onUpdate?(result) }
        }
    }

    private func publishSegmentationScheduled(_ time: Double, generation: UInt64) {
        lock.lock()
        let handler = !stopped && generation == segmentationGeneration ? segmentationScheduledHandler : nil
        lock.unlock()
        handler?(time)
    }

    private func publishSegmentation(_ result: LiveSegmenter.FrameResult, generation: UInt64) {
        let segmentation = legacyTrackingEnabled ? nil : segmenter.snapshot()
        lock.lock()
        guard !stopped, generation == segmentationGeneration else { lock.unlock(); return }
        let handler = segmentationResultHandler
        var update: Snapshot?
        if let segmentation {
            let stateChanged = current.segmentation.state != segmentation.state
            current.segmentation = segmentation
            if stateChanged || result.isSeed || result.time - lastSegmentationPublish >= 0.2 {
                lastSegmentationPublish = result.time
                update = current
            }
        }
        lock.unlock()
        handler?(result)
        if let update { onUpdate?(update) }
    }
}
