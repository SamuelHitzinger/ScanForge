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
    private let front: Bool
    private var lastTime = 0.0
    private var lastPublish = 0.0
    private var usingMask = false
    /// Set before capture starts. The recipient must hop to MainActor for UI changes.
    var onUpdate: ((Snapshot) -> Void)?

    init(front: Bool = false) { self.front = front; coverage = CoverageMap(front: front) }

    func snapshot() -> Snapshot {
        lock.lock(); var value = current; lock.unlock()
        value.segmentation = segmenter.snapshot()
        return value
    }
    func seed(at point: CGPoint, frame: LabSeedFrame) {
        segmenter.seed(at: point, frame: frame)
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
        if frame.pixelBuffer != nil {
            current.captureFrames += 1
            if let time = frame.rgbTime { current.captureDeliveryMS = max(0, HostClock.now() - time) * 1000 }
        }
        lock.unlock()
        guard active, let time = frame.rgbTime else { return }
        if let pb = frame.pixelBuffer { segmenter.submit(pb, time: time) }
        guard gate.wait(timeout: .now()) == .success else {
            lock.lock(); current.icpDropped += 1; lock.unlock(); return
        }
        // Depth is value-owned Data; strip RGB so ICP never retains camera buffers.
        var depthFrame = frame
        depthFrame.pixelBuffer = nil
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
}
