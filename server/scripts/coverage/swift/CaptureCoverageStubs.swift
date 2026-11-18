import CoreVideo
import Foundation

// Keep the realtime worker, exact join and admission policies real. The test
// supplies only data at their platform and geometry boundaries.
extension ProcessInfo {
    enum ThermalState: Int { case nominal, fair, serious, critical }
    var thermalState: ThermalState { .nominal }
}

enum HostClock {
    static func now() -> Double { ProcessInfo.processInfo.systemUptime }
}

enum RGBDRecordingWriter {
    struct Frame {
        var pixelBuffer: CVPixelBuffer?
        var rgbTime: Double?
        var depth: Data?
        var depthSize: (Int, Int)?
        var confidence: Data?
        var depthTime: Double?
        var info: [String: Any]
    }
}

enum HandheldFeedback {
    struct State {
        var tracking = true
        var roi: CGRect? = nil
        var tooFast = false
        var tooClose = false
        var tooFarForFocus = false
        var blurry = false
    }
}

enum LiveSegmenter {
    struct Mask {
        let time: Double
        let tag: Int
    }

    struct FrameResult {
        let time: Double
        let mask: Mask?
        var isSeed = false
    }
}

struct SurfaceCoverageSnapshot {
    var mesh = SurfaceTriangleMesh()
    var meshTime: Double?
    var meshLimited = false
    var pose: CoveragePose?
    var tracking = false
    var time: Double?
    var tint: [Int] = []
    var prompt = ""
    var frameMetadata: [String: Any] = [:]
    var seenShares: [String: Double] = [:]
}

struct CoverageVisualInput {
    let imageTag: Int

    struct Depth {
        let value: Double?
        var hasCoverageDepth: Bool { value != nil }
        func axial(_ point: SIMD2<Double>) -> Double? { value }
    }

    struct Calibrated {
        let image: Int
        let camera: Int
        let depth: Depth
        let opticalToMotion: [Double]
        let mask: [Bool]?
    }

    static func copy(_ buffer: CVPixelBuffer, maximumWidth: Int = 640) -> Self? { Self(imageTag: buffer.tag) }

    func calibrated(_ frame: RGBDRecordingWriter.Frame, mask: LiveSegmenter.Mask? = nil,
                    requiresMotion: Bool = true) -> Calibrated? {
        // The real calibrator rejects mismatched mask PTS and releases platform buffers.
        guard let time = frame.rgbTime, frame.pixelBuffer == nil,
              mask.map({ abs($0.time - time) <= 1e-6 }) ?? true,
              let camera = frame.info["K"] as? Int,
              frame.info["depth_cal"] is [String: Any] else { return nil }
        return Calibrated(image: imageTag, camera: camera,
                          depth: Depth(value: frame.depth?.first.map { Double($0) / 100 }),
                          opticalToMotion: [], mask: mask.map { [$0.tag == imageTag] })
    }
}

enum CoverageHarnessProbe {
    struct WorkBlock {
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let exited = DispatchSemaphore(value: 0)
    }

    private static let lock = NSLock()
    private static var nextBlock: WorkBlock?

    static func arm(_ block: WorkBlock) {
        lock.lock(); defer { lock.unlock() }
        nextBlock = block
    }

    static func blockWorkerIfRequested() {
        lock.lock()
        let block = nextBlock
        nextBlock = nil
        lock.unlock()
        guard let block else { return }
        block.entered.signal()
        _ = block.release.wait(timeout: .now() + 3)
        block.exited.signal()
    }
}

final class ObjectVisualTracker {
    private(set) var continuityLost = false

    struct Frame {
        let time: Double
        let image: Int
        let depthAt: (SIMD2<Double>) -> Double?
        let mask: [Bool]
        let camera: Int
    }

    struct Result {
        let time: Double
        let imageTag: Int
        let cameraTag: Int
        let measuredDepth: Double?
        var objectToCamera: RGBDWindowOptimizer.Pose { .identity }
        var refinedPoses: [Double: Int] = [:]
    }

    func process(_ frame: Frame) -> Result? {
        guard frame.mask == [true] else { return nil }
        CoverageHarnessProbe.blockWorkerIfRequested()
        if frame.image == -1 { continuityLost = true; return nil }
        return Result(time: frame.time, imageTag: frame.image, cameraTag: frame.camera,
                      measuredDepth: frame.depthAt(.zero))
    }
}

struct CoveragePose { init(mapToCamera: Int) {} }
final class CaptureSurfaceMesh {
    struct Output {
        var mesh = SurfaceTriangleMesh()
        var time: Double?
        var metadata: [String: Any] = [:]
    }
    init(object: Bool) {}
    func stop() {}
    func current() -> Output { Output() }
    func submit(_ frame: RGBDRecordingWriter.Frame, pose: CoveragePose, mask: LiveSegmenter.Mask?,
                sharp: ClosedRange<Double>?, qualified: Bool, corrections: [Double: CoveragePose],
                rawObjectPose: RGBDWindowOptimizer.Pose? = nil, graphCorrections: ObjectCoverageGraph.Snapshot? = nil) {}
}

final class CaptureObjectRevisits {
    struct Output {
        var graph: ObjectCoverageGraph.Snapshot?
        var metadata: [String: Any] = [:]
    }
    func stop() {}
    var ready: Bool { true }
    func current() -> Output { Output() }
    func submit(_ visual: CoverageVisualInput, frame: RGBDRecordingWriter.Frame,
                mask: LiveSegmenter.Mask, tracking: ObjectVisualTracker.Result) {}
}

struct StationaryVisualTracker {
    static let maxPoseDepthM = 4.6
    struct Result {}

    mutating func process(time: Double, image: Int, camera: Int, opticalToMotion: [Double],
                          hasCoverageDepth: Bool, depthAt: (SIMD2<Double>) -> Double?) -> Result? { nil }
}

final class SurfaceCoverageTracker {
    enum Mode { case world, object }

    let manifest: [String: Any] = [:]

    init(mode: Mode, focusDistanceM: Double?, visualTracking: Bool) {}

    func processVisual(_ frame: RGBDRecordingWriter.Frame, tracking: StationaryVisualTracker.Result?,
                       sharpRangeM: ClosedRange<Double>?, allowsObservation: Bool,
                       roi: CGRect?) -> SurfaceCoverageSnapshot { .init() }

    func processObjectVisual(_ frame: RGBDRecordingWriter.Frame, tracking: ObjectVisualTracker.Result?,
                             mask: LiveSegmenter.Mask?, sharpRangeM: ClosedRange<Double>?,
                             allowsObservation: Bool) -> SurfaceCoverageSnapshot {
        var metadata: [String: Any] = ["probe_raw_depth_present": frame.depth != nil,
                                      "probe_coverage_depth": tracking?.measuredDepth != nil,
                                      "probe_original_buffer_stripped": frame.pixelBuffer == nil]
        metadata["probe_image_tag"] = tracking?.imageTag
        metadata["probe_camera_tag"] = tracking?.cameraTag
        metadata["probe_mask_tag"] = mask?.tag
        metadata["probe_calibration_tag"] = (frame.info["depth_cal"] as? [String: Any])?["probe_tag"]
        metadata["probe_frame_time"] = frame.rgbTime
        metadata["probe_depth_time"] = frame.depthTime
        metadata["probe_axial_depth_m"] = tracking?.measuredDepth
        return SurfaceCoverageSnapshot(tracking: tracking != nil, time: frame.rgbTime,
                                       tint: tracking.map { [$0.imageTag] } ?? [], frameMetadata: metadata)
    }
}
