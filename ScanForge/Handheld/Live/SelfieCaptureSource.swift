import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import simd

/// Experimental E0 path. Uses the shared writer/delivery/motion contract. Kept separate
/// because AVFLabSource's handheld profile intentionally permits only rear LiDAR.
final class SelfieCaptureSource: LabCaptureSource, AVCaptureDataOutputSynchronizerDelegate {
    private let session = AVCaptureSession()
    private let video = AVCaptureVideoDataOutput()
    private let depth = AVCaptureDepthDataOutput()
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private var device: AVCaptureDevice?
    private var observers: [NSObjectProtocol] = []
    private var fps = 30.0

    override func start() {
        observers.append(NotificationCenter.default.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil) { [weak self] _ in self?.onInterrupted?() })
        observers.append(NotificationCenter.default.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { [weak self] _ in self?.onError?("TrueDepth capture interrupted") })
        queue.async { [self] in
            do { try configure(); session.startRunning() }
            catch { onError?(error.localizedDescription) }
        }
    }
    override func stop() {
        observers.forEach { NotificationCenter.default.removeObserver($0) }; observers = []
        queue.async { [self] in if session.isRunning { session.stopRunning() } }
    }
    private func configure() throws {
        guard let camera = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front),
              let av = format.avFormat, let depthFormat = format.avDepthFormat,
              let duration = HandheldConfig.avFrameDuration(for: av), duration.seconds > 0 else { throw LabError.unavailable("Front TrueDepth") }
        device = camera; fps = 1 / duration.seconds
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .inputPriority
        let input = try AVCaptureDeviceInput(device: camera)
        guard session.canAddInput(input) else { throw LabError.configuration("TrueDepth input") }
        session.addInput(input)
        video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        video.alwaysDiscardsLateVideoFrames = true
        depth.isFilteringEnabled = false; depth.alwaysDiscardsLateDepthData = true
        guard session.canAddOutput(video), session.canAddOutput(depth) else { throw LabError.configuration("TrueDepth outputs") }
        session.addOutput(video); session.addOutput(depth)
        try camera.lockForConfiguration()
        camera.activeFormat = av; camera.activeDepthDataFormat = depthFormat
        camera.activeVideoMinFrameDuration = duration; camera.activeVideoMaxFrameDuration = duration
        if camera.isFocusModeSupported(.continuousAutoFocus) { camera.focusMode = .continuousAutoFocus }
        if camera.isExposureModeSupported(.continuousAutoExposure) { camera.exposureMode = .continuousAutoExposure }
        if camera.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { camera.whiteBalanceMode = .continuousAutoWhiteBalance }
        // Calibration/LUT metadata describes native, unrectified pixels, as on the rear path.
        camera.videoZoomFactor = min(max(1, camera.minAvailableVideoZoomFactor), camera.maxAvailableVideoZoomFactor)
        if camera.isGeometricDistortionCorrectionSupported { camera.isGeometricDistortionCorrectionEnabled = false }
        if av.isVideoHDRSupported {
            camera.automaticallyAdjustsVideoHDREnabled = false
            camera.isVideoHDREnabled = false
        }
        camera.unlockForConfiguration()
        for connection in [video.connection(with: .video), depth.connection(with: .depthData)].compactMap({ $0 }) {
            if connection.isVideoRotationAngleSupported(0) { connection.videoRotationAngle = 0 }
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false; connection.isVideoMirrored = false
            }
        }
        if let connection = video.connection(with: .video) {
            if connection.isVideoStabilizationSupported { connection.preferredVideoStabilizationMode = .off }
            if connection.isCameraIntrinsicMatrixDeliverySupported { connection.isCameraIntrinsicMatrixDeliveryEnabled = true }
        }
        let sync = AVCaptureDataOutputSynchronizer(dataOutputs: [video, depth])
        sync.setDelegate(self, queue: queue); synchronizer = sync
    }
    override func focus(at point: CGPoint) {
        queue.async { [self] in if let device { Self.applyFocus(device, at: point) } }
    }
    override func lockForCapture(completion: @escaping ([String: Any]) -> Void) {
        queue.async { [self] in
            guard let device else { completion(["error": "no TrueDepth device"]); return }
            var locks = Self.applyLocks(device)
            // A failed configuration lock must not be treated as fixed-focus success.
            let fixedFocus = !device.isFocusModeSupported(.autoFocus) && !device.isFocusModeSupported(.continuousAutoFocus)
            locks["fixed_focus"] = fixedFocus && locks["error"] == nil
            if fixedFocus { locks["focus"] = false }
            completion(locks)
        }
    }
    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer, didOutput collection: AVCaptureSynchronizedDataCollection) {
        var frame = RGBDRecordingWriter.Frame(info: [:])
        if let sample = collection.synchronizedData(for: video) as? AVCaptureSynchronizedSampleBufferData {
            if sample.sampleBufferWasDropped { droppedRGB += 1 }
            else if let pb = CMSampleBufferGetImageBuffer(sample.sampleBuffer) {
                frame.pixelBuffer = pb; frame.rgbTime = CMSampleBufferGetPresentationTimeStamp(sample.sampleBuffer).seconds
                if let data = CMGetAttachment(sample.sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
                   data.count >= MemoryLayout<matrix_float3x3>.size {
                    frame.info["K"] = Self.rowMajor(data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) })
                    frame.info["K_ref"] = [CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb)]
                }
            }
        }
        if let sample = collection.synchronizedData(for: depth) as? AVCaptureSynchronizedDepthData {
            if sample.depthDataWasDropped { droppedDepth += 1 }
            else {
                let original = sample.depthData
                let converted = original.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
                let (data, w, h) = Self.packed(converted.depthDataMap, bytesPerPixel: 4)
                frame.depth = data; frame.depthSize = (w, h); frame.depthTime = sample.timestamp.seconds
                if let writer, describeNext {
                    describeNext = false
                    let accuracy = original.depthDataAccuracy == .absolute ? "absolute" : "relative"
                    writer.setManifestValue("depth_format", Self.depthFormat(accuracy: accuracy, filtered: false, confidence: false, width: w, height: h, fps: fps))
                    writer.setManifestValue("depth_source", ["source_pixel_format": LabFormat.fourCC(original.depthDataType), "accuracy": accuracy, "filtered": false,
                                                            "stored": "float32 z-depth metres", "experimental_pending_E0": true])
                    if let calibration = original.cameraCalibrationData { writer.setCalibration(AVFLabSource.calibration(calibration)) }
                }
            }
        }
        if let device {
            frame.info["exposure_s"] = device.exposureDuration.seconds; frame.info["iso"] = device.iso; frame.info["lens_position"] = device.lensPosition
        }
        if frame.pixelBuffer != nil || frame.depth != nil { deliver(frame) }
    }
}
