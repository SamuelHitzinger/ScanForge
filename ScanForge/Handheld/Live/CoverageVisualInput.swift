import Accelerate
import CoreVideo
import Foundation
import simd

/// Copies only the reduced luma plane on the capture callback. Full camera buffers
/// never cross into the coverage queue. Calibration and rectification run there.
struct CoverageVisualInput {
    let width: Int
    let height: Int
    let pixels: [UInt8]

    static func copy(_ buffer: CVPixelBuffer, maximumWidth: Int = 640) -> Self? {
        guard maximumWidth == 640 || maximumWidth == 1280 else { return nil }
        let format = CVPixelBufferGetPixelFormatType(buffer)
        guard format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                || format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
              CVPixelBufferGetPlaneCount(buffer) == 2 else { return nil }
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
        let sourceWidth = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let sourceHeight = CVPixelBufferGetHeightOfPlane(buffer, 0)
        guard sourceWidth >= 8, sourceHeight >= 8 else { return nil }
        let scale = min(1, min(Double(maximumWidth) / Double(sourceWidth), Double(maximumWidth * 3 / 4) / Double(sourceHeight)))
        let w = Int((Double(sourceWidth) * scale).rounded())
        let h = Int((Double(sourceHeight) * scale).rounded())
        var source = vImage_Buffer(data: base, height: vImagePixelCount(sourceHeight),
            width: vImagePixelCount(sourceWidth), rowBytes: CVPixelBufferGetBytesPerRowOfPlane(buffer, 0))
        var pixels = [UInt8](repeating: 0, count: w * h)
        let code = pixels.withUnsafeMutableBytes { raw -> vImage_Error in
            var destination = vImage_Buffer(data: raw.baseAddress, height: vImagePixelCount(h),
                width: vImagePixelCount(w), rowBytes: w)
            return vImageScale_Planar8(&source, &destination, nil, vImage_Flags(kvImageDoNotTile))
        }
        guard code == kvImageNoError else { return nil }
        return Self(width: w, height: h, pixels: pixels)
    }

    struct Calibrated {
        let image: VisualFeatureTracking.Image
        let camera: RGBDWindowOptimizer.Camera
        let depth: StationaryImageDepth
        let opticalToMotion: [Double]
        let mask: [Bool]?
    }

    func calibrated(_ frame: RGBDRecordingWriter.Frame, mask: LiveSegmenter.Mask? = nil,
                    requiresMotion: Bool = true) -> Calibrated? {
        if let mask {
            guard let time = frame.rgbTime, abs(mask.time - time) <= 1e-6,
                  (1...16384).contains(mask.width), (1...16384).contains(mask.height),
                  mask.values.count == mask.width * mask.height else { return nil }
        }
        let rotation = Self.opticalToMotion(frame.info)
        guard !requiresMotion || rotation != nil else { return nil }
        guard let (dw, dh) = frame.depthSize,
              (2...4096).contains(dw), (2...4096).contains(dh),
              frame.depth != nil || (!requiresMotion && frame.info["pose_calibration_reused"] as? Bool == true),
              let cal = frame.info["depth_cal"] as? [String: Any],
              cal["source"] as? String == "AVCameraCalibrationData",
              (cal["version"] as? NSNumber)?.intValue == 2,
              cal["registered_to_rgb"] as? Bool == true,
              cal["depth_to_rgb_kind"] as? String == "already_registered",
              cal["depth_to_rgb_direction"] as? String == "depth_to_rgb",
              cal["depth_to_rgb_units"] as? String == "m",
              let transform = CalibratedDistance.numbers(cal["depth_to_rgb"]), transform.count == 16,
              transform.enumerated().allSatisfy({ abs($0.element - ($0.offset % 5 == 0 ? 1 : 0)) < 1e-8 }),
              let lens = CalibratedDistance.Lens(cal),
              abs((Double(width) / Double(height)) / (lens.rw / lens.rh) - 1) < 0.01,
              let kr = CalibratedDistance.Intrinsics(frame.info["K"], reference: frame.info["K_ref"],
                  width: width, height: height, origin: frame.info["K_pixel_origin"] as? String),
              let kd = CalibratedDistance.Intrinsics(cal["depth_intrinsics"], reference: cal["depth_intrinsics_reference"],
                  width: dw, height: dh, origin: cal["pixel_origin"] as? String) else { return nil }
        let camera = RGBDWindowOptimizer.Camera(fx: kr.fx, fy: kr.fy, cx: kr.cx, cy: kr.cy)
        let depthCamera = RGBDWindowOptimizer.Camera(fx: kd.fx, fy: kd.fy, cx: kd.cx, cy: kd.cy)
        let data = frame.depth ?? [Float](repeating: .nan, count: dw * dh).withUnsafeBytes { Data($0) }
        guard data.count == dw * dh * 4 else { return nil }
        var selectedDepth = data
        if let mask {
            selectedDepth.withUnsafeMutableBytes { raw in
                for y in 0..<dh { for x in 0..<dw {
                    let p = lens.map(Double(x), Double(y), width: dw, height: dh, inverse: true)
                    let u = kr.fx * (p.0 - kd.cx) / kd.fx + kr.cx
                    let v = kr.fy * (p.1 - kd.cy) / kd.fy + kr.cy
                    let native = lens.map(u, v, width: width, height: height, inverse: false)
                    if !mask.contains(x: (native.0 + 0.5) / Double(width), y: (native.1 + 0.5) / Double(height)) {
                        raw.storeBytes(of: Float.nan.bitPattern.littleEndian, toByteOffset: (y * dw + x) * 4, as: UInt32.self)
                    }
                } }
            }
        }
        guard let depth = StationaryImageDepth(width: dw, height: dh, packedDepth: selectedDepth,
                rgb: camera, depth: depthCamera, lens: lens,
                poseRangeM: mask == nil ? 0.1...StationaryVisualTracker.maxPoseDepthM : 0.1...0.6,
                maximumDepthSpanM: mask == nil ? nil : 0.012) else { return nil }
        var rectified = [Float](repeating: 0, count: width * height)
        var rectifiedMask = mask.map { _ in [Bool](repeating: false, count: width * height) }
        for y in 0..<height {
            for x in 0..<width {
                let p = lens.map(Double(x), Double(y), width: width, height: height, inverse: false)
                guard p.0 >= 0, p.1 >= 0, p.0 < Double(width - 1), p.1 < Double(height - 1) else { continue }
                if let mask {
                    rectifiedMask?[y * width + x] = mask.contains(x: (p.0 + 0.5) / Double(width), y: (p.1 + 0.5) / Double(height))
                }
                let ix = Int(p.0), iy = Int(p.1), dx = Float(p.0 - Double(ix)), dy = Float(p.1 - Double(iy))
                let i = iy * width + ix
                rectified[y * width + x] = (Float(pixels[i]) * (1 - dx) + Float(pixels[i + 1]) * dx) * (1 - dy)
                    + (Float(pixels[i + width]) * (1 - dx) + Float(pixels[i + width + 1]) * dx) * dy
            }
        }
        guard let image = VisualFeatureTracking.Image(width: width, height: height, pixels: rectified) else { return nil }
        return Calibrated(image: image, camera: camera, depth: depth,
            opticalToMotion: rotation ?? RGBDWindowOptimizer.Pose.identity.rotation, mask: rectifiedMask)
    }

    private static func opticalToMotion(_ info: [String: Any]) -> [Double]? {
        guard let q = CalibratedDistance.numbers(info["attitude"]), q.count == 4,
              q.allSatisfy({ $0.isFinite }),
              let error = (info["motion_association_error_s"] as? NSNumber)?.doubleValue,
              error.isFinite, abs(error) <= 0.02 else { return nil }
        let vector = SIMD4<Double>(q[0], q[1], q[2], q[3])
        let squared = simd_length_squared(vector)
        guard squared > 1e-6 else { return nil }
        let device = simd_double3x3(simd_quatd(vector: vector / sqrt(squared)))
        let cameraFromDevice = simd_double3x3(columns: (SIMD3(0, -1, 0), SIMD3(-1, 0, 0), SIMD3(0, 0, -1)))
        let r = device * cameraFromDevice.transpose
        return (0..<3).flatMap { row in (0..<3).map { col in r[col][row] } }
    }
}
