import CoreGraphics
import Foundation
import simd

/// Sample the same optical frame as calibrated distance guidance, with integer pixel centres
/// on each grid and tint locations in the native distorted RGB image.
struct SurfaceCoverageDepth {
    static let gridWidth = 80
    static let gridHeight = 60
    static let pairingToleranceS = SurfaceCoveragePolicy.maximumPairingDeltaS

    let samples: [CoverageDepthSample]
    let gridSize: SIMD2<Int>
    let imageSize: SIMD2<Int>

    init?(_ frame: RGBDRecordingWriter.Frame, roi: CGRect?, objectMask: LiveSegmenter.Mask?, nativeResolution: Bool = false) {
        guard let rgbTime = frame.rgbTime, rgbTime.isFinite, let depthTime = frame.depthTime,
              abs(rgbTime - depthTime) <= Self.pairingToleranceS,
              let data = frame.depth, let (w, h) = frame.depthSize,
              (3...4096).contains(w), (3...4096).contains(h), data.count == w * h * 4,
              let ref = CalibratedDistance.numbers(frame.info["K_ref"]), ref.count == 2,
              ref.allSatisfy({ $0.isFinite && $0.rounded() == $0 && (3...16384).contains($0) }),
              let cal = frame.info["depth_cal"] as? [String: Any],
              cal["source"] as? String == "AVCameraCalibrationData",
              (cal["version"] as? NSNumber)?.intValue == 2,
              cal["registered_to_rgb"] as? Bool == true,
              cal["depth_to_rgb_kind"] as? String == "already_registered",
              cal["depth_to_rgb_direction"] as? String == "depth_to_rgb",
              cal["depth_to_rgb_units"] as? String == "m",
              let transform = CalibratedDistance.numbers(cal["depth_to_rgb"]), transform.count == 16,
              transform.enumerated().allSatisfy({ abs($0.element - ($0.offset % 5 == 0 ? 1 : 0)) < 1e-8 }),
              let kd = CalibratedDistance.Intrinsics(cal["depth_intrinsics"], reference: cal["depth_intrinsics_reference"],
                  width: w, height: h, origin: cal["pixel_origin"] as? String),
              let lens = CalibratedDistance.Lens(cal) else { return nil }
        let rgbW = Int(ref[0]), rgbH = Int(ref[1])
        guard abs((Double(w) / Double(h)) / (lens.rw / lens.rh) - 1) < 0.01,
              abs((ref[0] / ref[1]) / (lens.rw / lens.rh) - 1) < 0.01,
              let kr = CalibratedDistance.Intrinsics(frame.info["K"], reference: frame.info["K_ref"],
                  width: rgbW, height: rgbH, origin: frame.info["K_pixel_origin"] as? String) else { return nil }
        if let mask = objectMask {
            guard (1...16384).contains(mask.width), (1...16384).contains(mask.height),
                  mask.values.count == mask.width * mask.height, abs(mask.time - rgbTime) <= 1e-6 else { return nil }
        }

        // Meshing has its own bounded worker and reads every native LiDAR pixel.
        // The cheap tracking/quality path keeps its original sparse grid.
        let cols = min(nativeResolution ? 320 : Self.gridWidth, w - 2)
        let rows = min(nativeResolution ? 240 : Self.gridHeight, h - 2)
        gridSize = SIMD2(cols, rows)
        imageSize = SIMD2(rgbW, rgbH)
        let measuredTarget = (frame.info["roi_depth"] as? [String: Any])?["median_z_m"] as? Double

        samples = data.withUnsafeBytes { raw -> [CoverageDepthSample] in
            var result: [CoverageDepthSample] = []
            result.reserveCapacity(cols * rows)

            func depth(_ x: Int, _ y: Int) -> Float {
                let bits = raw.loadUnaligned(fromByteOffset: (y * w + x) * 4, as: UInt32.self)
                return Float(bitPattern: UInt32(littleEndian: bits))
            }

            func ray(_ x: Int, _ y: Int) -> SIMD2<Double> {
                let p = lens.map(Double(x), Double(y), width: w, height: h, inverse: true)
                return SIMD2((p.0 - kd.cx) / kd.fx, (p.1 - kd.cy) / kd.fy)
            }

            func image(_ ray: SIMD2<Double>) -> SIMD2<Double> {
                let p = lens.map(kr.fx * ray.x + kr.cx, kr.fy * ray.y + kr.cy,
                                 width: rgbW, height: rgbH, inverse: false)
                return SIMD2((p.0 + 0.5) / Double(rgbW), (p.1 + 0.5) / Double(rgbH))
            }

            func point(_ ray: SIMD2<Double>, _ z: Float) -> SIMD3<Float> {
                SIMD3(Float(ray.x) * z, Float(ray.y) * z, z)
            }

            for j in 0..<rows {
                let y = min(h - 2, max(1, (2 * j + 1) * h / (2 * rows)))
                for i in 0..<cols {
                    let x = min(w - 2, max(1, (2 * i + 1) * w / (2 * cols)))
                    let z = depth(x, y)
                    guard z > 0, z <= (objectMask == nil ? SurfaceCoveragePolicy.maxDepthM : 0.6) else { continue }
                    let lz = depth(x - 1, y), rz = depth(x + 1, y)
                    let uz = depth(x, y - 1), dz = depth(x, y + 1)
                    let edge = max(0.01, 0.04 * z)
                    guard lz > 0, rz > 0, uz > 0, dz > 0,
                          abs(lz - z) <= edge, abs(rz - z) <= edge,
                          abs(uz - z) <= edge, abs(dz - z) <= edge else { continue }
                    let centre = ray(x, y), uv = image(centre)
                    guard uv.x >= 0, uv.x < 1, uv.y >= 0, uv.y < 1,
                          abs(centre.x) < 4, abs(centre.y) < 4,
                          objectMask?.contains(x: uv.x, y: uv.y) != false else { continue }
                    let left = ray(x - 1, y), right = ray(x + 1, y)
                    let up = ray(x, y - 1), down = ray(x, y + 1)
                    if let mask = objectMask {
                        guard [left, right, up, down].allSatisfy({ r in
                            let uv = image(r)
                            return mask.contains(x: uv.x, y: uv.y)
                        }) else { continue }
                    }
                    let p = point(centre, z)
                    let n = simd_cross(point(down, dz) - point(up, uz), point(right, rz) - point(left, lz))
                    let squared = simd_length_squared(n)
                    guard squared.isFinite, squared > 1e-18 else { continue }
                    let normal = (simd_dot(p, n) > 0 ? -n : n) / sqrt(squared)
                    let target = objectMask != nil || (roi?.contains(CGPoint(x: uv.x, y: uv.y)) == true
                        && measuredTarget.map { abs(Double(z) - $0) <= max(0.035, 0.2 * $0) } == true)
                    result.append(CoverageDepthSample(point: p, normal: normal,
                        native: SIMD2(Float(uv.x), Float(uv.y)), gridX: i, gridY: j, target: target))
                }
            }
            return result
        }
    }
}
