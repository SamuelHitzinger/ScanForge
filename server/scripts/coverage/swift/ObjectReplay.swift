import Foundation

@main enum ObjectReplay {
    typealias Camera = ObjectVisualTracker.Camera
    typealias Pixel = ObjectVisualTracker.Pixel

    static func main() throws {
        let arguments = CommandLine.arguments
        guard (5...6).contains(arguments.count), let limit = Int(arguments[2]), limit >= 0,
              let step = Int(arguments[3]), step >= 1, let pairedOnly = Bool(arguments[4])
        else { throw CocoaError(.fileReadCorruptFile) }
        let directory = URL(fileURLWithPath: arguments[1])
        let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("frames.json")))
        guard let metadata = metadata as? [String: Any], let frames = metadata["frames"] as? [[String: Any]],
              let size = metadata["size"] as? [Int], size.count == 2, size.allSatisfy({ (32...640).contains($0) }),
              let camera = intrinsics(metadata["K_rgb"]) else { throw CocoaError(.fileReadCorruptFile) }
        let raw = try Data(contentsOf: directory.appendingPathComponent("sensor.bin"), options: .mappedIfSafe)
        let count = size[0] * size[1]
        var config = ObjectVisualTracker.Configuration()
        if arguments.count == 6 {
            let raw = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: arguments[5]))) as! [String: Double]
            if let value = raw["depth_sigma_m"] { config.depthSigmaM = value }
            if let value = raw["maturity_angle_deg"] { config.maturityAngleDegrees = value }
            if let value = raw["keyframe_period_s"] { config.keyframePeriodS = value }
            if let value = raw["patch_age_s"] { config.maximumPatchAgeS = value }
        }
        let tracker = ObjectVisualTracker(configuration: config)
        for i in stride(from: 0, to: limit == 0 ? frames.count : min(limit, frames.count), by: step) {
            let row = frames[i]
            if pairedOnly && row["depth_size"] == nil { continue }
            guard let id = row["id"] as? Int, let time = row["time"] as? Double,
                  let offset = row["offset"] as? Int, offset >= 0, offset <= raw.count - 2 * count,
                  let image = VisualFeatureTracking.Image(width: size[0], height: size[1],
                      pixels: raw[offset..<(offset + count)].map(Float.init)) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let mask = raw[(offset + count)..<(offset + 2 * count)].map { $0 != 0 }
            var axial: (Pixel) -> Double? = { _ in nil }
            if let depthSize = row["depth_size"] as? [Int] {
                guard depthSize.count == 2, depthSize.allSatisfy({ (2...4096).contains($0) }),
                      let depthCamera = intrinsics(row["K_depth"]) else { throw CocoaError(.fileReadCorruptFile) }
                let start = offset + 2 * count
                let length = 4 * depthSize[0] * depthSize[1]
                guard start <= raw.count - length else { throw CocoaError(.fileReadCorruptFile) }
                let depth = raw.subdata(in: start..<(start + length))
                axial = { pixel in sampleDepth(depth, size: depthSize, pixel: pixel, rgb: camera, camera: depthCamera) }
            }
            let frame = ObjectVisualTracker.Frame(time: time, image: image, depthAt: axial, mask: mask, camera: camera)
            let started = ProcessInfo.processInfo.systemUptime
            let estimate = tracker.process(frame)
            var output: [String: Any] = ["id": id, "time": time,
                "tracking_ms": 1000 * (ProcessInfo.processInfo.systemUptime - started)]
            output["tracker_events"] = tracker.events
            if let estimate {
                let r = estimate.objectToCamera.rotation, t = estimate.objectToCamera.translation
                output["T_CO"] = [r[0], r[1], r[2], t.x, r[3], r[4], r[5], t.y, r[6], r[7], r[8], t.z, 0, 0, 0, 1]
                output["feature_inliers"] = estimate.featureInliers
                output["feature_candidates"] = estimate.featureCandidates
                output["pixel_median"] = estimate.medianPixelResidual
                output["depth_observations"] = estimate.depthObservations
                output["patch_inliers"] = estimate.directPatchInliers
                output["initialized"] = estimate.initialized
            }
            let json = try JSONSerialization.data(withJSONObject: output, options: [.sortedKeys])
            print(String(decoding: json, as: UTF8.self))
        }
    }

    private static func intrinsics(_ raw: Any?) -> Camera? {
        guard let k = raw as? [Double], k.count == 9 else { return nil }
        let camera = Camera(fx: k[0], fy: k[4], cx: k[2], cy: k[5], skew: k[1])
        return camera.valid ? camera : nil
    }

    private static func sampleDepth(_ depth: Data, size: [Int], pixel: Pixel, rgb: Camera, camera: Camera) -> Double? {
        let ray = ObjectPlaneTracking.ray(pixel, camera: rgb)
        guard let p = ObjectPlaneTracking.project(ray, camera: camera),
              p.x >= 0, p.y >= 0, p.x < Double(size[0] - 1), p.y < Double(size[1] - 1) else { return nil }
        let x = Int(p.x), y = Int(p.y), dx = p.x - Double(x), dy = p.y - Double(y)
        let i = y * size[0] + x
        return depth.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) -> Double? in
            func get(_ index: Int) -> Double {
                let bits = bytes.loadUnaligned(fromByteOffset: index * 4, as: UInt32.self)
                return Double(Float(bitPattern: UInt32(littleEndian: bits)))
            }
            let a = get(i), b = get(i + 1), c = get(i + size[0]), d = get(i + size[0] + 1)
            guard [a, b, c, d].allSatisfy({ $0 > 0.10 && $0 < 0.60 }),
                  max(a, b, c, d) - min(a, b, c, d) <= 0.012 else { return nil }
            return 1 / ((1 - dx) * (1 - dy) / a + dx * (1 - dy) / b + (1 - dx) * dy / c + dx * dy / d)
        }
    }
}
