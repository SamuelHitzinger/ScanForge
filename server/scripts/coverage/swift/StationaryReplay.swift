import Foundation

@main enum StationaryReplay {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 4, let limit = Int(args[2]), limit >= 0, let step = Int(args[3]), step >= 1
        else { throw CocoaError(.fileReadCorruptFile) }
        let root = URL(fileURLWithPath: args[1])
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("frames.json")))
        guard let meta = meta as? [String: Any], let frames = meta["frames"] as? [[String: Any]],
              let size = meta["size"] as? [Int], size.count == 2, (8...640).contains(size[0]), (8...480).contains(size[1]) else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let raw = try Data(contentsOf: root.appendingPathComponent("sensor.bin"), options: .mappedIfSafe)
        var tracker = StationaryVisualTracker()
        for index in stride(from: 0, to: limit == 0 ? frames.count : min(limit, frames.count), by: step) {
            let row = frames[index]
            guard let id = row["id"] as? Int, let stamp = row["time"] as? Double, let offset = row["raw_offset"] as? Int,
                  let shape = row["depth_size"] as? [Int], shape.count == 2, shape.allSatisfy({ (2...4096).contains($0) }),
                  let rgb = intrinsics(row["K_rgb"]), let dk = intrinsics(row["K_depth"]), let optics = row["gyro_R"] as? [[Double]],
                  let lens = row["lens"] as? [String: Any] else { throw CocoaError(.fileReadCorruptFile) }
            let grayCount = size[0]*size[1], depthCount = shape[0]*shape[1]*4
            guard offset >= 0, offset <= raw.count-grayCount-depthCount else { throw CocoaError(.fileReadCorruptFile) }
            let data = raw.subdata(in: (offset+grayCount)..<(offset+grayCount+depthCount))
            let lensModel = CalibratedDistance.Lens(["intrinsics_reference": lens["reference"] as Any,
                "distortion_center": lens["center"] as Any, "pixel_origin": lens["pixel_origin"] as Any,
                "distortion_lut": lens["values"] as Any, "rectified": lens["state"] as? String == "already_rectified"])
            guard let depth = StationaryImageDepth(width: shape[0], height: shape[1], packedDepth: data,
                rgb: rgb, depth: dk, lens: lensModel), lensModel != nil || lens["state"] as? String == "already_rectified",
                let image = VisualFeatureTracking.Image(width: size[0], height: size[1], pixels: raw[offset..<(offset+grayCount)].map(Float.init))
            else { throw CocoaError(.fileReadCorruptFile) }
            let hasDepth = depth.hasCoverageDepth
            let start = ProcessInfo.processInfo.systemUptime
            let result = tracker.process(time: stamp, image: image, camera: rgb, opticalToMotion: optics.flatMap { $0 },
                hasCoverageDepth: hasDepth, depthAt: depth.axial(at:))
            let elapsed = (ProcessInfo.processInfo.systemUptime-start)*1000
            var out: [String: Any] = ["id": id, "time": stamp, "geometry_available": hasDepth,
                                      "mode": result?.mode.rawValue ?? "withheld", "host_tracking_ms": elapsed]
            if let result {
                let R = result.pose.rotation, t = result.pose.translation
                out["T_cam_map"] = [R[0], R[1], R[2], t.x, R[3], R[4], R[5], t.y, R[6], R[7], R[8], t.z, 0, 0, 0, 1]
                out["inliers"] = result.inliers
                out["reprojection_px"] = result.reprojectionPX
                out["depth_residual_m"] = result.depthResidualM
                out["revisited_time"] = result.revisitedTime
            }
            let json = try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys])
            print(String(decoding: json, as: UTF8.self))
        }
    }

    private static func intrinsics(_ raw: Any?) -> StationaryVisualTracker.Camera? {
        guard let k = raw as? [[Double]], k.count == 3, k.allSatisfy({ $0.count == 3 }) else { return nil }
        return .init(fx: k[0][0], fy: k[1][1], cx: k[0][2], cy: k[1][2])
    }
}
