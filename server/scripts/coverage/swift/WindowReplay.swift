import Foundation

@main
struct WindowReplay {
    static func main() throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
        let value = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        func numbers(_ value: Any) -> [Double] { (value as! [NSNumber]).map(\.doubleValue) }
        let poses = (value["poses"] as! [[Any]]).map { raw -> RGBDWindowOptimizer.Pose in
            let a = raw.flatMap { numbers($0) }
            return .init(rotation: [a[0], a[1], a[2], a[4], a[5], a[6], a[8], a[9], a[10]],
                         translation: SIMD3(a[3], a[7], a[11]))
        }
        let points = (value["landmarks"] as! [Any]).map { raw -> SIMD3<Double> in
            let a = numbers(raw); return SIMD3(a[0], a[1], a[2])
        }
        let cameras = (value["intrinsics"] as! [[Any]]).map { raw -> RGBDWindowOptimizer.Camera in
            let a = raw.flatMap { numbers($0) }
            return .init(fx: a[0], fy: a[4], cx: a[2], cy: a[5], skew: a[1])
        }
        let cameraIDs = numbers(value["camera_indices"]!), pointIDs = numbers(value["landmark_indices"]!)
        let pixels = value["pixels"] as! [Any], depth = value["depth"] as! [Any]
        let pixelSigma = value["pixel_sigma"] as? [NSNumber]
        let baseline = (value["baseline_prior"] as? [NSNumber]).map {
            RGBDWindowOptimizer.Baseline(first: $0[0].intValue, second: $0[1].intValue, metres: $0[2].doubleValue)
        }
        let observations = cameraIDs.indices.map { i -> RGBDWindowOptimizer.Observation in
            let p = numbers(pixels[i])
            return .init(camera: Int(cameraIDs[i]), landmark: Int(pointIDs[i]), pixel: SIMD2(p[0], p[1]),
                         depth: (depth[i] as? NSNumber)?.doubleValue, pixelSigma: pixelSigma?[i].doubleValue)
        }
        var config = RGBDWindowOptimizer.Configuration()
        config.iterations = (value["iterations"] as! NSNumber).intValue
        guard let result = RGBDWindowOptimizer.optimize(poses: poses, landmarks: points, observations: observations,
            cameras: cameras, baseline: baseline, configuration: config) else { throw NSError(domain: "invalid_window", code: 1) }
        let output: [String: Any] = ["cost_initial": result.initialCost, "cost_final": result.cost,
            "accepted_steps": result.acceptedSteps,
            "poses": result.poses.map { p -> [[Double]] in
                let r = p.rotation, t = p.translation
                return [[r[0], r[1], r[2], t.x], [r[3], r[4], r[5], t.y], [r[6], r[7], r[8], t.z], [0, 0, 0, 1]]
            }, "landmarks": result.landmarks.map { [$0.x, $0.y, $0.z] }]
        print(String(decoding: try JSONSerialization.data(withJSONObject: output, options: .sortedKeys), as: UTF8.self))
    }
}
