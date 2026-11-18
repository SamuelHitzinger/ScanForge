import Foundation

@main enum BriefReplay {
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
            let features = VisualFeatureTracking.detect(image, mask: mask.map { $0 ? 1 : 0 }, maximum: 500, spacing: 4, quality: 0.004)
            var values: [[String: Any]] = []
            for feature in features {
                let p = feature.point
                let x = Int(p.x), y = Int(p.y)
                guard image.contains(p, margin: 18) else { continue }
                var inside = true
                for dy in -3...3 { for dx in -3...3 { if !mask[(y+dy)*size[0]+x+dx] { inside = false } } }
                guard inside, let z = axial(p), let d = VisualFeatureTracking.describe(image, at: p) else { continue }
                let xyz = ObjectPlaneTracking.ray(p, camera: camera) * z
                values.append(["xy": [p.x,p.y], "xyz": [xyz.x,xyz.y,xyz.z], "words": [d.words[0],d.words[1],d.words[2],d.words[3]]])
            }
            let output: [String: Any] = ["id": id, "time": time, "features": values]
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
