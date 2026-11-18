import Foundation

/// Replays raw-derived, rectified depth using saved *causal* Swift tracking poses.
/// Does not read reference poses or claim missing focus/motion quality is good.
@main enum SurfaceMeshReplay {
    static func main() throws {
        let args = CommandLine.arguments
        guard (7...8).contains(args.count), let duration = Double(args[4]), let voxel = Float(args[5]),
              let width = Int(args[6]), width >= 16, width <= 320 else { throw CocoaError(.fileReadCorruptFile) }
        let directory = URL(fileURLWithPath: args[1])
        let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("frames.json"))) as! [String: Any]
        let frames = metadata["frames"] as! [[String: Any]], size = metadata["size"] as! [Int]
        let raw = try Data(contentsOf: directory.appendingPathComponent("sensor.bin"), options: .mappedIfSafe)
        let rows = try String(contentsOfFile: args[2], encoding: .utf8).components(separatedBy: .newlines).filter { !$0.isEmpty }.map {
            try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any]
        }
        var poses: [Int: RGBDWindowOptimizer.Pose] = [:]
        for row in rows {
            guard let m = row["T_CO"] as? [Double], m.count == 16 else { continue }
            poses[row["id"] as! Int] = .init(rotation: [m[0],m[1],m[2],m[4],m[5],m[6],m[8],m[9],m[10]],
                translation: SIMD3(m[3],m[7],m[11]))
        }
        var config = SurfaceMeshFusion.Configuration(); config.voxelM = voxel
        let fusion = SurfaceMeshFusion(configuration: config)
        let start = frames[0]["time"] as! Double
        var previous = -Double.infinity
        var elapsed: [Double] = [], validSamples = 0
        let align = args.count == 8 && args[7] == "align"
        var previousVisual: RGBDWindowOptimizer.Pose?, previousMesh: RGBDWindowOptimizer.Pose?
        var aligned = 0
        var meshPoses: [[String: Any]] = []
        for frame in frames {
            let time = frame["time"] as! Double
            if time - start > duration { break }
            guard time - previous >= 0.33,
                  let dimensions = frame["depth_size"] as? [Int], let k = frame["K_depth"] as? [Double],
                  let pose = poses[frame["id"] as! Int] else { continue }
            previous = time
            let began = ProcessInfo.processInfo.systemUptime
            let visualCameraToMap = ObjectPlaneTracking.inverse(pose)
            var cameraToMap = visualCameraToMap
            let w = dimensions[0], h = dimensions[1], cols = min(width, w-2), rows = min(width*3/4,h-2)
            let offset = (frame["offset"] as! Int) + 2*size[0]*size[1]
            var samples: [SurfaceMeshFusion.Sample] = []
            raw.withUnsafeBytes { bytes in
                func depth(_ x: Int, _ y: Int) -> Double {
                    Double(Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset+4*(y*w+x), as: UInt32.self))))
                }
                func point(_ x: Int, _ y: Int) -> SIMD3<Double> {
                    let z = depth(x,y)
                    return SIMD3((Double(x)-k[2])*z/k[0], (Double(y)-k[5])*z/k[4], z)
                }
                for j in 0..<rows { for i in 0..<cols {
                    let x = min(w-2,max(1,(2*i+1)*w/(2*cols))), y = min(h-2,max(1,(2*j+1)*h/(2*rows)))
                    let p = point(x,y), left = point(x-1,y), right = point(x+1,y), up = point(x,y-1), down = point(x,y+1)
                    let neighbours = [left,right,up,down]
                    guard p.z > 0.1, p.z <= 0.6,
                          neighbours.allSatisfy({ $0.z > 0 && abs($0.z-p.z) <= max(0.01, 0.04*p.z) }) else { continue }
                    var n = ObjectPlaneTracking.cross(down-up,right-left)
                    let length = ObjectPlaneTracking.length(n)
                    guard length.isFinite, length > 1e-9 else { continue }
                    n /= length
                    if ObjectPlaneTracking.dot(p,n) > 0 { n = -n }
                    samples.append(.init(point: SIMD3(Float(p.x),Float(p.y),Float(p.z)),
                        normal: SIMD3(Float(n.x),Float(n.y),Float(n.z)), qualified: false))
                } }
            }
            if align {
                if let previousVisual, let previousMesh {
                    cameraToMap = ObjectPlaneTracking.compose(previousMesh,
                        ObjectPlaneTracking.compose(ObjectPlaneTracking.inverse(previousVisual), visualCameraToMap))
                }
                if let corrected = fusion.align(samples, cameraToMap: cameraToMap) {
                    cameraToMap = corrected.cameraToMap; aligned += 1
                }
            }
            previousVisual = visualCameraToMap; previousMesh = cameraToMap
            let t = cameraToMap.translation
            let mapped = samples.map { sample -> SurfaceMeshFusion.Sample in
                let p = SIMD3(Double(sample.point.x),Double(sample.point.y),Double(sample.point.z))
                let n = SIMD3(Double(sample.normal.x),Double(sample.normal.y),Double(sample.normal.z))
                let q = cameraToMap.transform(p), normal = cameraToMap.transform(n)-t
                return .init(point: SIMD3(Float(q.x),Float(q.y),Float(q.z)),
                    normal: SIMD3(Float(normal.x),Float(normal.y),Float(normal.z)), qualified: false)
            }
            fusion.integrate(mapped, camera: SIMD3(Float(t.x),Float(t.y),Float(t.z)), time: time)
            let refined = ObjectPlaneTracking.inverse(cameraToMap), r = refined.rotation, c = refined.translation
            meshPoses.append(["id":frame["id"]!,"time":time,"T_CO":[r[0],r[1],r[2],c.x,r[3],r[4],r[5],c.y,r[6],r[7],r[8],c.z,0,0,0,1]])
            validSamples += samples.count
            elapsed.append((ProcessInfo.processInfo.systemUptime-began)*1000)
        }
        let began = ProcessInfo.processInfo.systemUptime
        let mesh = fusion.mesh()
        let extraction = (ProcessInfo.processInfo.systemUptime-began)*1000
        let result: [String: Any] = ["vertices": mesh.vertices.map { [$0.x,$0.y,$0.z] },
            "normals": mesh.normals.map { [$0.x,$0.y,$0.z] }, "indices": mesh.indices,
            "states": mesh.states.map(\.rawValue), "mesh_poses": meshPoses, "metadata": [
                "source": args[1], "pose_source": args[2], "duration_s": duration,
                "voxel_m": voxel, "sampling_width": width, "depth_frames": fusion.frames,
                "samples": validSamples, "vertices": mesh.vertices.count, "triangles": mesh.triangleCount,
                "voxels": fusion.voxelCount, "capacity_omissions": fusion.capacityOmissions,
                "integration_ms_p50": elapsed.isEmpty ? 0 : elapsed.sorted()[elapsed.count/2], "extraction_ms": extraction,
                "quality": "unknown_not_replayed", "timings": "CPU_host_not_iPhone", "alignment": align, "aligned_frames": aligned,
                "input_scope": metadata["input_scope"] ?? "unknown",
                "mask_source": metadata["mask_source"] ?? "unknown"]]
        let data = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
        try data.write(to: URL(fileURLWithPath: args[3]), options: .atomic)
        let report = try JSONSerialization.data(withJSONObject: result["metadata"]!, options: [.sortedKeys])
        print(String(decoding: report, as: UTF8.self))
    }
}
