import Foundation

/// Actual online graph manager, fed only past measurements. Final mesh poses
/// are exported separately from poses available when each frame was emitted.
@main enum ObjectGraphReplay {
    typealias Pose = RGBDWindowOptimizer.Pose
    static func pose(_ input: Any?) throws -> Pose {
        let flat: [Double]
        if let m = input as? [[Double]] { flat = m.flatMap { $0 } }
        else if let m = input as? [Double] { flat = m }
        else { throw CocoaError(.fileReadCorruptFile) }
        guard flat.count == 16, flat.allSatisfy(\.isFinite), abs(flat[12])+abs(flat[13])+abs(flat[14])+abs(flat[15]-1) < 1e-9 else { throw CocoaError(.fileReadCorruptFile) }
        let p = Pose(rotation: [flat[0],flat[1],flat[2],flat[4],flat[5],flat[6],flat[8],flat[9],flat[10]],
            translation: SIMD3(flat[3],flat[7],flat[11]))
        guard p.valid else { throw CocoaError(.fileReadCorruptFile) }
        return p
    }
    static func matrix(_ p: Pose) -> [Double] {
        let r = p.rotation, t = p.translation
        return [r[0],r[1],r[2],t.x,r[3],r[4],r[5],t.y,r[6],r[7],r[8],t.z,0,0,0,1]
    }
    static func point(_ value: Any?) throws -> SIMD3<Double> {
        guard let a = value as? [Double], a.count == 3, a.allSatisfy(\.isFinite) else { throw CocoaError(.fileReadCorruptFile) }
        return SIMD3(a[0],a[1],a[2])
    }
    static func main() throws {
        guard CommandLine.arguments.count == 3,
              let rows = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))) as? [[String: Any]] else { throw CocoaError(.fileReadCorruptFile) }
        var graph = ObjectCoverageGraph()
        var emitted: [[String: Any]] = [], events: [[String: Any]] = []
        var raws: [Pose] = [], times: [Double] = []
        for row in rows {
            guard let id = row["id"] as? Int, let time = row["time"] as? Double else { throw CocoaError(.fileReadCorruptFile) }
            let raw = try pose(row["T_CO"])
            raws.append(raw); times.append(time)
            if let centroid = row["centroid"] {
                var loop: ObjectCoverageGraph.VerifiedLoop?
                if let l = row["loop"] as? [String: Any], let sourceTime = l["source_time"] as? Double {
                    loop = try .init(sourceTime: sourceTime, relative: pose(l["T_BA"]), anchor: point(l["source_centroid"]))
                }
                let began = ProcessInfo.processInfo.systemUptime
                guard let result = try graph.append(time: time, rawPose: raw, anchor: point(centroid), verifiedLoop: loop) else { throw CocoaError(.fileReadCorruptFile) }
                events.append(["id": id, "time": time, "revision": result.revision,
                    "accepted_loops": result.acceptedLoops, "rejected_loops": result.rejectedLoops,
                    "processing_ms": (ProcessInfo.processInfo.systemUptime-began)*1000])
            }
            let corrected = graph.snapshot.correctedPose(at: time, rawPose: raw) ?? raw
            emitted.append(["id": id, "time": time, "online_T_CO": matrix(corrected)])
        }
        for i in emitted.indices {
            emitted[i]["graph_final_T_CO"] = matrix(graph.snapshot.correctedPose(at: times[i], rawPose: raws[i]) ?? raws[i])
        }
        let result: [String: Any] = ["frames": emitted, "events": events,
            "accepted_loops": graph.snapshot.acceptedLoops, "rejected_loops": graph.snapshot.rejectedLoops]
        try JSONSerialization.data(withJSONObject: result, options: .sortedKeys).write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
    }
}
