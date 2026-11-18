import Foundation

/// Portable JSON adapter for comparing the shipped Swift core to the research
/// graph. Inputs/outputs are row-major map-to-camera matrices in metres.
@main
struct PoseGraphReplay {
    private struct ReplayError: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }

    static func main() throws {
        guard CommandLine.arguments.count == 2 else { throw ReplayError("usage: PoseGraphReplay input.json") }
        let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
        guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawPoses = value["poses"] as? [Any], let rawLinks = value["links"] as? [[String: Any]]
        else { throw ReplayError("expected poses and links arrays") }

        func decodePose(_ value: Any) throws -> MetricPoseGraph.Pose {
            let flat: [NSNumber]
            if let rows = value as? [[NSNumber]], rows.count == 4, rows.allSatisfy({ $0.count == 4 }) {
                flat = rows.flatMap { $0 }
            } else if let values = value as? [NSNumber], values.count == 16 { flat = values }
            else { throw ReplayError("expected a flat 16-element or 4x4 row-major pose") }
            let a = flat.map(\.doubleValue)
            guard a.allSatisfy(\.isFinite), abs(a[12]) < 1e-12, abs(a[13]) < 1e-12,
                  abs(a[14]) < 1e-12, abs(a[15] - 1) < 1e-12 else { throw ReplayError("invalid homogeneous pose") }
            let p = MetricPoseGraph.Pose(rotation: [a[0], a[1], a[2], a[4], a[5], a[6], a[8], a[9], a[10]],
                                         translation: SIMD3(a[3], a[7], a[11]))
            guard p.valid else { throw ReplayError("invalid rigid pose") }
            return p
        }
        func index(_ value: Any?) throws -> Int {
            guard let number = value as? NSNumber, number.doubleValue.isFinite,
                  number.doubleValue >= 0, number.doubleValue < 160,
                  number.doubleValue.rounded() == number.doubleValue else { throw ReplayError("invalid camera index") }
            return number.intValue
        }
        let poses = try rawPoses.map(decodePose)
        let links = try rawLinks.map { link -> MetricPoseGraph.Link in
            guard let relative = link["relative"], let sr = link["rotation_sigma"] as? NSNumber,
                  let st = link["translation_sigma"] as? NSNumber else { throw ReplayError("invalid link") }
            var edge = MetricPoseGraph.Link(source: try index(link["source"]), target: try index(link["target"]),
                         relative: try decodePose(relative), rotationSigma: sr.doubleValue, translationSigma: st.doubleValue)
            if let anchor = link["anchor"], !(anchor is NSNull) {
                guard let components = anchor as? [NSNumber], components.count == 3,
                      components.allSatisfy({ $0.doubleValue.isFinite }) else { throw ReplayError("invalid link anchor") }
                edge.anchor = SIMD3(components[0].doubleValue, components[1].doubleValue, components[2].doubleValue)
            }
            return edge
        }
        var config = MetricPoseGraph.Configuration()
        if let iterations = value["iterations"] as? NSNumber {
            guard iterations.doubleValue.rounded() == iterations.doubleValue else { throw ReplayError("invalid iterations") }
            config.iterations = iterations.intValue
        }
        guard let result = MetricPoseGraph.optimize(poses: poses, links: links, configuration: config)
        else { throw ReplayError("invalid or over-budget pose graph") }
        let stats: [String: Any] = ["accepted": result.acceptedSteps > 0,
            "cost_initial": result.initialCost, "cost_final": result.cost,
            "accepted_steps": result.acceptedSteps, "attempted_steps": result.attemptedSteps]
        let output: [String: Any] = ["stats": stats, "poses": result.poses.map { p -> [[Double]] in
            let r = p.rotation, t = p.translation
            return [[r[0], r[1], r[2], t.x], [r[3], r[4], r[5], t.y], [r[6], r[7], r[8], t.z], [0, 0, 0, 1]]
        }]
        print(String(decoding: try JSONSerialization.data(withJSONObject: output, options: .sortedKeys), as: UTF8.self))
    }
}
