import Foundation

/// Serial-owner history for object coverage. Local tracking and its BA gauge
/// remain separate: this graph only supplies corrections for coverage frames.
struct ObjectCoverageGraph {
    typealias Pose = MetricPoseGraph.Pose
    typealias V3 = SIMD3<Double>

    /// The caller must geometrically verify the revisit before constructing
    /// this event. Graph cost decrease alone does not verify a correspondence.
    struct VerifiedLoop {
        let sourceTime: Double
        let relative: Pose // source camera -> the new target camera
        let anchor: V3 // matched patch centroid in the source camera
    }

    struct Snapshot {
        let times: [Double]
        let raw: [Pose]
        let refined: [Pose]
        let revision: Int
        let acceptedLoops: Int
        let rejectedLoops: Int
        let edgeCount: Int
        var keyframeCount: Int { times.count }

        func correctedPose(at time: Double, rawPose: Pose) -> Pose? {
            if revision == 0 { return time.isFinite && !times.isEmpty && rawPose.valid ? rawPose : nil }
            return MetricPoseGraph.correctedPose(at: time, times: times, raw: raw, refined: refined, pose: rawPose)
        }
    }

    private var times: [Double] = []
    private var raw: [Pose] = []
    private var refined: [Pose] = []
    private var anchors: [V3] = []
    private var links: [MetricPoseGraph.Link] = []
    private var revision = 0
    private var acceptedLoops = 0
    private var rejectedLoops = 0

    var snapshot: Snapshot {
        Snapshot(times: times, raw: raw, refined: refined, revision: revision,
                 acceptedLoops: acceptedLoops, rejectedLoops: rejectedLoops, edgeCount: links.count)
    }

    /// Add a chronological keyframe and optionally its verified revisit. Invalid
    /// keyframes return nil without mutation. An invalid or rejected loop keeps
    /// the new odometry node but rolls back the loop and any proposed refinement.
    /// `anchor` is the measured centroid in this new camera; the next odometry
    /// edge uses it as its source anchor, never a centroid inferred from drift.
    @discardableResult
    mutating func append(time: Double, rawPose: Pose, anchor: V3,
                         verifiedLoop: VerifiedLoop? = nil) -> Snapshot? {
        guard time.isFinite, rawPose.valid, Self.validAnchor(anchor), times.count < 160,
              times.last.map({ time > $0 }) ?? true, links.count < 500 else { return nil }
        let target = times.count
        if let previous = raw.last {
            let relative = MetricPoseGraph.compose(rawPose, MetricPoseGraph.inverse(previous))
            guard relative.valid else { return nil }
            links.append(.init(source: target - 1, target: target, relative: relative,
                               rotationSigma: 0.05, translationSigma: 0.006, anchor: anchors[target - 1]))
            let correction = MetricPoseGraph.compose(MetricPoseGraph.inverse(previous), refined[target - 1])
            let propagated = revision == 0 ? rawPose : MetricPoseGraph.compose(rawPose, correction)
            // Compute before mutation so even extreme but nominally finite
            // transforms cannot leave a partially appended node.
            guard propagated.valid else { links.removeLast(); return nil }
            refined.append(propagated)
        } else { refined.append(rawPose) }
        times.append(time); raw.append(rawPose); anchors.append(anchor)

        guard let loop = verifiedLoop else { return snapshot }
        guard loop.sourceTime.isFinite, let source = times.firstIndex(of: loop.sourceTime), source < target,
              loop.relative.valid, Self.validAnchor(loop.anchor), links.count < 500 else {
            rejectedLoops = Self.incremented(rejectedLoops); return snapshot
        }
        let candidate = MetricPoseGraph.Link(source: source, target: target, relative: loop.relative,
                                             rotationSigma: 0.025, translationSigma: 0.006, anchor: loop.anchor)
        let proposedLinks = links + [candidate]
        guard let fit = MetricPoseGraph.optimize(poses: refined, links: proposedLinks), fit.acceptedSteps > 0,
              fit.cost.isFinite, fit.cost < fit.initialCost,
              Self.loopAgrees(candidate, poses: fit.poses) else {
            rejectedLoops = Self.incremented(rejectedLoops); return snapshot
        }
        links = proposedLinks; refined = fit.poses
        revision = Self.incremented(revision); acceptedLoops = Self.incremented(acceptedLoops)
        return snapshot
    }

    private static func incremented(_ value: Int) -> Int { value == Int.max ? value : value + 1 }

    private static func validAnchor(_ p: V3) -> Bool {
        p.x.isFinite && p.y.isFinite && p.z.isFinite && (0.1...0.6).contains(p.z)
            && p.x*p.x + p.y*p.y + p.z*p.z <= 0.8 * 0.8
    }

    private static func loopAgrees(_ link: MetricPoseGraph.Link, poses: [Pose]) -> Bool {
        let prediction = MetricPoseGraph.compose(poses[link.target], MetricPoseGraph.inverse(poses[link.source]))
        guard prediction.valid, let anchor = link.anchor else { return false }
        let error = prediction.transform(anchor) - link.relative.transform(anchor)
        guard error.x*error.x + error.y*error.y + error.z*error.z <= 0.015 * 0.015 else { return false }
        let rotationError = MetricPoseGraph.compose(MetricPoseGraph.inverse(link.relative), prediction).rotation
        let cosine = min(1, max(-1, (rotationError[0] + rotationError[4] + rotationError[8] - 1) / 2))
        return acos(cosine) <= 5 * .pi / 180
    }
}
