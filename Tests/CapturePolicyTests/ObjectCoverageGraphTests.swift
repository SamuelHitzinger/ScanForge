import Foundation
import XCTest

#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class ObjectCoverageGraphTests: XCTestCase {
    typealias Graph = ObjectCoverageGraph
    typealias Pose = Graph.Pose
    typealias V3 = SIMD3<Double>
    private let anchor = V3(0.02, -0.01, 0.35)

    private func pose(_ index: Int) -> Pose {
        let i = Double(index)
        return Pose.identity.updated([0.01 * sin(i), -0.02 * cos(i), i * 0.003,
                                      0.004 * i, 0.002 * sin(i), 0.001 * cos(i)][...])
    }
    private func assertEqual(_ a: Pose, _ b: Pose, accuracy: Double = 0,
                             file: StaticString = #filePath, line: UInt = #line) {
        for i in 0..<9 { XCTAssertEqual(a.rotation[i], b.rotation[i], accuracy: accuracy, file: file, line: line) }
        for i in 0..<3 { XCTAssertEqual(a.translation[i], b.translation[i], accuracy: accuracy, file: file, line: line) }
    }

    func testNoLoopIsBitwiseRawAndSnapshotsAreCausal() throws {
        var graph = Graph()
        var prefix: Graph.Snapshot?
        for i in 0..<20 {
            let result = try XCTUnwrap(graph.append(time: Double(i) * 0.4, rawPose: pose(i), anchor: anchor))
            XCTAssertEqual(result.revision, 0)
            XCTAssertEqual(result.acceptedLoops, 0)
            XCTAssertEqual(result.rejectedLoops, 0)
            XCTAssertEqual(result.edgeCount, i)
            assertEqual(result.refined[i], pose(i))
            if i == 5 { prefix = result }
        }
        let saved = try XCTUnwrap(prefix)
        XCTAssertEqual(saved.keyframeCount, 6)
        for i in 0..<6 { assertEqual(saved.refined[i], graph.snapshot.refined[i]) }
        let arbitrary = pose(22)
        assertEqual(try XCTUnwrap(saved.correctedPose(at: 99, rawPose: arbitrary)), arbitrary)
        XCTAssertNil(saved.correctedPose(at: .nan, rawPose: arbitrary))
        XCTAssertNil(Graph().snapshot.correctedPose(at: 0, rawPose: .identity))
    }

    func testVerifiedLoopCorrectsCoverageGaugeWithoutChangingRawTrackingPoses() throws {
        var graph = Graph()
        let count = 28
        var input: [Pose] = []
        var before: Graph.Snapshot?
        for i in 0..<count {
            let phase = Double(i) * 2 * .pi / Double(count - 1)
            let f = Double(i) / Double(count - 1)
            let p = Pose.identity.updated([0, 0, 0.04 * f,
                                           0.12 * sin(phase) + 0.035 * f,
                                           0.1 * (1 - cos(phase)) - 0.01 * f, 0][...])
            input.append(p)
            let loop: Graph.VerifiedLoop? = i == count - 1 ? .init(sourceTime: 0, relative: .identity, anchor: anchor) : nil
            let result = try XCTUnwrap(graph.append(time: Double(i) * 0.4, rawPose: p, anchor: anchor, verifiedLoop: loop))
            if i == count - 2 { before = result }
        }
        let result = graph.snapshot
        XCTAssertEqual(result.acceptedLoops, 1)
        XCTAssertEqual(result.rejectedLoops, 0)
        XCTAssertEqual(result.revision, 1)
        XCTAssertEqual(result.edgeCount, count)
        XCTAssertEqual(before?.revision, 0)
        assertEqual(result.refined[0], input[0])
        for i in input.indices { assertEqual(result.raw[i], input[i]) }
        let corrected = try XCTUnwrap(result.correctedPose(at: result.times.last!, rawPose: input.last!))
        assertEqual(corrected, result.refined.last!, accuracy: 1e-12)
        let projected = corrected.transform(anchor)
        XCTAssertLessThan(sqrt(pow(projected.x - anchor.x, 2) + pow(projected.y - anchor.y, 2) + pow(projected.z - anchor.z, 2)), 0.003)
        // New raw poses inherit the most recent right correction without
        // rerunning the graph or changing its accepted correction revision.
        let latestRaw = pose(30)
        let expected = MetricPoseGraph.compose(latestRaw,
            MetricPoseGraph.compose(MetricPoseGraph.inverse(input.last!), result.refined.last!))
        let extended = try XCTUnwrap(graph.append(time: result.times.last! + 0.4, rawPose: latestRaw, anchor: anchor))
        XCTAssertEqual(extended.revision, 1)
        assertEqual(extended.refined.last!, expected, accuracy: 1e-12)
    }

    func testRejectedLoopRollsBackRefinementAndEdgeButKeepsOdometryNode() throws {
        var graph = Graph()
        _ = graph.append(time: 0, rawPose: .identity, anchor: anchor)
        var badRelative = Pose.identity; badRelative.translation = V3(0.5, 0, 0)
        let contradictory = Graph.VerifiedLoop(sourceTime: 0, relative: badRelative, anchor: anchor)
        let result = try XCTUnwrap(graph.append(time: 0.4, rawPose: .identity, anchor: anchor, verifiedLoop: contradictory))
        XCTAssertEqual(result.keyframeCount, 2)
        XCTAssertEqual(result.edgeCount, 1)
        XCTAssertEqual(result.acceptedLoops, 0)
        XCTAssertEqual(result.rejectedLoops, 1)
        XCTAssertEqual(result.revision, 0)
        assertEqual(result.refined[0], .identity)
        assertEqual(result.refined[1], .identity)
        let missingTime = Graph.VerifiedLoop(sourceTime: 0.40000001, relative: .identity, anchor: anchor)
        let next = try XCTUnwrap(graph.append(time: 0.8, rawPose: pose(2), anchor: anchor, verifiedLoop: missingTime))
        XCTAssertEqual(next.keyframeCount, 3)
        XCTAssertEqual(next.edgeCount, 2)
        XCTAssertEqual(next.rejectedLoops, 2)
        assertEqual(next.refined[2], pose(2))
        let future = Graph.VerifiedLoop(sourceTime: 1.2, relative: .identity, anchor: anchor)
        let selfLoop = try XCTUnwrap(graph.append(time: 1.2, rawPose: pose(3), anchor: anchor, verifiedLoop: future))
        XCTAssertEqual(selfLoop.rejectedLoops, 3)
        XCTAssertEqual(selfLoop.edgeCount, 3)
    }

    func testInvalidNodesDoNotMutateAndHistoryHasAnExplicitBudget() throws {
        var graph = Graph()
        XCTAssertNil(graph.append(time: .nan, rawPose: .identity, anchor: anchor))
        XCTAssertNil(graph.append(time: 0, rawPose: .identity, anchor: V3(0, 0, 0.05)))
        XCTAssertNil(graph.append(time: 0, rawPose: .identity, anchor: V3(1, 0, 0.3)))
        var invalid = Pose.identity; invalid.translation.y = .infinity
        XCTAssertNil(graph.append(time: 0, rawPose: invalid, anchor: anchor))
        XCTAssertEqual(graph.snapshot.keyframeCount, 0)
        _ = graph.append(time: 0, rawPose: .identity, anchor: anchor)
        XCTAssertNil(graph.append(time: 0, rawPose: .identity, anchor: anchor))
        XCTAssertNil(graph.append(time: -1, rawPose: .identity, anchor: anchor))
        XCTAssertEqual(graph.snapshot.keyframeCount, 1)
        for i in 1..<160 { XCTAssertNotNil(graph.append(time: Double(i) * 0.4, rawPose: pose(i), anchor: anchor)) }
        XCTAssertNil(graph.append(time: 64, rawPose: pose(160), anchor: anchor))
        XCTAssertEqual(graph.snapshot.keyframeCount, 160)
        XCTAssertEqual(graph.snapshot.edgeCount, 159)
    }

    func testInvalidLoopEvidenceIsCountedAndNeverStored() throws {
        var graph = Graph()
        _ = graph.append(time: 0, rawPose: .identity, anchor: anchor)
        let loops: [Graph.VerifiedLoop] = [
            .init(sourceTime: 0, relative: .identity, anchor: V3(.nan, 0, 0.3)),
            .init(sourceTime: .nan, relative: .identity, anchor: anchor),
            .init(sourceTime: 0, relative: .init(rotation: [1], translation: .zero), anchor: anchor)
        ]
        for (i, loop) in loops.enumerated() {
            let result = try XCTUnwrap(graph.append(time: Double(i + 1) * 0.4, rawPose: pose(i), anchor: anchor, verifiedLoop: loop))
            XCTAssertEqual(result.rejectedLoops, i + 1)
            XCTAssertEqual(result.edgeCount, i + 1)
            XCTAssertEqual(result.revision, 0)
        }
    }
}
