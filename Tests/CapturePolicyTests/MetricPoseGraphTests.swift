import Foundation
import XCTest

#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class MetricPoseGraphTests: XCTestCase {
    typealias Graph = MetricPoseGraph
    typealias Pose = Graph.Pose
    typealias V3 = SIMD3<Double>

    private func pose(_ centre: V3, rotation: V3 = .zero) -> Pose {
        let r = Pose.identity.updated([rotation.x, rotation.y, rotation.z, 0, 0, 0][...])
        return Pose(rotation: r.rotation, translation: -r.rotate(centre))
    }
    private func centre(_ p: Pose) -> V3 { Graph.inverse(p).translation }
    private func length(_ p: V3) -> Double { sqrt(p.x*p.x + p.y*p.y + p.z*p.z) }
    private func link(_ source: Int, _ target: Int, _ poses: [Pose], rotation: Double = 0.01,
                      translation: Double = 0.005) -> Graph.Link {
        .init(source: source, target: target,
              relative: Graph.compose(poses[target], Graph.inverse(poses[source])),
              rotationSigma: rotation, translationSigma: translation)
    }
    private func assertPose(_ actual: Pose, _ expected: Pose, accuracy: Double = 1e-7,
                            file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertTrue(actual.valid, file: file, line: line)
        for i in 0..<9 { XCTAssertEqual(actual.rotation[i], expected.rotation[i], accuracy: accuracy, file: file, line: line) }
        for i in 0..<3 { XCTAssertEqual(actual.translation[i], expected.translation[i], accuracy: accuracy, file: file, line: line) }
    }

    func testClosedTrajectorySpreadsMetricLoopCorrectionAndKeepsGaugeExactly() throws {
        let count = 28
        let truth = (0..<count).map { i -> Pose in
            let phase = Double(i) * 2 * .pi / Double(count - 1)
            return pose(V3(0.16 * sin(phase), 0.13 * (1 - cos(phase)), 0.02 * sin(2 * phase)),
                        rotation: V3(0.08 * sin(phase), 0.12 * sin(phase), 0.1 * sin(2 * phase)))
        }
        let raw = truth.enumerated().map { i, p -> Pose in
            let f = Double(i) / Double(count - 1)
            let drift = Pose.identity.updated([0.015 * f, -0.01 * f, 0.06 * f, 0, 0, 0][...])
            let rotation = Graph.compose(drift, p)
            return Pose(rotation: rotation.rotation, translation: -rotation.rotate(centre(p) + V3(0.04, -0.02, 0.01) * f))
        }
        var links = (1..<count).map { link($0 - 1, $0, raw) }
        links.append(link(0, count - 1, truth, rotation: 0.002, translation: 0.001))
        let result = try XCTUnwrap(Graph.optimize(poses: raw, links: links))
        XCTAssertGreaterThan(result.acceptedSteps, 0)
        XCTAssertLessThan(result.cost, result.initialCost * 0.05)
        XCTAssertLessThan(length(centre(result.poses.last!) - centre(truth.last!)), 0.001)
        let before = zip(raw, truth).reduce(0.0) { $0 + length(centre($1.0) - centre($1.1)) }
        let after = zip(result.poses, truth).reduce(0.0) { $0 + length(centre($1.0) - centre($1.1)) }
        XCTAssertLessThan(after, before * 0.3)
        XCTAssertEqual(result.poses[0].rotation, raw[0].rotation)
        XCTAssertEqual(result.poses[0].translation, raw[0].translation)
        XCTAssertLessThanOrEqual(result.attemptedSteps, 60)
        XCTAssertTrue(result.poses.allSatisfy(\.valid))
    }

    func testConsistentChainIsStableWithoutInventingAClosure() throws {
        let poses = (0..<18).map { i in
            pose(V3(Double(i) * 0.02, 0.03 * sin(Double(i)), 0.4),
                 rotation: V3(0.3, -0.2 + Double(i) * 0.003, 0.15))
        }
        let result = try XCTUnwrap(Graph.optimize(poses: poses, links: (1..<poses.count).map { link($0 - 1, $0, poses) }))
        XCTAssertEqual(result.acceptedSteps, 0)
        for i in poses.indices { assertPose(result.poses[i], poses[i], accuracy: 0) }
        XCTAssertLessThan(result.cost, 1e-20)
    }

    func testRecoversRotationsAndMetricCentresWithNonidentityFixedGauge() throws {
        let truth = (0..<12).map { i in
            pose(V3(0.7 + Double(i) * 0.015, -0.2, 1.0 + 0.02 * sin(Double(i))),
                 rotation: V3(0.2, -0.15, 0.3 + Double(i) * 0.02))
        }
        var input = truth
        for i in 1..<input.count { input[i] = input[i].updated([0.01, -0.01, Double(i) * 0.005, 0.01, -0.01, 0.005][...]) }
        var links = (1..<truth.count).map { link($0 - 1, $0, truth) }
        links.append(link(0, 11, truth))
        let result = try XCTUnwrap(Graph.optimize(poses: input, links: links))
        XCTAssertLessThan(result.cost, 1e-10)
        for i in truth.indices { assertPose(result.poses[i], truth[i], accuracy: 2e-7) }
        XCTAssertEqual(result.poses[0].rotation, input[0].rotation)
        XCTAssertEqual(result.poses[0].translation, input[0].translation)
    }

    func testRotationLogRemainsFiniteNearPiAroundObliqueAxis() throws {
        let axis = V3(1, -2, 3) / sqrt(14)
        let measurement = Graph.Link(source: 0, target: 1, relative: .identity, rotationSigma: 0.1, translationSigma: 0.1)
        for separation in [0.0, 1e-8, 0.0001] {
            let input = [Pose.identity, pose(V3(0.03, -0.02, 0.01), rotation: axis * (.pi - separation))]
            let result = try XCTUnwrap(Graph.optimize(poses: input, links: [measurement]))
            XCTAssertTrue(result.cost.isFinite)
            XCTAssertLessThan(result.cost, 1e-12)
            assertPose(result.poses[1], .identity, accuracy: 1e-7)
        }
    }

    func testAnchoredTranslationPreservesObservedPatchWhenRotationChanges() throws {
        let anchor = V3(0.08, -0.04, 0.7)
        let rotation = pose(.zero, rotation: V3(0.03, -0.12, 0.02))
        // The reliable patch correspondence says this point does not move.
        // A separate strong rotational constraint changes the camera attitude.
        let patch = Graph.Link(source: 0, target: 1, relative: .identity,
                               rotationSigma: 100, translationSigma: 0.001, anchor: anchor)
        let attitude = Graph.Link(source: 0, target: 1, relative: rotation,
                                  rotationSigma: 0.001, translationSigma: 100)
        let result = try XCTUnwrap(Graph.optimize(poses: [.identity, .identity], links: [patch, attitude]))
        XCTAssertLessThan(result.cost, result.initialCost * 1e-5)
        XCTAssertLessThan(length(result.poses[1].transform(anchor) - anchor), 1e-7)
        for i in 0..<9 { XCTAssertEqual(result.poses[1].rotation[i], rotation.rotation[i], accuracy: 1e-7) }
        XCTAssertGreaterThan(length(result.poses[1].translation), 0.05)
        var invalid = patch; invalid.anchor = V3(.nan, 0, 0)
        XCTAssertNil(Graph.optimize(poses: [.identity, .identity], links: [invalid]))
    }

    func testRejectsInvalidAndDisconnectedGraphsAndBudgets() {
        let poses = [Pose.identity, pose(V3(0.01, 0, 0)), pose(V3(0.02, 0, 0))]
        let good = link(0, 1, poses)
        XCTAssertNil(Graph.optimize(poses: poses, links: [good]))
        XCTAssertNil(Graph.optimize(poses: [], links: []))
        XCTAssertNil(Graph.optimize(poses: poses, links: []))
        XCTAssertNil(Graph.optimize(poses: Array(repeating: .identity, count: 161), links: [good]))
        XCTAssertNil(Graph.optimize(poses: Array(poses.prefix(2)), links: Array(repeating: good, count: 501)))
        for sigma in [0.0, -.infinity, .nan] {
            XCTAssertNil(Graph.optimize(poses: Array(poses.prefix(2)), links: [.init(source: 0, target: 1,
                relative: .identity, rotationSigma: sigma, translationSigma: 0.01)]))
            XCTAssertNil(Graph.optimize(poses: Array(poses.prefix(2)), links: [.init(source: 0, target: 1,
                relative: .identity, rotationSigma: 0.01, translationSigma: sigma)]))
        }
        for pair in [(-1, 1), (1, 0), (1, 1), (0, 3)] {
            XCTAssertNil(Graph.optimize(poses: poses, links: [.init(source: pair.0, target: pair.1,
                relative: .identity, rotationSigma: 0.01, translationSigma: 0.01)]))
        }
        var broken = poses
        broken[1].rotation[0] = -1
        XCTAssertNil(Graph.optimize(poses: Array(broken.prefix(2)), links: [good]))
        broken = poses; broken[1].translation.x = .nan
        XCTAssertNil(Graph.optimize(poses: Array(broken.prefix(2)), links: [good]))
        let malformed = Pose(rotation: [1], translation: .zero)
        XCTAssertNil(Graph.optimize(poses: Array(poses.prefix(2)), links: [.init(source: 0, target: 1,
            relative: malformed, rotationSigma: 0.01, translationSigma: 0.01)]))
        var config = Graph.Configuration(); config.iterations = 21
        XCTAssertNil(Graph.optimize(poses: Array(poses.prefix(2)), links: [good], configuration: config))
    }

    func testInterpolationUsesRightCorrectionAndSLERPInMapToCameraConvention() throws {
        let raw = [pose(V3(0.3, -0.2, 0.1), rotation: V3(0.2, -0.1, 0.3)),
                   pose(V3(-0.2, 0.4, 0.1), rotation: V3(-0.3, 0.2, 0.1))]
        let a = Pose(rotation: Pose.identity.rotation, translation: V3(0.1, 0.2, -0.1))
        var b = pose(.zero, rotation: V3(0, 0, 2 * .pi / 3)); b.translation = V3(-0.3, 0.4, 0.2)
        let refined = [Graph.compose(raw[0], a), Graph.compose(raw[1], b)]
        let arbitrary = pose(V3(0.5, 0.1, -0.2), rotation: V3(0.3, 0.4, -0.2))
        var middle = pose(.zero, rotation: V3(0, 0, .pi / 3)); middle.translation = (a.translation + b.translation) / 2
        let corrected = try XCTUnwrap(Graph.correctedPose(at: 15, times: [10, 20], raw: raw, refined: refined, pose: arbitrary))
        assertPose(corrected, Graph.compose(arbitrary, middle))
        assertPose(try XCTUnwrap(Graph.correctedPose(at: 5, times: [10, 20], raw: raw, refined: refined, pose: arbitrary)),
                   Graph.compose(arbitrary, a))
        assertPose(try XCTUnwrap(Graph.correctedPose(at: 30, times: [10, 20], raw: raw, refined: refined, pose: arbitrary)),
                   Graph.compose(arbitrary, b))
        for i in raw.indices {
            assertPose(try XCTUnwrap(Graph.correctedPose(at: Double(10 + i * 10), times: [10, 20], raw: raw,
                                                       refined: refined, pose: raw[i])), refined[i])
        }
    }

    func testInterpolationTakesShortestQuaternionPathAcrossPiAndRejectsBadSamples() throws {
        let degrees = Double.pi / 180
        let refined = [pose(.zero, rotation: V3(0, 0, 179 * degrees)), pose(.zero, rotation: V3(0, 0, -179 * degrees))]
        let actual = try XCTUnwrap(Graph.correctedPose(at: 0.5, times: [0, 1], raw: [.identity, .identity],
                                                      refined: refined, pose: .identity))
        assertPose(actual, pose(.zero, rotation: V3(0, 0, .pi)))
        XCTAssertNil(Graph.correctedPose(at: .nan, times: [0, 1], raw: [.identity, .identity], refined: refined, pose: .identity))
        XCTAssertNil(Graph.correctedPose(at: 0, times: [0, 0], raw: [.identity, .identity], refined: refined, pose: .identity))
        XCTAssertNil(Graph.correctedPose(at: 0, times: [], raw: [], refined: [], pose: .identity))
        XCTAssertNil(Graph.correctedPose(at: 0, times: [0, 1], raw: [.identity], refined: refined, pose: .identity))
        assertPose(try XCTUnwrap(Graph.correctedPose(at: 12, times: [1], raw: [.identity], refined: [refined[0]], pose: .identity)), refined[0])
    }
}
