import XCTest
#if SWIFT_PACKAGE
@testable import CapturePolicies
#endif

final class CaptureRecoveryMetadataTests: XCTestCase {
    func testOnlyCommittedRGBAndDepthRemain() {
        let rows: [[String: Any]] = [
            ["t_rgb": 1.0, "seg": 0], ["t_depth": 1.0, "chunk": 0],
            ["t_rgb": 2.0, "seg": 0], ["t_depth": 2.0], // dropped depth
            ["t_rgb": 3.0, "seg": NSNull()], ["t_depth": 3.0, "chunk": 0]
        ]
        let samples: [[String: Any]] = (1...4).map { i in
            ["rgb_time": Double(i), "depth_time": Double(i), "live_pose": ["timestamp": Double(i)]]
        }
        let source: [String: Any] = ["version": 2, "mode": "world", "samples": samples,
            "seen_surface_shares": ["green": 0.75], "processed": 4]
        let result = CaptureRecoveryMetadata.coverage(source, committedFrames: rows)
        let kept = result["samples"] as? [[String: Any]]
        XCTAssertEqual(kept?.count, 1)
        XCTAssertEqual(kept?.first?["rgb_time"] as? Double, 1)
        XCTAssertEqual(result["recovery_omitted_samples"] as? Int, 3)
        XCTAssertNil(result["seen_surface_shares"])
        let runtime = result["runtime_diagnostics"] as? [String: Any]
        XCTAssertEqual(runtime?["processed"] as? Int, 4)
        XCTAssertNotNil(runtime?["seen_surface_shares"])
        XCTAssertNil(runtime?["samples"])
    }

    func testExactPoseTimestampAndRGBOnlyBridge() {
        let rows: [[String: Any]] = [["t_rgb": 5.0, "seg": 0], ["t_rgb": 6.0, "seg": 0]]
        let samples: [[String: Any]] = [
            ["rgb_time": 5.0, "live_pose": ["timestamp": 5.0], "geometry_available": false],
            ["rgb_time": 6.0, "live_pose": ["timestamp": 6.0001]]
        ]
        let result = CaptureRecoveryMetadata.coverage(["samples": samples], committedFrames: rows)
        XCTAssertEqual((result["samples"] as? [[String: Any]])?.count, 1)
        XCTAssertEqual(result["recovered_committed_samples_only"] as? Bool, true)
    }
}
