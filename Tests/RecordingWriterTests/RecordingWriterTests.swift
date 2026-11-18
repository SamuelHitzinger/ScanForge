import XCTest
import CoreVideo
import CryptoKit
@testable import ScanForge

final class RecordingWriterTests: XCTestCase {
    private func setup(limit: Int = CapturePolicy.payloadLimit) throws -> (RGBDRecordingWriter, URL, DispatchQueue) {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("writer-test-\(UUID().uuidString)")
        let queue = DispatchQueue(label: "writer-test-io")
        let writer = try RGBDRecordingWriter(folder: folder,
            manifest: ["format": "scanforge-rgbd", "version": 1, "capture_mode": "handheld"],
            fps: 30, payloadLimit: limit, ioQueue: queue)
        queue.sync {} // initial atomic checkpoint
        return (writer, folder, queue)
    }

    private func checkpointEvent(_ writer: RGBDRecordingWriter, queue: DispatchQueue) {
        writer.append(.init(info: ["callback_id": 7, "depth_sync_state": "flagged_drop",
                                   "depth_timestamp": 1.0, "rgb_sync_state": "nil_synchronized_data"]))
        writer.setManifestValueAndCheckpoint("test_checkpoint", true)
        queue.sync {}
    }

    private func finish(_ writer: RGBDRecordingWriter, status: String) {
        let done = expectation(description: "finish")
        writer.finish(status: status, stopReason: status == "failed" ? "failed" : "interrupted") { _ in done.fulfill() }
        wait(for: [done], timeout: 10)
    }

    private func assertFailedPrefix(_ folder: URL, expected: Data) throws {
        let m = try XCTUnwrap(HandheldFiles.manifest(folder))
        XCTAssertEqual(m["status"] as? String, "failed")
        XCTAssertEqual(m["stop_reason"] as? String, "failed")
        XCTAssertTrue((m["failure_reason_detail"] as? String)?.contains("backlog") == true)
        XCTAssertEqual(m["committed_prefix_only"] as? Bool, true)
        let metadata = try XCTUnwrap(m["metadata"] as? [String: Any])
        let entry = try XCTUnwrap(metadata["frames.jsonl"] as? [String: Any])
        XCTAssertEqual(entry["bytes"] as? Int, expected.count)
        XCTAssertEqual(entry["sha256"] as? String, RGBDRecordingWriter.hex(SHA256.hash(data: expected)))
        XCTAssertEqual(HandheldFiles.committedFrames(folder, manifest: m).count, 1)
    }

    func testMetadataOnlyCallbackSurvivesRecoveryWithoutSensorFrames() throws {
        let (writer, folder, queue) = try setup()
        checkpointEvent(writer, queue: queue)
        writer.setManifestValue("failure_reason_detail", "camera interruption detail")
        finish(writer, status: "interrupted")
        let m = try XCTUnwrap(HandheldFiles.manifest(folder))
        let rows = HandheldFiles.committedFrames(folder, manifest: m)
        XCTAssertEqual(rows.count, 1)
        XCTAssertEqual(m["failure_reason_detail"] as? String, "camera interruption detail")
        XCTAssertEqual(rows[0]["callback_id"] as? Int, 7)
        XCTAssertNil(rows[0]["seg"])
        XCTAssertNil(rows[0]["chunk"])
        let stats = try XCTUnwrap(m["stats"] as? [String: Any])
        XCTAssertEqual(stats["rgb_frames"] as? Int, 0)
        XCTAssertEqual(stats["depth_frames"] as? Int, 0)
        XCTAssertEqual(stats["duration_s"] as? Double, 0)
    }

    func testQueuedAndPendingPayloadExhaustionRetainsCheckpoint() throws {
        let (writer, folder, queue) = try setup(limit: 16_384)
        checkpointEvent(writer, queue: queue)
        let committed = try Data(contentsOf: folder.appendingPathComponent("frames.jsonl"))
        queue.suspend()
        // Two queued JSONL writes and another pending row. Transferring does not free budget.
        for i in 0..<70 { writer.append(.init(info: ["callback_id": i + 8, "payload": String(repeating: "x", count: 16)])) }
        XCTAssertNil(writer.failure)
        let retainedBytes = writer.payloadBytes
        XCTAssertGreaterThan(retainedBytes, 4096)
        let motion = ["t": 1.0, "payload": String(repeating: "x", count: 16_384 - retainedBytes + 128)] as [String: Any]
        XCTAssertLessThan(try JSONSerialization.data(withJSONObject: motion).count + 1, 16_384)
        // This exact motion payload fits an empty writer, but not the writer retaining queued+pending bytes.
        let (control, _, _) = try setup(limit: 16_384)
        control.appendMotion(motion)
        XCTAssertNil(control.failure)
        finish(control, status: "interrupted")
        writer.appendMotion(motion)
        XCTAssertNotNil(writer.failure)
        XCTAssertLessThanOrEqual(writer.payloadBytes, 16_384)
        queue.resume()
        finish(writer, status: "failed")
        try assertFailedPrefix(folder, expected: committed)
    }

    func testRecoveryKeepsHealthWithoutPublishingUncommittedCoverage() throws {
        let (writer, folder, queue) = try setup()
        checkpointEvent(writer, queue: queue)
        writer.setManifestValue("full_resolution_health", ["fallback_reason": "previous_full_rgb_drops"])
        writer.setManifestValue("coverage", ["version": 2, "mode": "world", "processed": 1,
            "samples": [["rgb_time": 1.0, "live_pose": ["timestamp": 1.0]]]])
        finish(writer, status: "interrupted")
        let m = try XCTUnwrap(HandheldFiles.manifest(folder))
        let health = try XCTUnwrap(m["full_resolution_health"] as? [String: Any])
        XCTAssertEqual(health["fallback_reason"] as? String, "previous_full_rgb_drops")
        let coverage = try XCTUnwrap(m["coverage"] as? [String: Any])
        XCTAssertEqual((coverage["samples"] as? [[String: Any]])?.count, 0)
        XCTAssertEqual(coverage["recovery_omitted_samples"] as? Int, 1)
        XCTAssertEqual(HandheldFiles.committedFrames(folder, manifest: m).count, 1)
    }

    func testExhaustionAfterRGBAcceptanceBeforeJSONLDoesNotPublishTornFrame() throws {
        let (writer, folder, queue) = try setup(limit: 8192)
        checkpointEvent(writer, queue: queue)
        let committed = try Data(contentsOf: folder.appendingPathComponent("frames.jsonl"))
        var buffer: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 640, 480, kCVPixelFormatType_32BGRA,
            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &buffer), kCVReturnSuccess)
        let pb = try XCTUnwrap(buffer)
        CVPixelBufferLockBaseAddress(pb, [])
        if let base = CVPixelBufferGetBaseAddress(pb) { memset(base, 128, CVPixelBufferGetDataSize(pb)) }
        CVPixelBufferUnlockBaseAddress(pb, [])
        var motionBytes = 0
        var frameReservationAtHook = 0
        writer.onVideoAcceptedForTesting = { [weak writer] in
            guard let writer else { return }
            frameReservationAtHook = writer.payloadBytes
            let motion: [String: Any] = ["t": 2.0, "payload": String(repeating: "x", count: 8192 - frameReservationAtHook + 128)]
            motionBytes = (try? JSONSerialization.data(withJSONObject: motion).count + 1) ?? 0
            writer.appendMotion(motion)
        }
        let accepted = writer.append(.init(pixelBuffer: pb, rgbTime: 2, info: ["callback_id": 8]))
        if accepted?.rgbStored != true {
            finish(writer, status: "failed")
            throw XCTSkip("HEVC encoding unavailable on this test runtime; run on iPhone")
        }
        XCTAssertLessThan(motionBytes, 8192) // succeeds if the frame has no pre-encoder reservation
        XCTAssertGreaterThan(motionBytes + frameReservationAtHook, 8192)
        XCTAssertNotNil(writer.failure)
        finish(writer, status: "failed")
        try assertFailedPrefix(folder, expected: committed)
    }

    func testPartialColorTagsDoNotBecomeInvalidEncoderSettings() throws {
        var buffer: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 64, 64, kCVPixelFormatType_32BGRA, nil, &buffer), kCVReturnSuccess)
        let pb = try XCTUnwrap(buffer)
        CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
        XCTAssertNil(RGBDRecordingWriter.colorProperties(for: pb))
        CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        XCTAssertEqual(RGBDRecordingWriter.colorProperties(for: pb)?.count, 3)
    }
}
