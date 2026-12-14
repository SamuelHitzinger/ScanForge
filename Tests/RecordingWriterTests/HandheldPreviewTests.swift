import XCTest
import CoreVideo
@testable import ScanForge

final class HandheldPreviewTests: XCTestCase {
    func testQualityAndGyroWithoutVisionBox() throws {
        var buffer: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 640, 480,
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, nil, &buffer), kCVReturnSuccess)
        let pb = try XCTUnwrap(buffer)
        CVPixelBufferLockBaseAddress(pb, [])
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(pb, 0))
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        memset(base, 10, stride * 480)
        for y in 160..<320 { memset(base.advanced(by: y * stride + 210), 255, 220) }
        CVPixelBufferUnlockBaseAddress(pb, [])
        XCTAssertNil(FramePhotometry.sample(pb, subject: .null))
        XCTAssertNil(FramePhotometry.sample(pb, subject: .infinite))
        XCTAssertNil(FramePhotometry.sample(pb, subject: .zero))
        XCTAssertNil(FramePhotometry.sample(pb, subject: CGRect(x: CGFloat.nan, y: 0, width: 1, height: 1)))
        let sample = try XCTUnwrap(FramePhotometry.sample(pb, subject: CGRect(x: 0, y: 0, width: 0.1, height: 0.1)))
        XCTAssertEqual(sample.reading.centre.bright, 1)
        XCTAssertEqual(sample.reading.subject.p95, 10)
        XCTAssertEqual(sample.reading.direction, 0)
        XCTAssertEqual(sample.noise, 0)
        XCTAssertTrue(JSONSerialization.isValidJSONObject(sample.metadata))
        let feedback = HandheldFeedback(queue: .main, calibratedRear: true)
        for i in 0...10 {
            var frame = RGBDRecordingWriter.Frame(pixelBuffer: pb, rgbTime: Double(i)/30,
                info: ["gyro_rad_s": 2.0, "exposure_s": 0.01])
            feedback.process(&frame)
            XCTAssertNil(frame.info["roi"])
            XCTAssertNotNil(frame.info["warning_moving_too_fast"])
        }
        XCTAssertTrue(feedback.state.tooFast)
    }

    func testLogMeterUsesHighByteAndHigherBitrateForFaintDetails() throws {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, 128, 96,
            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, nil, &buffer)
        guard status == kCVReturnSuccess, let pb = buffer else { throw XCTSkip("10-bit buffers unavailable") }
        CVPixelBufferLockBaseAddress(pb, [])
        let data = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(pb, 0))
        let count = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) * 96 / 2
        data.assumingMemoryBound(to: UInt16.self).initialize(repeating: 123 << 8, count: count)
        CVPixelBufferUnlockBaseAddress(pb, [])
        let sample = try XCTUnwrap(FramePhotometry.sample(pb, subject: CGRect(x: 0, y: 0, width: 1, height: 1)))
        XCTAssertTrue((105...130).contains(sample.reading.subject.p95))
        XCTAssertEqual(sample.sharpness, 0)
        XCTAssertEqual(sample.rows.count, 36)
        XCTAssertEqual(RGBDRecordingWriter.videoBitrate(width: 1920, height: 1440, fps: 30, fineDetail: true), 26_542_080)
    }

    private func source() -> LabCaptureSource {
        let format = LabFormat(id: 0, width: 640, height: 480, fps: 30,
            depthWidth: 0, depthHeight: 0, depthPixelFormat: "test",
            avFormat: nil, avDepthFormat: nil, arFormat: nil)
        let source = LabCaptureSource(mode: .rearLiDAR, format: format, filtered: false)
        source.profile = .handheld
        return source
    }

    private func pixels() throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 640, 480,
            kCVPixelFormatType_32BGRA, nil, &buffer), kCVReturnSuccess)
        let pb = try XCTUnwrap(buffer)
        CVPixelBufferLockBaseAddress(pb, [])
        if let base = CVPixelBufferGetBaseAddress(pb) { memset(base, 128, CVPixelBufferGetDataSize(pb)) }
        CVPixelBufferUnlockBaseAddress(pb, [])
        return pb
    }

    func testPreviewFramesNeverCreateRecordingFramesAndHaveSeparateIdentity() throws {
        let source = source(), buffer = try pixels()
        var previews: [LabLive] = []
        source.onLive = { previews.append($0) }
        source.queue.sync {
            for t in [1.0, 2.0, 120.0] { source.deliver(.init(pixelBuffer: buffer, rgbTime: t, info: [:])) }
            XCTAssertNil(source.writer)
        }
        XCTAssertEqual(previews.count, 3)
        for preview in previews {
            XCTAssertEqual(preview.frames, 0)
            XCTAssertEqual(preview.seconds, 0)
            XCTAssertNil(preview.frameID)
            XCTAssertEqual(preview.seedFrame?.id, -1)
            XCTAssertEqual(preview.seedFrame?.recordingID, source.previewID)
        }
    }

    func testExplicitWriterStartPreservesPreparationButExcludesPreviewImages() throws {
        let source = source(), buffer = try pixels()
        var latest = LabLive()
        source.onLive = { latest = $0 }
        source.setManifestValue("preparation_state", "ready")
        source.queue.sync { source.deliver(.init(pixelBuffer: buffer, rgbTime: 1, info: [:])) }
        let preview = try XCTUnwrap(latest.seedFrame)
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("preview-start-\(UUID())")
        let writer = try RGBDRecordingWriter(folder: folder, manifest: [:], fps: 30)
        source.beginRecording(writer)
        source.queue.sync {
            XCTAssertEqual(writer.stats.frames, 0)
            source.deliver(.init(pixelBuffer: buffer, rgbTime: 120, info: [:]))
        }
        XCTAssertNotEqual(preview.recordingID, writer.recordingID)
        let finished = expectation(description: "finish")
        source.endRecording(status: "complete") { _, _ in finished.fulfill() }
        wait(for: [finished], timeout: 10)
        XCTAssertEqual(HandheldFiles.manifest(folder)?["preparation_state"] as? String, "ready")
        XCTAssertEqual(writer.stats.firstTime, 120)
        XCTAssertNotNil(latest.frameID, "The hosted test must exercise a real encoded frame")
        XCTAssertEqual(latest.seedFrame?.recordingID, writer.recordingID)
        XCTAssertGreaterThanOrEqual(latest.seedFrame?.id ?? -1, 0)
        XCTAssertEqual(latest.seedFrame?.time, 120)
    }

    func testUnavailableSegmentationIsAnExplicitBlocker() {
        let coverage = CaptureCoverage(workflow: .inHand, segmentationAvailable: false)
        coverage.activate()
        XCTAssertTrue(coverage.current().prompt.contains("Install"))
        XCTAssertEqual(coverage.manifest()["disabled_reason"] as? String, "segmentation_unavailable")
        XCTAssertEqual(coverage.current().mesh.triangleCount, 0)
        _ = coverage.stop()
    }

    func testRecordedSeedPointStaysInsideHollowObject() throws {
        let mask = LiveSegmenter.Mask(values: [1,1,1, 1,0,1, 1,1,1], width: 3, height: 3, time: 1)
        let point = try XCTUnwrap(mask.selectionPoint)
        XCTAssertTrue(mask.contains(x: Double(point.x), y: Double(point.y)))
        XCTAssertNil(LiveSegmenter.Mask(values: [0], width: 1, height: 1, time: 1).selectionPoint)
    }

    func testRecordedSeedRequiresMaskOnExactEncodedTimestamp() throws {
        let source = source(), buffer = try pixels()
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("seed-join-\(UUID())")
        let writer = try RGBDRecordingWriter(folder: folder, manifest: [:], fps: 30)
        let committed = expectation(description: "exact tracked seed")
        committed.assertForOverFulfill = true
        source.beginRecording(writer)
        source.awaitTrackedRecordingSeed(prompt: nil) { accepted in
            XCTAssertTrue(accepted); committed.fulfill()
        }
        source.queue.sync { source.deliver(.init(pixelBuffer: buffer, rgbTime: 120, info: [:])) }
        XCTAssertEqual(writer.stats.rgbFrames, 1)
        // A completed preview mask, a failed unrecorded inference and a future
        // mask must not become this recording's seed or fail its pending request.
        source.acceptRecordingSegmentation(.init(time: 1,
            mask: .init(values: [1,0], width: 2, height: 1, time: 1), isSeed: false))
        source.acceptRecordingSegmentation(.init(time: 119, mask: nil, isSeed: false))
        source.acceptRecordingSegmentation(.init(time: 121,
            mask: .init(values: [1,0], width: 2, height: 1, time: 121), isSeed: false))
        source.acceptRecordingSegmentation(.init(time: 120,
            mask: .init(values: [0,1], width: 2, height: 1, time: 120), isSeed: false))
        wait(for: [committed], timeout: 5)
        let finished = expectation(description: "finish")
        source.endRecording(status: "complete") { _, _ in finished.fulfill() }
        wait(for: [finished], timeout: 10)
        let seed = try XCTUnwrap(HandheldFiles.manifest(folder)?["seed"] as? [String: Any])
        XCTAssertEqual(seed["t"] as? Double, 120)
        XCTAssertEqual(seed["mask_time"] as? Double, 120)
        XCTAssertEqual(seed["x"] as? Double, 0.75)
        XCTAssertEqual(seed["frame_id"] as? Int, 0)
    }

    func testFailedExactRecordedMaskRejectsStart() throws {
        let source = source(), buffer = try pixels()
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("seed-reject-\(UUID())")
        let writer = try RGBDRecordingWriter(folder: folder, manifest: [:], fps: 30)
        let rejected = expectation(description: "failed tracked seed")
        source.beginRecording(writer)
        source.awaitTrackedRecordingSeed(prompt: nil) { accepted in
            XCTAssertFalse(accepted); rejected.fulfill()
        }
        source.queue.sync { source.deliver(.init(pixelBuffer: buffer, rgbTime: 120, info: [:])) }
        XCTAssertEqual(writer.stats.rgbFrames, 1)
        source.acceptRecordingSegmentation(.init(time: 120, mask: nil, isSeed: false))
        wait(for: [rejected], timeout: 5)
        let finished = expectation(description: "finish")
        source.endRecording(status: "failed") { _, _ in finished.fulfill() }
        wait(for: [finished], timeout: 10)
        XCTAssertNil(HandheldFiles.manifest(folder)?["seed"])
    }

    func testStartMergesLatestPassUploadAndRejectsAReplacedPass() throws {
        var current = ScanProject(name: "test", prompt: nil, lowTexture: false, captureForPC: false)
        var previous = HandheldInfo(bundleFolder: "previous", bundleState: .complete)
        previous.pcJobID = "completed-during-preview"
        var upload = HandheldUploadState(); upload.bytesSent = 1234
        previous.upload = upload
        current.handheld = previous
        let next = HandheldInfo(bundleFolder: "next", bundleState: .recording)
        let merged = try XCTUnwrap(current.startingHandheldPass(next, expectedPreviousBundle: "previous",
            preservePrevious: true, prompt: "test"))
        XCTAssertEqual(merged.earlierPasses.first?.pcJobID, "completed-during-preview")
        XCTAssertEqual(merged.earlierPasses.first?.upload?.bytesSent, 1234)
        XCTAssertEqual(current.handheld, previous) // Preparing/cancelling does not mutate the saved project.
        XCTAssertTrue(current.earlierPasses.isEmpty)
        XCTAssertNil(current.startingHandheldPass(next, expectedPreviousBundle: "replaced",
            preservePrevious: true, prompt: "test"))
    }
}
