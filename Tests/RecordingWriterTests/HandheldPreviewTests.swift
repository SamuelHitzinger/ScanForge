import XCTest
import CoreVideo
@testable import ScanForge

final class HandheldPreviewTests: XCTestCase {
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
        if latest.frameID != nil {
            XCTAssertEqual(latest.seedFrame?.recordingID, writer.recordingID)
            XCTAssertGreaterThanOrEqual(latest.seedFrame?.id ?? -1, 0)
            XCTAssertEqual(latest.seedFrame?.time, 120)
        }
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
}
