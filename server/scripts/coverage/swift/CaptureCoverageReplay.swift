import CoreVideo
import Foundation

@main
struct CaptureCoverageReplay {
    private enum Failure: Error { case assertion(String) }

    private static func check(_ condition: @autoclosure () -> Bool, _ message: String) throws {
        if !condition() { throw Failure.assertion(message) }
    }

    private static func waitFor(_ description: String, _ condition: () -> Bool) throws {
        let deadline = HostClock.now() + 3
        while !condition() && HostClock.now() < deadline { Thread.sleep(forTimeInterval: 0.002) }
        try check(condition(), description)
    }

    private static func worker() -> CaptureCoverage {
        let value = CaptureCoverage(workflow: .inHand, fps: 30, segmentationAvailable: true)
        value.activate()
        return value
    }

    private static func frame(time: Double, tag: Int, rgb: Bool = true, depth: UInt8? = 32,
                              calibration: Int? = nil) -> RGBDRecordingWriter.Frame {
        var info: [String: Any] = ["K": tag * 10, "roi_predicted_blur_px": 1.0,
                                  "focus_distance_m": 0.35, "focus_sharp_range_m": [0.25, 0.45],
                                  "rgb_sample_duration_s": 1.0 / 30]
        if depth != nil { info["depth_cal"] = ["probe_tag": calibration ?? 1000 + tag] }
        return .init(pixelBuffer: rgb ? CVPixelBuffer(width: 640, tag: tag) : nil,
                     rgbTime: rgb ? time : nil, depth: depth.map { Data(repeating: $0, count: 16) },
                     depthSize: depth.map { _ in (2, 2) }, confidence: nil,
                     depthTime: depth.map { _ in time }, info: info)
    }

    private static func mask(_ time: Double, tag: Int, payloadTime: Double? = nil) -> LiveSegmenter.FrameResult {
        .init(time: time, mask: .init(time: payloadTime ?? time, tag: tag))
    }

    private static func submit(_ worker: CaptureCoverage, _ input: RGBDRecordingWriter.Frame,
                               stored: Bool = true) {
        worker.submit(input, feedback: .init(), totalRGBDrops: 0, rgbStored: stored)
    }

    private static func count(_ worker: CaptureCoverage, _ key: String) -> Int {
        worker.manifest()[key] as? Int ?? -1
    }

    private static func rows(_ worker: CaptureCoverage) -> [[String: Any]] {
        worker.manifest()["samples"] as? [[String: Any]] ?? []
    }

    private static func assertExact(_ row: [String: Any], time: Double, image: Int, calibration: Int,
                                    depth: Double?) throws {
        try check(row["mask_time"] as? Double == time, "result timestamp")
        try check(row["probe_frame_time"] as? Double == time, "stored image timestamp")
        try check(row["probe_image_tag"] as? Int == image, "reduced image identity")
        try check(row["probe_mask_tag"] as? Int == image, "mask identity")
        try check(row["probe_camera_tag"] as? Int == image * 10, "current-frame RGB intrinsics")
        try check(row["probe_calibration_tag"] as? Int == calibration, "depth lens calibration identity")
        try check(row["probe_axial_depth_m"] as? Double == depth, "only the supplied axial measurement")
        try check(row["probe_raw_depth_present"] as? Bool == (depth != nil), "raw depth presence")
        try check(row["probe_coverage_depth"] as? Bool == (depth != nil), "coverage geometry availability")
        try check(row["probe_original_buffer_stripped"] as? Bool == true, "capture buffer stripped")
        try check(row["mask_association"] as? String == "exact_admitted_rgb_timestamp", "mask provenance")
    }

    private static func joinBothOrders() throws -> [String: Any] {
        let first = worker(), a = HostClock.now()
        first.scheduleSegmentation(at: a)
        first.submitSegmentation(mask(a, tag: 1))
        try check(count(first, "submitted") == 0, "result alone must not admit a frame")
        submit(first, frame(time: a, tag: 1))
        try waitFor("result-first join completed") { count(first, "processed") == 1 }
        let firstRow = rows(first)[0]
        try assertExact(firstRow, time: a, image: 1, calibration: 1001, depth: 0.32)
        _ = first.stop()

        let second = worker(), b = HostClock.now()
        second.scheduleSegmentation(at: b)
        submit(second, frame(time: b, tag: 2))
        try check(count(second, "submitted") == 0, "frame alone must wait for segmentation")
        second.submitSegmentation(mask(b - 0.02, tag: 9))
        try check(count(second, "submitted") == 0, "nearby earlier mask cannot join")
        second.submitSegmentation(mask(b, tag: 2))
        try waitFor("frame-first join completed") { count(second, "processed") == 1 }
        let secondRow = rows(second)[0]
        try assertExact(secondRow, time: b, image: 2, calibration: 1002, depth: 0.32)
        _ = second.stop()
        return ["result_before_frame": firstRow, "frame_before_result": secondRow]
    }

    private static func writerRejection() throws -> [String: Any] {
        let coverage = worker(), time = HostClock.now()
        coverage.scheduleSegmentation(at: time)
        coverage.submitSegmentation(mask(time, tag: 3))
        submit(coverage, frame(time: time, tag: 3), stored: false)
        // A later callback passes the RGB-only timeout. It must not turn the rejected
        // frame into a match, even when calibration and an exact mask were present.
        submit(coverage, frame(time: time + 0.10, tag: 4, rgb: false), stored: false)
        try check(count(coverage, "submitted") == 0, "writer-rejected RGB cannot be joined")
        return coverage.stop()
    }

    private static func stopWithWorkPending() throws -> [String: Any] {
        let coverage = worker(), time = HostClock.now()
        let block = CoverageHarnessProbe.WorkBlock()
        CoverageHarnessProbe.arm(block)
        coverage.scheduleSegmentation(at: time)
        submit(coverage, frame(time: time, tag: 5))
        coverage.submitSegmentation(mask(time, tag: 5))
        try check(block.entered.wait(timeout: .now() + 3) == .success, "worker entered while capture remains free")
        let next = time + 0.12
        coverage.scheduleSegmentation(at: next)
        submit(coverage, frame(time: next, tag: 6))
        coverage.submitSegmentation(mask(next, tag: 6))
        try check(count(coverage, "busy_skipped") == 1, "second ready work dropped while worker occupied")
        let late = time + 0.24
        coverage.scheduleSegmentation(at: late)
        submit(coverage, frame(time: late, tag: 7))
        let saved = coverage.stop()
        coverage.submitSegmentation(mask(late, tag: 7))
        block.release.signal()
        try check(block.exited.wait(timeout: .now() + 3) == .success, "worker released")
        Thread.sleep(forTimeInterval: 0.02)
        try check(count(coverage, "submitted") == 1 && count(coverage, "processed") == 0,
                  "stop omits running and newly completed work")
        try check(saved["in_flight_omitted"] as? Int == 1 && saved["mask_join_pending"] as? Int == 0,
                  "stop capture accounts for pending work")
        return saved
    }

    private static func unscheduledLoss() throws -> [String: Any] {
        let coverage = worker(), time = HostClock.now()
        coverage.scheduleSegmentation(at: time)
        submit(coverage, frame(time: time, tag: 8))
        coverage.submitSegmentation(mask(time, tag: 8))
        try waitFor("preceding sample tracked") { coverage.current().tracking }
        try waitFor("next sample cadence") { HostClock.now() - time >= 0.12 }
        let pending = HostClock.now()
        coverage.scheduleSegmentation(at: pending)
        submit(coverage, frame(time: pending, tag: 9, depth: nil))
        coverage.submitSegmentation(mask(pending, tag: 9))
        try check(count(coverage, "submitted") == 1 && count(coverage, "mask_join_pending") == 1,
                  "previous valid mask waits for paired depth")
        // The propagation that loses segmentation can fall outside the scheduler's 10 Hz slots.
        coverage.submitSegmentation(.init(time: pending + 0.04, mask: nil))
        submit(coverage, frame(time: pending + 0.06, tag: 10, depth: nil))
        try check(count(coverage, "submitted") == 1 && count(coverage, "mask_join_pending") == 0,
                  "pending RGB-only frame cannot restore tracking after loss")
        let paused = coverage.current(), evidence = coverage.stop()
        try check(!paused.tracking && paused.tint.isEmpty, "unscheduled nil result clears tracking overlay")
        try check(paused.prompt == "Coverage paused. Object segmentation was lost.", "explicit segmentation loss prompt")
        try check(evidence["segmentation_losses"] as? Int == 1 && rows(coverage).count == 1,
                  "loss is counted without adding geometry")
        return ["manifest": evidence, "paused_prompt": paused.prompt]
    }

    private static func failedSeedBeforeActivation() throws -> [String: Any] {
        let coverage = CaptureCoverage(workflow: .inHand, fps: 30, segmentationAvailable: true)
        let time = HostClock.now()
        coverage.submitSegmentation(.init(time: time, mask: nil, isSeed: true))
        try check(count(coverage, "segmentation_losses") == 1, "failed seed reaches coverage before activation")
        let lock = NSLock()
        var activatedPrompt: String?
        coverage.onUpdate = { value in
            lock.lock(); defer { lock.unlock() }
            activatedPrompt = value.prompt
        }
        coverage.activate()
        try waitFor("activation delivers the failure to observers") {
            lock.lock(); defer { lock.unlock() }
            return activatedPrompt == "Coverage paused. Object segmentation was lost."
        }
        submit(coverage, frame(time: time + 0.10, tag: 9))
        let state = coverage.current()
        try check(!state.tracking && state.tint.isEmpty
                  && state.prompt == "Coverage paused. Object segmentation was lost.", "activation preserves lost seed state")
        return ["manifest": coverage.stop(), "prompt": state.prompt]
    }

    private static func lossWhileWorkerRunning() throws -> [String: Any] {
        let coverage = worker(), time = HostClock.now()
        let block = CoverageHarnessProbe.WorkBlock()
        CoverageHarnessProbe.arm(block)
        coverage.scheduleSegmentation(at: time)
        submit(coverage, frame(time: time, tag: 15))
        coverage.submitSegmentation(mask(time, tag: 15))
        try check(block.entered.wait(timeout: .now() + 3) == .success, "segmented work entered tracker")
        coverage.submitSegmentation(.init(time: time + 0.04, mask: nil))
        block.release.signal()
        try check(block.exited.wait(timeout: .now() + 3) == .success, "invalidated pose work released")
        Thread.sleep(forTimeInterval: 0.02)
        let state = coverage.current(), evidence = coverage.stop()
        try check(!state.tracking && state.tint.isEmpty, "an older pose cannot overwrite a loss")
        try check(rows(coverage).isEmpty && evidence["in_flight_omitted"] as? Int == 1,
                  "the worker's previous segmentation generation cannot commit")
        return ["manifest": evidence, "paused_prompt": state.prompt]
    }

    private static func boundedJoin() throws -> [String: Any] {
        let coverage = worker(), old = HostClock.now() - 1.0
        coverage.scheduleSegmentation(at: old)
        submit(coverage, frame(time: old, tag: 16))
        coverage.submitSegmentation(mask(old, tag: 16))
        try check(count(coverage, "submitted") == 0 && count(coverage, "mask_join_expired") == 1,
                  "an inference result older than the join deadline cannot admit a frame")
        for i in 1...16 { coverage.scheduleSegmentation(at: old + Double(i) * 0.11) }
        let pending = count(coverage, "mask_join_pending")
        try check(pending > 0 && pending <= 8, "unmatched schedules stay bounded")
        let beforeStop = coverage.manifest()
        _ = coverage.stop()
        return beforeStop
    }

    private static func dropsBeforeFirstMask() throws -> [String: Any] {
        let coverage = worker(), time = HostClock.now()
        for drops in 0...2 {
            coverage.submit(frame(time: time + Double(drops) / 30, tag: 20 + drops), feedback: .init(),
                            totalRGBDrops: drops, rgbStored: false)
            if drops == 1 {
                try check(coverage.manifest()["rate_hz"] as? Double == 5 && coverage.manifest()["enabled"] as? Bool == true,
                          "first drop degrades the coverage sampling rate before the first pose")
            }
        }
        let state = coverage.current(), evidence = coverage.stop()
        try check(evidence["disabled_reason"] as? String == "rgb_drops" && count(coverage, "rgb_drops_since_start") == 2,
                  "a further drop pauses coverage with the original drop baseline")
        try check(!state.tracking && state.tint.isEmpty && count(coverage, "submitted") == 0,
                  "drop protection runs before any accepted mask")
        return ["manifest": evidence, "prompt": state.prompt]
    }

    private static func rgbOnlyBridge() throws -> [String: Any] {
        let coverage = worker(), start = HostClock.now()
        coverage.scheduleSegmentation(at: start)
        submit(coverage, frame(time: start, tag: 10, depth: 29, calibration: 9001))
        coverage.submitSegmentation(mask(start, tag: 10))
        try waitFor("previous real depth registers") { count(coverage, "processed") == 1 }
        try waitFor("next RGB sample cadence") { HostClock.now() - start >= 0.12 }

        let time = HostClock.now()
        coverage.scheduleSegmentation(at: time)
        coverage.submitSegmentation(mask(time, tag: 11))
        submit(coverage, frame(time: time, tag: 11, depth: nil))
        try check(count(coverage, "submitted") == 1, "RGB-only pair must wait for its own depth")
        // Real depth delivered separately must win over the cached-calibration fallback.
        submit(coverage, frame(time: time, tag: 12, rgb: false, depth: 37, calibration: 9002), stored: false)
        try waitFor("delayed real depth captured") { count(coverage, "processed") == 2 }
        let delayed = rows(coverage)[1]
        try assertExact(delayed, time: time, image: 11, calibration: 9002, depth: 0.37)
        try check(delayed["pose_calibration"] == nil, "delayed depth retains its own calibration")
        try waitFor("next fallback cadence") { HostClock.now() - time >= 0.12 }

        let missing = HostClock.now()
        coverage.scheduleSegmentation(at: missing)
        submit(coverage, frame(time: missing, tag: 13, depth: nil))
        coverage.submitSegmentation(mask(missing, tag: 13))
        try check(count(coverage, "submitted") == 2, "no early RGB-only pose")
        try waitFor("depth wait elapsed") { HostClock.now() - missing >= 0.04 }
        submit(coverage, frame(time: missing + 0.04, tag: 14, depth: nil))
        try waitFor("RGB-only pose admitted on next callback") { count(coverage, "processed") == 3 }
        let fallback = rows(coverage)[2]
        try assertExact(fallback, time: missing, image: 13, calibration: 9002, depth: nil)
        try check(fallback["probe_depth_time"] == nil && fallback["rgb_minus_depth_s"] == nil
                  && fallback["depth_callback_rgb_time"] == nil,
                  "RGB-only pose publishes no depth timestamp")
        try check(fallback["pose_calibration"] as? String
                  == "last_depth_lens_calibration_with_current_rgb_K_no_depth_measurement", "RGB-only provenance")
        _ = coverage.stop()
        return ["delayed_real_depth": delayed, "missing_depth": fallback]
    }

    private static func lostObjectContinuity() throws -> [String: Any] {
        let coverage = worker(), time = HostClock.now()
        coverage.scheduleSegmentation(at: time)
        submit(coverage, frame(time: time, tag: -1))
        coverage.submitSegmentation(mask(time, tag: -1))
        try waitFor("continuity loss published") { count(coverage, "processed") == 1 }
        let snapshot = coverage.current(), row = rows(coverage)[0]
        try check(!snapshot.tracking && snapshot.prompt == "Object tracking lost. Start a new recording for a new view map.",
                  "continuity loss requires a new recording")
        try check(row["object_continuity_lost"] as? Bool == true, "continuity loss telemetry")
        _ = coverage.stop()
        return ["prompt": snapshot.prompt, "row": row]
    }

    static func main() throws {
        let evidence: [String: Any] = [
            "scope": "actual CaptureCoverage worker and join, stubbed platform and geometry boundaries",
            "join_orders": try joinBothOrders(),
            "writer_rejection": try writerRejection(),
            "stop_and_busy_admission": try stopWithWorkPending(),
            "unscheduled_loss": try unscheduledLoss(),
            "seed_failure_before_activation": try failedSeedBeforeActivation(),
            "loss_while_worker_running": try lossWhileWorkerRunning(),
            "bounded_join": try boundedJoin(),
            "drops_before_first_mask": try dropsBeforeFirstMask(),
            "rgb_only_bridge": try rgbOnlyBridge(),
            "continuity_loss": try lostObjectContinuity(),
        ]
        let output = try JSONSerialization.data(withJSONObject: evidence, options: [.prettyPrinted, .sortedKeys])
        print(String(decoding: output, as: UTF8.self))
    }
}
