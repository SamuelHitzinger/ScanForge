import Foundation

/// Diagnostics may survive recovery, but pose samples must only name sensor data
/// retained by the last atomic recording checkpoint.
enum CaptureRecoveryMetadata {
    static func coverage(_ source: [String: Any], committedFrames: [[String: Any]]) -> [String: Any] {
        func times(_ key: String, stored: String) -> Set<Double> {
            Set(committedFrames.compactMap { row in
                guard row[stored] != nil, !(row[stored] is NSNull),
                      let time = (row[key] as? NSNumber)?.doubleValue, time.isFinite else { return nil }
                return time
            })
        }
        let rgb = times("t_rgb", stored: "seg"), depth = times("t_depth", stored: "chunk")
        let original = source["samples"] as? [[String: Any]] ?? []
        let samples = original.prefix(900).filter { row in
            guard let time = (row["rgb_time"] as? NSNumber)?.doubleValue, rgb.contains(time) else { return false }
            if let t = row["depth_time"] {
                guard let t = (t as? NSNumber)?.doubleValue, depth.contains(t) else { return false }
            }
            if let pose = row["live_pose"] as? [String: Any] {
                guard let t = (pose["timestamp"] as? NSNumber)?.doubleValue, t == time else { return false }
            }
            return true
        }
        var result: [String: Any] = [:]
        for key in ["version", "mode", "validation", "quality_scope", "enabled", "disabled_reason", "pose_source", "samples_clock"] {
            result[key] = source[key]
        }
        result["samples"] = Array(samples)
        result["processed"] = samples.count
        result["recovered_committed_samples_only"] = true
        result["recovery_omitted_samples"] = original.count - samples.count
        // Aggregate geometry cannot be rolled back from telemetry. Preserve runtime
        // counters separately, never present a full-pass map as a recovered-prefix map.
        var runtime = source
        runtime.removeValue(forKey: "samples")
        runtime["observation_scope"] = "runtime_capture_including_uncommitted_tail"
        result["runtime_diagnostics"] = runtime
        return result
    }
}
