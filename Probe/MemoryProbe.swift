import Darwin
import Foundation
import os

enum Mem {
    static let mb = 1024.0 * 1024.0

    /// Bytes this app can still dirty before it reaches its memory limit (iOS 13+).
    static func available() -> UInt64 { UInt64(os_proc_available_memory()) }

    /// phys_footprint from task_vm_info: what the system counts against the app's limit.
    static func footprint() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }

    static func modelIdentifier() -> String {
        var u = utsname()
        uname(&u)
        return withUnsafeBytes(of: u.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
    }

    static func osVersion() -> String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
    }
}

struct MemoryResult {
    var availableStartMB = 0.0
    var footprintStartMB = 0.0
    var allocatedMB = 0.0
    var peakFootprintMB = 0.0
    var availableAtPeakMB = 0.0
    var stopReason = ""
}

/// Allocates and dirties 128 MB blocks, writing one line per block to a log file (synced to
/// disk) before the next allocation, so a kill by the system leaves the last value on disk.
final class MemoryTest {
    static let blockBytes = 128 << 20
    static let reserveBytes: Int64 = 400 << 20
    static var logURL: URL { Documents.url.appendingPathComponent("memtest-last.log") }

    private let lock = NSLock()
    private var handle: FileHandle?

    /// On launch: the last run never wrote "finished". The log cannot say why: the system may
    /// have stopped the app for memory, or the app was closed, crashed or the phone restarted.
    static func previousUnfinishedRun() -> (message: String, text: String)? {
        guard let text = try? String(contentsOf: logURL, encoding: .utf8), !text.isEmpty else { return nil }
        let lines = text.split(separator: "\n").map(String.init)
        if lines.contains(where: { $0.hasPrefix("finished") }) { return nil }
        let last = lines.last(where: { $0.hasPrefix("block=") }) ?? ""
        func field(_ name: String) -> String {
            let f = last.split(separator: " ").first { $0.hasPrefix(name + "=") }
            return f.map { String($0.dropFirst(name.count + 1)) } ?? "0"
        }
        let attempting = lines.last?.hasPrefix("attempt") == true
        let message = "Last memory test did not finish; the cause is not known (the system may have stopped the app, "
            + "or it was closed). Last completed block: \(field("total_mb")) MB allocated, footprint \(field("footprint_mb")) MB"
            + (attempting ? "; one more 128 MB block was being filled." : ".")
        return (message, text)
    }

    func note(_ line: String) {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle, let d = (line + "\n").data(using: .utf8) else { return }
        h.write(d)
        try? h.synchronize()
    }

    func run(progress: @escaping (String) -> Void) -> MemoryResult {
        FileManager.default.createFile(atPath: Self.logURL.path, contents: nil)
        lock.lock()
        handle = try? FileHandle(forWritingTo: Self.logURL)
        lock.unlock()

        var r = MemoryResult()
        let availStart = Mem.available()
        let fpStart = Mem.footprint()
        r.availableStartMB = Double(availStart) / Mem.mb
        r.footprintStartMB = Double(fpStart) / Mem.mb
        r.peakFootprintMB = r.footprintStartMB
        r.availableAtPeakMB = r.availableStartMB
        let target = Int64(availStart) - Self.reserveBytes
        note("start avail_mb=\(fmt(r.availableStartMB)) footprint_mb=\(fmt(r.footprintStartMB)) target_mb=\(fmt(Double(target) / Mem.mb)) limit_estimate_mb=\(fmt(r.availableStartMB + r.footprintStartMB))")
        ProbeLog.shared.add("memtest_start", ["available_mb": r.availableStartMB, "footprint_mb": r.footprintStartMB, "target_mb": Double(target) / Mem.mb])

        var blocks: [UnsafeMutableRawPointer] = []
        var total: Int64 = 0
        var seed: UInt64 = 0x9E3779B97F4A7C15
        while true {
            // The limit can move while the app runs, so the headroom is read again before every
            // block: stop when one more block would leave less than the reserve.
            let availNow = Int64(Mem.available())
            if total + Int64(Self.blockBytes) > target {
                r.stopReason = "start target reached (available at start minus the reserve)"
                break
            }
            if availNow - Int64(Self.blockBytes) < Self.reserveBytes {
                r.stopReason = "reserve reached early: the available memory fell during the test"
                break
            }
            note("attempt block=\(blocks.count + 1) total_before_mb=\(fmt(Double(total) / Mem.mb, 0)) avail_mb=\(fmt(Double(availNow) / Mem.mb))")
            let p = UnsafeMutableRawPointer.allocate(byteCount: Self.blockBytes, alignment: 16384)
            // Write every word with pseudo-random data: every page is dirtied and the memory
            // compressor cannot shrink it.
            let words = p.bindMemory(to: UInt64.self, capacity: Self.blockBytes / 8)
            var x = seed
            for i in 0..<(Self.blockBytes / 8) {
                x ^= x << 13
                x ^= x >> 7
                x ^= x << 17
                words[i] = x
            }
            seed = x
            blocks.append(p)
            total += Int64(Self.blockBytes)
            let avail = Double(Mem.available()) / Mem.mb
            let fp = Double(Mem.footprint()) / Mem.mb
            let totalMB = Double(total) / Mem.mb
            let line = "block=\(blocks.count) total_mb=\(fmt(totalMB, 0)) avail_mb=\(fmt(avail)) footprint_mb=\(fmt(fp)) sum_mb=\(fmt(avail + fp))"
            note(line)
            ProbeLog.shared.add("memtest_block", ["block": blocks.count, "total_mb": totalMB, "available_mb": avail, "footprint_mb": fp])
            if fp > r.peakFootprintMB {
                r.peakFootprintMB = fp
                r.availableAtPeakMB = avail
            }
            r.allocatedMB = totalMB
            progress(line)
        }
        for p in blocks { p.deallocate() }
        let after = Double(Mem.footprint()) / Mem.mb
        note("finished allocated_mb=\(fmt(r.allocatedMB, 0)) peak_footprint_mb=\(fmt(r.peakFootprintMB)) footprint_after_free_mb=\(fmt(after)) stop=\(r.stopReason)")
        ProbeLog.shared.add("memtest_finished", ["allocated_mb": r.allocatedMB, "peak_footprint_mb": r.peakFootprintMB,
                                                 "stop_reason": r.stopReason,
                                                 "available_at_peak_mb": r.availableAtPeakMB, "footprint_after_free_mb": after])
        lock.lock()
        try? handle?.close()
        handle = nil
        lock.unlock()
        return r
    }
}
