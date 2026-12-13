import Darwin
import Foundation
import os

enum Mem {
    static let mb = 1024.0 * 1024.0

    /// Bytes this app can still dirty before it reaches its memory limit (iOS 13+). macOS has
    /// no such limit and no such call: 0 there (see `availableOrNil`).
    static func available() -> UInt64 {
        #if os(iOS)
        return UInt64(os_proc_available_memory())
        #else
        return 0
        #endif
    }

    static func availableOrNil() -> UInt64? {
        #if os(iOS)
        return UInt64(os_proc_available_memory())
        #else
        return nil
        #endif
    }

    private static func vmInfo() -> (info: task_vm_info_data_t, count: mach_msg_type_number_t)? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? (info, count) : nil
    }

    /// phys_footprint from task_vm_info: what the system counts against the app's limit.
    static func footprint() -> UInt64 {
        vmInfo()?.info.phys_footprint ?? 0
    }

    /// The kernel's own high-water mark of phys_footprint over the process lifetime
    /// (task_vm_info.ledger_phys_footprint_peak, revision 3 of the struct), or nil if the
    /// kernel did not fill that field. Exact, but only for the whole process so far.
    static func lifetimePeakFootprint() -> UInt64? {
        guard let v = vmInfo(),
              let offset = MemoryLayout<task_vm_info_data_t>.offset(of: \task_vm_info_data_t.ledger_phys_footprint_peak)
        else { return nil }
        let needed = (offset + MemoryLayout<Int64>.size) / MemoryLayout<integer_t>.size
        guard Int(v.count) >= needed, v.info.ledger_phys_footprint_peak > 0 else { return nil }
        return UInt64(v.info.ledger_phys_footprint_peak)
    }

    static func modelIdentifier() -> String {
        #if os(macOS)
        var size = 0
        sysctlbyname("hw.model", nil, &size, nil, 0)
        var buf = [CChar](repeating: 0, count: max(1, size))
        sysctlbyname("hw.model", &buf, &size, nil, 0)
        return String(cString: buf)
        #else
        var u = utsname()
        uname(&u)
        return withUnsafeBytes(of: u.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
        #endif
    }

    static func osVersion() -> String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
    }
}

/// Samples phys_footprint (and on iOS os_proc_available_memory) about 20 times a second on a
/// background queue and keeps, per open window (one per step, or per model load), the value
/// at the start, the sampled peak, the minimum available and the memory warnings. The
/// sampled peak is a LOWER BOUND of the true peak: a spike shorter than the 50 ms interval
/// is missed. The kernel's lifetime peak is logged beside it; when it rose during the window
/// it is the window's true peak.
final class MemorySampler {
    static let shared = MemorySampler()
    static let intervalS = 0.05

    private struct Window {
        var startFP: UInt64
        var peakFP: UInt64
        var peakAtS: Double
        var minAvail: UInt64?
        var warnings = 0
        var samples = 0
        var startLifetimePeak: UInt64?
        var startT: Double
    }

    private let lock = NSLock()
    private var windows: [Int: Window] = [:]
    private var nextID = 1
    private var timer: DispatchSourceTimer?
    private let queue = DispatchQueue(label: "probe.memsampler", qos: .userInitiated)

    func start() {
        lock.lock()
        defer { lock.unlock() }
        guard timer == nil else { return }
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now() + Self.intervalS, repeating: Self.intervalS, leeway: .milliseconds(5))
        t.setEventHandler { [weak self] in self?.tick() }
        t.resume()
        timer = t
    }

    private func tick() {
        let fp = Mem.footprint()
        let avail = Mem.availableOrNil()
        let t = clockNow()
        lock.lock()
        for (id, var w) in windows {
            w.samples += 1
            if fp > w.peakFP {
                w.peakFP = fp
                w.peakAtS = t - w.startT
            }
            if let a = avail { w.minAvail = min(w.minAvail ?? a, a) }
            windows[id] = w
        }
        lock.unlock()
    }

    func noteWarning() {
        lock.lock()
        for id in windows.keys { windows[id]!.warnings += 1 }
        lock.unlock()
    }

    /// Opens a window; returns its id for `end`.
    func begin() -> Int {
        let fp = Mem.footprint()
        let w = Window(startFP: fp, peakFP: fp, peakAtS: 0, minAvail: Mem.availableOrNil(),
                       startLifetimePeak: Mem.lifetimePeakFootprint(), startT: clockNow())
        lock.lock()
        let id = nextID
        nextID += 1
        windows[id] = w
        lock.unlock()
        return id
    }

    /// Closes a window and returns its figures in MB (MiB, as the older logs).
    func end(_ id: Int) -> [String: Any] {
        let fp = Mem.footprint()
        let avail = Mem.availableOrNil()
        let lifetime = Mem.lifetimePeakFootprint()
        lock.lock()
        let w = windows.removeValue(forKey: id)
        lock.unlock()
        guard var w else { return ["error": "no such memory window"] }
        if fp > w.peakFP { w.peakFP = fp; w.peakAtS = clockNow() - w.startT }
        if let a = avail { w.minAvail = min(w.minAvail ?? a, a) }
        var r: [String: Any] = [
            "start_mb": Double(w.startFP) / Mem.mb,
            "peak_sampled_mb": Double(w.peakFP) / Mem.mb,
            "peak_at_s": w.peakAtS,
            "end_mb": Double(fp) / Mem.mb,
            "warnings": w.warnings,
            "samples": w.samples,
            "seconds": clockNow() - w.startT,
            "peak_note": "phys_footprint sampled every 50 ms: the sampled peak is a lower bound of the true peak",
        ]
        r["min_available_mb"] = w.minAvail.map { Double($0) / Mem.mb } ?? NSNull()
        if let lifetime {
            r["lifetime_peak_mb"] = Double(lifetime) / Mem.mb
            // If the process's all-time peak rose during the window, that new peak happened in
            // it: the window's exact peak.
            if let s = w.startLifetimePeak {
                r["lifetime_peak_rose"] = lifetime > s
                if lifetime > s { r["peak_exact_mb"] = Double(lifetime) / Mem.mb }
            }
        }
        return r
    }
}

#if canImport(UIKit)
import UIKit
#endif

/// Screen and power state for the logs: brightness and idle timer (iOS only; nil on the Mac),
/// Low Power Mode. Reads UIKit on the main thread.
enum DeviceState {
    static func snapshot() -> [String: Any] {
        var r: [String: Any] = ["low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled]
        #if os(iOS)
        let read: () -> (Double, Bool) = {
            MainActor.assumeIsolated { (Double(UIScreen.main.brightness), UIApplication.shared.isIdleTimerDisabled) }
        }
        let (b, idle) = Thread.isMainThread ? read() : DispatchQueue.main.sync(execute: read)
        r["brightness"] = b
        r["idle_timer_disabled"] = idle
        #else
        r["brightness"] = NSNull()
        r["idle_timer_disabled"] = NSNull()
        #endif
        return r
    }
}
