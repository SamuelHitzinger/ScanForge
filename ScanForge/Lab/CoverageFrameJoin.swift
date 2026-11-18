import Foundation

/// A bounded exact-PTS join for asynchronous segmentation and writer-admitted RGB-D.
/// The caller serializes access. A result alone can never admit an unrecorded frame.
struct CoverageFrameJoin<Frame, Result> {
    struct Pair {
        let time: Double
        let frame: Frame
        let result: Result
    }
    private struct Pending {
        let time: Double
        var frame: Frame?
        var result: Result?
    }
    private var pending: [Pending] = []
    private var lastScheduled = -Double.infinity
    private var lastConsumed = -Double.infinity
    private(set) var expired = 0
    private(set) var superseded = 0
    private(set) var unmatched = 0
    var count: Int { pending.count }
    static var maximumCount: Int { 8 }
    static var maximumAge: Double { 0.75 }

    mutating func schedule(at time: Double) {
        guard time.isFinite, time > lastScheduled else { return }
        lastScheduled = time
        prune(at: time)
        pending.append(Pending(time: time))
        if pending.count > Self.maximumCount {
            expired += pending.count - Self.maximumCount
            pending.removeFirst(pending.count - Self.maximumCount)
        }
    }

    func contains(_ time: Double) -> Bool {
        time.isFinite && pending.contains { abs($0.time - time) <= 1e-6 }
    }

    mutating func attach(frame: Frame, at time: Double) {
        guard let i = index(time) else { unmatched += 1; return }
        // Keep the first admitted, calibrated frame. A later depth callback must
        // not silently replace the sample associated with an inference input.
        if pending[i].frame == nil { pending[i].frame = frame }
    }

    mutating func attach(result: Result, at time: Double) {
        guard let i = index(time) else { unmatched += 1; return }
        if pending[i].result == nil { pending[i].result = result }
    }

    mutating func takeReady() -> Pair? {
        guard let i = pending.firstIndex(where: { $0.frame != nil && $0.result != nil }),
              let frame = pending[i].frame, let result = pending[i].result else { return nil }
        let pair = Pair(time: pending[i].time, frame: frame, result: result)
        superseded += i
        pending.removeFirst(i + 1)
        lastConsumed = pair.time
        return pair
    }

    mutating func prune(at time: Double) {
        guard time.isFinite else { return }
        let before = pending.count
        pending.removeAll { time - $0.time > Self.maximumAge }
        expired += before - pending.count
    }

    mutating func clear() { pending.removeAll() }

    private func index(_ time: Double) -> Int? {
        guard time.isFinite, time > lastConsumed else { return nil }
        return pending.firstIndex { abs($0.time - time) <= 1e-6 }
    }
}
