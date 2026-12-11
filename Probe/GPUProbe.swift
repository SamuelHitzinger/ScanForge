import Foundation
import Metal
import QuartzCore
import simd

// Must match the struct layouts in Stereo.metal.
struct GenParams {
    var width: UInt32
    var height: UInt32
    var maskA: Float
    var maskB: Float
}

struct StereoParams {
    var width: UInt32
    var height: UInt32
    var hypotheses: UInt32
    var iteration: UInt32
    var radius: Int32
    var step: Int32
    var numSources: UInt32
    var sigmaSpatial: Float
    var sigmaColor: Float
    var depthMin: Float
    var depthMax: Float
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
    var originY: UInt32
}

struct SourceCam {
    var A: simd_float3x3
    var b: SIMD3<Float>
}

/// Rate measurement of one run (a burst or one sustained round).
struct RunResult {
    var label = ""
    var seconds = 0.0
    var evalsPerBuffer = 0.0   // mean over the completed buffers
    var buffers = 0
    var errors = 0
    var gpuSeconds = 0.0
    var wallSeconds = 0.0
    var evals = 0.0            // sum over the completed buffers
    /// Evaluations per second of GPU busy time (sum of gpuEndTime - gpuStartTime).
    var gpuRate: Double { gpuSeconds > 0 ? evals / gpuSeconds : .nan }
    /// Evaluations per second of wall-clock time (includes gaps between command buffers).
    var wallRate: Double { wallSeconds > 0 ? evals / wallSeconds : .nan }
    var first30Wall = Double.nan
    var last30Wall = Double.nan
    var minWindowWall = Double.nan
    var first30Gpu = Double.nan
    var last30Gpu = Double.nan
    var worstThermal = ProcessInfo.ThermalState.nominal
    var samples: [[String: Any]] = []
    /// Set when the run ended early (stopped, left the foreground, GPU failure): not a valid trial.
    var stopReason: String?
    var firstError: String?

    var json: [String: Any] {
        ["label": label, "seconds": seconds, "evals_per_buffer": evalsPerBuffer, "buffers": buffers,
         "errors": errors, "gpu_seconds": gpuSeconds, "wall_seconds": wallSeconds, "evals": evals,
         "gpu_rate_per_s": gpuRate, "wall_rate_per_s": wallRate,
         "first30_wall_rate": first30Wall, "last30_wall_rate": last30Wall, "min5s_wall_rate": minWindowWall,
         "first30_gpu_rate": first30Gpu, "last30_gpu_rate": last30Gpu,
         "worst_thermal": thermalName(worstThermal), "samples": samples,
         "valid": stopReason == nil && errors == 0, "stop_reason": stopReason ?? NSNull(),
         "first_error": firstError ?? NSNull()]
    }
}

struct DoneBuffer {
    var wallEnd: Double
    var gpu: Double
    var evals: Double
    var ok: Bool
    var error: String?
}

/// Why a run must end early. Set from any thread (Stop button, app leaving the foreground,
/// a failed command buffer); the first reason is kept. Read by the submit loop.
final class StopToken: @unchecked Sendable {
    private let lock = NSLock()
    private var value: String?

    var reason: String? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    var isSet: Bool { reason != nil }

    func set(_ why: String) {
        lock.lock()
        if value == nil { value = why }
        lock.unlock()
    }

    func clear() {
        lock.lock()
        value = nil
        lock.unlock()
    }
}

/// Hands out bands of image rows, top to bottom over the masked rows, again and again.
final class BandCursor {
    let top: Int
    let bottom: Int
    let rows: Int
    private var y: Int

    init(top: Int, bottom: Int, rows: Int) {
        self.top = top
        self.bottom = max(bottom, top + 1)
        self.rows = max(1, rows)
        y = top
    }

    func next() -> (originY: Int, rows: Int) {
        if y >= bottom { y = top }
        let origin = y
        let n = min(rows, bottom - y)
        y += n
        return (origin, n)
    }
}

/// Completed command buffers, appended from Metal's completion handlers under a lock.
final class DoneBox: @unchecked Sendable {
    var items: [DoneBuffer] = []
}

final class GPUProbe {
    static let width = 1600
    static let height = 1200
    static let numSources = 5
    static let radius: Int32 = 5

    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let genPSO: MTLComputePipelineState
    private let stereoPSO: MTLComputePipelineState
    private let samplePSO: MTLComputePipelineState
    private let ref: MTLTexture
    private let src: MTLTexture
    private let mask: MTLTexture
    private let cost: MTLTexture
    private let hyp: MTLTexture
    private let sampleOut: MTLTexture
    private let camBuffer: MTLBuffer
    private let base: StereoParams
    private(set) var maskedPixels = 0
    /// maskedPrefix[y] = masked pixels in rows 0 ..< y.
    private(set) var maskedPrefix: [Int] = []
    /// First masked row, and one past the last masked row.
    private(set) var maskTop = 0
    private(set) var maskBottom = GPUProbe.height

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let lib = device.makeDefaultLibrary()
        else { throw NSError(domain: "probe", code: 1, userInfo: [NSLocalizedDescriptionKey: "Metal unavailable"]) }
        self.device = device
        self.queue = queue
        func pso(_ name: String) throws -> MTLComputePipelineState {
            guard let f = lib.makeFunction(name: name) else {
                throw NSError(domain: "probe", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing kernel \(name)"])
            }
            return try device.makeComputePipelineState(function: f)
        }
        genPSO = try pso("gen_images")
        stereoPSO = try pso("stereo_eval")
        samplePSO = try pso("sample_only")

        let w = Self.width, h = Self.height
        func tex(_ fmt: MTLPixelFormat, array: Int = 0, shared: Bool = false) -> MTLTexture {
            let d = MTLTextureDescriptor()
            d.textureType = array > 0 ? .type2DArray : .type2D
            d.pixelFormat = fmt
            d.width = w
            d.height = h
            if array > 0 { d.arrayLength = array }
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = shared ? .shared : .private
            return device.makeTexture(descriptor: d)!
        }
        ref = tex(.r8Unorm)
        src = tex(.r8Unorm, array: Self.numSources)
        mask = tex(.r8Unorm, shared: true)
        cost = tex(.r32Float)
        hyp = tex(.rgba16Float)
        sampleOut = tex(.r32Float)

        // Reference camera: 1600 x 1200, f = 1400 px; object at 0.35...0.65 m.
        let fx: Float = 1400, cx: Float = Float(w - 1) / 2, cy: Float = Float(h - 1) / 2
        let K = simd_float3x3(columns: (SIMD3(fx, 0, 0), SIMD3(0, fx, 0), SIMD3(cx, cy, 1)))
        let Kinv = K.inverse
        let d0: Float = 0.5
        // Source camera centres (metres, reference frame), all looking at the object centre:
        // small baselines of 5 to 9.5 cm, i.e. 6 to 11 degrees at 0.5 m.
        let centres: [SIMD3<Float>] = [SIMD3(0.06, 0, 0), SIMD3(-0.06, 0, 0), SIMD3(0, 0.05, 0),
                                       SIMD3(0, -0.05, 0), SIMD3(0.09, 0.03, 0)]
        var cams: [SourceCam] = []
        var srcToRef: [simd_float3x3] = []
        let target = SIMD3<Float>(0, 0, d0)
        let nFront = SIMD3<Float>(0, 0, 1)
        for c in centres {
            let fwd = simd_normalize(target - c)
            let camToRef = simd_float3x3(simd_quatf(from: SIMD3(0, 0, 1), to: fwd))
            let R = camToRef.transpose
            let t = -(R * c)
            let A = K * R * Kinv
            let b = K * t
            cams.append(SourceCam(A: A, b: b))
            // Fronto-parallel plane Z = d0: H = K (R + t n^T / d0) K^-1 maps reference -> source.
            let outer = simd_float3x3(columns: (t * nFront.x / d0, t * nFront.y / d0, t * nFront.z / d0))
            let Hfront = K * (R + outer) * Kinv
            srcToRef.append(Hfront.inverse)
        }
        camBuffer = device.makeBuffer(bytes: cams, length: MemoryLayout<SourceCam>.stride * cams.count)!

        base = StereoParams(width: UInt32(w), height: UInt32(h), hypotheses: 8, iteration: 0,
                            radius: Self.radius, step: 2, numSources: UInt32(Self.numSources),
                            sigmaSpatial: Float(Self.radius), sigmaColor: 0.2,
                            depthMin: 0.35, depthMax: 0.65, fx: fx, fy: fx, cx: cx, cy: cy, originY: 0)

        // Generate the images on the GPU. Ellipse with 40 % of the image area:
        // pi * a * b = 0.4 * w * h with a = s * w / 2, b = s * h / 2 -> s = sqrt(1.6 / pi).
        let s = Float((1.6 / Double.pi).squareRoot())
        var g = GenParams(width: UInt32(w), height: UInt32(h), maskA: s * Float(w) / 2, maskB: s * Float(h) / 2)
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(genPSO)
        enc.setTexture(ref, index: 0)
        enc.setTexture(src, index: 1)
        enc.setTexture(mask, index: 2)
        enc.setTexture(cost, index: 3)
        enc.setBytes(&g, length: MemoryLayout<GenParams>.stride, index: 0)
        enc.setBytes(srcToRef, length: MemoryLayout<simd_float3x3>.stride * srcToRef.count, index: 1)
        let genW = genPSO.threadExecutionWidth
        let genH = max(1, min(8, genPSO.maxTotalThreadsPerThreadgroup / genW))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1 + Self.numSources),
                            threadsPerThreadgroup: MTLSize(width: genW, height: genH, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw e }

        var bytes = [UInt8](repeating: 0, count: w * h)
        mask.getBytes(&bytes, bytesPerRow: w, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        var prefix = [Int](repeating: 0, count: h + 1)
        var top = -1, bottom = 0
        for y in 0..<h {
            var n = 0
            let row = y * w
            for x in 0..<w where bytes[row + x] > 127 { n += 1 }
            prefix[y + 1] = prefix[y] + n
            if n > 0 {
                if top < 0 { top = y }
                bottom = y + 1
            }
        }
        maskedPrefix = prefix
        maskedPixels = prefix[h]
        maskTop = max(0, top)
        maskBottom = bottom > maskTop ? bottom : h
    }

    /// Masked pixels in the band of `rows` rows starting at `originY`.
    func maskedPixels(originY: Int, rows: Int) -> Int {
        let y0 = max(0, min(Self.height, originY))
        let y1 = max(y0, min(Self.height, originY + rows))
        return maskedPrefix[y1] - maskedPrefix[y0]
    }

    /// Rows per command buffer so that one buffer takes about `target` seconds of GPU time.
    /// A command buffer that runs for seconds can be aborted by the system and gives coarse
    /// timing, so the image is worked through in bands. Measured on 32 rows at the mask's
    /// widest part (the second of two runs, so pipeline warm-up is not counted).
    func calibrateRows(hypotheses: Int, step: Int32, target: Double = 0.15) -> (rows: Int, probeSeconds: Double) {
        let span = max(8, maskBottom - maskTop)
        let probeRows = min(32, span)
        let y = max(maskTop, (maskTop + maskBottom) / 2 - probeRows / 2)
        var t = 0.0
        for i in 0..<2 {
            guard let cb = queue.makeCommandBuffer() else { break }
            encodeStereo(cb, hypotheses: hypotheses, step: step, iteration: UInt32(1_000_000 + i), originY: y, rows: probeRows)
            cb.commit()
            cb.waitUntilCompleted()
            t = cb.status == .completed ? cb.gpuEndTime - cb.gpuStartTime : 0
        }
        guard t > 0 else { return (min(8, span), t) }
        let wanted = Int((Double(probeRows) * target / t).rounded())
        return (max(4, min(span, wanted)), t)
    }

    private func threadgroup(_ pso: MTLComputePipelineState) -> MTLSize {
        let tw = pso.threadExecutionWidth
        return MTLSize(width: tw, height: max(1, min(8, pso.maxTotalThreadsPerThreadgroup / tw)), depth: 1)
    }

    func taps(step: Int32) -> Int {
        let n = Int(2 * Self.radius / step) + 1
        return n * n
    }

    func encodeStereo(_ cb: MTLCommandBuffer, hypotheses: Int, step: Int32, iteration: UInt32,
                      originY: Int, rows: Int) {
        var p = base
        p.hypotheses = UInt32(hypotheses)
        p.step = step
        p.iteration = iteration
        p.originY = UInt32(originY)
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(stereoPSO)
        enc.setTexture(ref, index: 0)
        enc.setTexture(src, index: 1)
        enc.setTexture(mask, index: 2)
        enc.setTexture(cost, index: 3)
        enc.setTexture(hyp, index: 4)
        enc.setBytes(&p, length: MemoryLayout<StereoParams>.stride, index: 0)
        enc.setBuffer(camBuffer, offset: 0, index: 1)
        enc.dispatchThreads(MTLSize(width: Self.width, height: max(1, rows), depth: 1),
                            threadsPerThreadgroup: threadgroup(stereoPSO))
        enc.endEncoding()
    }

    func encodeSampling(_ cb: MTLCommandBuffer) {
        var p = base
        p.step = 2
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(samplePSO)
        enc.setTexture(src, index: 0)
        enc.setTexture(sampleOut, index: 1)
        enc.setBytes(&p, length: MemoryLayout<StereoParams>.stride, index: 0)
        enc.setBuffer(camBuffer, offset: 0, index: 1)
        enc.dispatchThreads(MTLSize(width: Self.width, height: Self.height, depth: 1),
                            threadsPerThreadgroup: threadgroup(samplePSO))
        enc.endEncoding()
    }

    /// Commits command buffers back to back (two in flight) for `seconds`, timing each with
    /// gpuStartTime / gpuEndTime. `encode` fills one buffer and returns the evaluations in it.
    /// Every `sampleInterval` seconds it records the window's rates and the thermal state and
    /// calls `tick(elapsed, sample)`.
    func run(label: String, seconds: Double, sampleInterval: Double, stop: StopToken,
             tick: (Double, [String: Any]) -> Void,
             encode: (MTLCommandBuffer, UInt32) -> Double) -> RunResult {
        let lock = NSLock()
        let box = DoneBox()
        let inflight = DispatchSemaphore(value: 2)
        var r = RunResult()
        r.label = label
        r.seconds = seconds
        r.worstThermal = ProcessInfo.processInfo.thermalState

        let start = CACurrentMediaTime()
        var nextSample = sampleInterval
        var lastSampleT = 0.0
        var consumed = 0
        var windowWallRates: [Double] = []
        var iteration: UInt32 = 0

        func sample(_ now: Double) {
            lock.lock()
            let fresh = Array(box.items[consumed...])
            consumed = box.items.count
            lock.unlock()
            let good = fresh.filter { $0.ok }
            let n = Double(good.count)
            let ev = good.reduce(0) { $0 + $1.evals }
            let gpu = good.reduce(0) { $0 + $1.gpu }
            let span = max(now - lastSampleT, 1e-6)
            let wallRate = ev / span
            let gpuRate = gpu > 0 ? ev / gpu : Double.nan
            let thermal = ProcessInfo.processInfo.thermalState
            if thermal.rawValue > r.worstThermal.rawValue { r.worstThermal = thermal }
            if span >= sampleInterval * 0.9 { windowWallRates.append(wallRate) }
            let s: [String: Any] = ["t_s": now, "span_s": span, "wall_rate_per_s": wallRate, "gpu_rate_per_s": gpuRate,
                                    "gpu_busy": gpu / span, "buffers": Int(n), "failed_buffers": fresh.count - good.count,
                                    "thermal": thermalName(thermal)]
            r.samples.append(s)
            lastSampleT = now
            tick(now, s)
        }

        while CACurrentMediaTime() - start < seconds && !stop.isSet {
            inflight.wait()
            // Stop may have been set while waiting for a free slot: submit nothing more.
            if stop.isSet { inflight.signal(); break }
            guard let cb = queue.makeCommandBuffer() else {
                inflight.signal()
                stop.set("Metal gave no command buffer")
                break
            }
            let bufferEvals = encode(cb, iteration)
            iteration &+= 1
            cb.addCompletedHandler { cb in
                let ok = cb.status == .completed
                var failure: String?
                if !ok {
                    failure = cb.error.map { $0.localizedDescription } ?? "status \(cb.status.rawValue)"
                    // One failed buffer makes the trial invalid: stop submitting.
                    stop.set("a GPU command buffer failed: \(failure ?? "")")
                }
                let d = DoneBuffer(wallEnd: CACurrentMediaTime() - start, gpu: cb.gpuEndTime - cb.gpuStartTime,
                                   evals: bufferEvals, ok: ok, error: failure)
                lock.lock()
                box.items.append(d)
                lock.unlock()
                inflight.signal()
            }
            cb.commit()
            let now = CACurrentMediaTime() - start
            if now >= nextSample {
                sample(now)
                nextSample += sampleInterval
            }
        }
        // Drain the command buffers still in flight.
        inflight.wait(); inflight.wait()
        inflight.signal(); inflight.signal()
        let end = CACurrentMediaTime() - start
        sample(end)

        lock.lock()
        let all = box.items
        lock.unlock()
        let ok = all.filter { $0.ok }
        r.buffers = ok.count
        r.errors = all.count - ok.count
        r.firstError = all.first { !$0.ok }?.error
        r.stopReason = stop.reason
        r.gpuSeconds = ok.reduce(0) { $0 + $1.gpu }
        r.evals = ok.reduce(0) { $0 + $1.evals }
        r.evalsPerBuffer = ok.isEmpty ? 0 : r.evals / Double(ok.count)
        r.wallSeconds = end
        if end >= 60 {
            let first = ok.filter { $0.wallEnd <= 30 }
            let last = ok.filter { $0.wallEnd >= end - 30 }
            let fe = first.reduce(0) { $0 + $1.evals }, le = last.reduce(0) { $0 + $1.evals }
            r.first30Wall = fe / 30
            r.last30Wall = le / 30
            let fg = first.reduce(0) { $0 + $1.gpu }, lg = last.reduce(0) { $0 + $1.gpu }
            r.first30Gpu = fg > 0 ? fe / fg : .nan
            r.last30Gpu = lg > 0 ? le / lg : .nan
        }
        r.minWindowWall = windowWallRates.min() ?? .nan
        return r
    }
}
