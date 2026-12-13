import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation

/// `edgetam[:units=gpu+all+ane][:floor=1][:iters=50][:warmup=3][:seconds=60][:memenc=0][:sustained=1]`
/// `edgetam:mix=ane.ane.ane.gpu+gpu.gpu.gpu.ane[:seconds=60][:rate=5]`
///
/// Times the four-model EdgeTAM video port (server/scripts/edgetam/edgetam_contract.json;
/// AhmadYarAI/EdgeTAM-CoreML-Video @ 6bfdd47) the way ScanForge's LiveSegmenter runs it.
/// It times the models, NOT mask quality: the image is synthetic and the masks are not looked at.
///
/// 1. Per compute-unit setting (`units`, default cpuAndGPU, all, cpuAndNeuralEngine; with
///    `floor=1` also cpuOnly for the image encoder alone): load report of each model (store
///    source, compile, first and second load, compute plan, first prediction); a seed chain
///    (encoder, initializer with one point, memory encoder) gives real tensors; the propagator
///    then fills the memory bank (six recent memories, full bank); then each model `iters`
///    times after `warmup`, with inputs chained from real outputs as the tracker does.
///    Reported per model: prediction time, and the caller's time = packing inputs (resize of
///    a 1920 x 1440 frame for the encoder, building the memory bank for the propagator) +
///    prediction + reading the outputs into Swift arrays.
/// 2. On the fastest setting that worked (encoder + propagator, caller time) and on
///    cpuAndGPU if that is another one: `seconds` of tracked frames back to back, as the
///    tracker runs them after the seed: resize, encoder, memory bank, propagator, read
///    outputs, commit memory (the propagator returns the frame's memory itself; the separate
///    memory encoder runs only at the seed in LiveSegmenter; `memenc=1` adds it per frame as
///    an upper bound). Frames per second and thermal state every 5 s; first and last 30 s and
///    the worst 5 s window, as the sustained stereo run.
/// 3. `mix=<enc>.<ini>.<mem>.<prop>` (several joined by +; each cpu, gpu, ane or all): per mix the
///    four models on their own units, then the same tracked-frames run as in 2 (seed, six fill
///    propagations, `seconds` of frames). Given without `units`, parts 1 and 2 are skipped.
/// Every tracked-frames run logs `fill_gate`: the gate values of the six fill propagations.
/// `rate=<Hz>` paces the tracked frames on a fixed grid of 1/rate s (sleep until the next grid
/// time; a frame that ends after it starts the next at once and counts in `late_frames`).
enum EdgeTAMBench {
    static let encoder = "EdgeTAMVideoImageEncoder"
    static let initializer = "EdgeTAMVideoInitializer"
    static let memoryEncoder = "EdgeTAMVideoMemoryEncoder"
    static let propagator = "EdgeTAMVideoPropagator"
    static let names = [encoder, initializer, memoryEncoder, propagator]
    static let note = "times the EdgeTAM models on a synthetic image with chained real tensors; says nothing about mask quality"

    static func def() -> StepDef {
        StepDef(name: "edgetam", limit: { spec in
            let units = max(1, spec.list("units", ["gpu", "all", "ane"]).count)
            let seconds = spec.double("seconds", 60)
            let mixes = Double(spec.list("mix", []).count)
            // Per mix: four loads (up to ~10 s each on the Neural Engine), seed, fill, frames.
            let mixPart = mixes * (80 + seconds)
            if mixes > 0 && spec.string("units") == nil { return 120 + mixPart }
            let sustained = spec.flag("sustained", true) ? 2 * (seconds + 40) : 0
            return 120 + 200 * Double(units) + (spec.flag("floor", true) ? 90 : 0) + sustained + mixPart
        }) { ctx in try Bench(ctx).run() }
    }
}

/// The memory bank of one tracked object, as LiveSegmenter keeps it.
final class TrackerState {
    struct Memory {
        var features: [Float16]   // 512 x 64
        var positions: [Float16]  // 512 x 64
        var pointer: [Float16]    // 256
    }

    var anchor: Memory?
    var recent: [Memory] = []
    var pointers: [[Float16]] = []
    var temporal: [Float16]?      // 7 x 64

    static func zeroMemory() -> Memory {
        Memory(features: [Float16](repeating: 0, count: 32768), positions: [Float16](repeating: 0, count: 32768),
               pointer: [Float16](repeating: 0, count: 256))
    }

    func commit(_ m: Memory) {
        recent.append(m)
        if recent.count > 6 { recent.removeFirst() }
        pointers.insert(m.pointer, at: 0)
        if pointers.count > 15 { pointers.removeLast() }
    }

    /// The propagator's memory inputs (edgetam_contract.json "memory"): seed in slot 0,
    /// recent memories right-aligned in slots 1...6, positions + temporal_positions[6 - slot],
    /// attention bias 0 for occupied tokens and -10000 for padding, rotary weight 1 for
    /// occupied slots, pointers seed first then newest first.
    func bank() throws -> [String: MLFeatureValue] {
        guard let anchor, let temporal, temporal.count == 448 else { throw ProbeError("no seed memory") }
        let spatial = try Tensor.make([1, 7, 512, 64]), positions = try Tensor.make([1, 7, 512, 64])
        let ptr = try Tensor.make([1, 16, 256]), bias = try Tensor.make([1, 1, 1, 3648], fill: -10_000)
        let rotary = try Tensor.make([1, 1792])
        var entries: [(Int, Memory)] = [(0, anchor)]
        for (i, m) in recent.enumerated() { entries.append((7 - recent.count + i, m)) }
        let pp = positions.dataPointer.assumingMemoryBound(to: Float16.self)
        let bp = bias.dataPointer.assumingMemoryBound(to: Float16.self)
        let rp = rotary.dataPointer.assumingMemoryBound(to: Float16.self)
        for (slot, m) in entries {
            Tensor.put(m.features, into: spatial, at: slot * 32768)
            let t = (6 - slot) * 64
            m.positions.withUnsafeBufferPointer { src in
                temporal.withUnsafeBufferPointer { tp in
                    for i in 0..<32768 { pp[slot * 32768 + i] = src[i] + tp[t + i % 64] }
                }
            }
            for i in 0..<512 { bp[slot * 512 + i] = 0 }
            for i in 0..<256 { rp[slot * 256 + i] = 1 }
        }
        for (slot, p) in ([anchor.pointer] + pointers).enumerated() where slot < 16 {
            Tensor.put(p, into: ptr, at: slot * 256)
            for i in 0..<4 { bp[3584 + slot * 4 + i] = 0 }
        }
        return ["spatial_bank": MLFeatureValue(multiArray: spatial), "spatial_positions": MLFeatureValue(multiArray: positions),
                "pointer_bank": MLFeatureValue(multiArray: ptr), "attention_bias": MLFeatureValue(multiArray: bias),
                "rotary_weight": MLFeatureValue(multiArray: rotary)]
    }
}

private final class Bench {
    typealias E = EdgeTAMBench

    /// Compute units per model: encoder, initializer, memory encoder, propagator.
    struct Mix {
        var enc: Units, ini: Units, mem: Units, prop: Units
        var isMix = false
        init(_ u: Units) { enc = u; ini = u; mem = u; prop = u }
        init?(arg: String) {
            let p = arg.split(separator: ".").map(String.init)
            guard p.count == 4, let a = Units(arg: p[0]), let b = Units(arg: p[1]), let c = Units(arg: p[2]),
                  let d = Units(arg: p[3]) else { return nil }
            enc = a; ini = b; mem = c; prop = d; isMix = true
        }
        static func short(_ u: Units) -> String { u.rawValue }
        var label: String {
            isMix ? "enc=\(Self.short(enc)) ini=\(Self.short(ini)) mem=\(Self.short(mem)) prop=\(Self.short(prop))" : enc.label
        }
        var names: [String] { [enc, ini, mem, prop].map { $0.label } }
    }

    struct ModelSet {
        var enc: MLModel?
        var ini: MLModel?
        var mem: MLModel?
        var prop: MLModel?
    }

    /// What one setting gave: caller medians in seconds, nil if that model failed.
    struct UnitResult {
        var units: Units
        var encCaller: Double?
        var propCaller: Double?
        var perFrame: Double? {
            guard let e = encCaller, let p = propCaller else { return nil }
            return e + p
        }
    }

    let ctx: StepContext
    let spec: StepSpec
    let ci = CIContext(options: [.cacheIntermediates: false])
    let source: CVPixelBuffer
    let log = ProbeLog.shared
    var records: [[String: Any]] = []
    var failures = 0
    var refused = 0
    var gateRejects = 0
    var gateReasons: [String: Int] = [:]      // why masks were rejected, since the last reset
    var gateFirst: [String: Any]?             // the values at the first rejection since the last reset
    var gateLast: [String: Any] = [:]         // the values of the last mask read
    var lastSeedErrors: [String] = []
    var lastSustainedNote = ""
    var lastSustainedValid = true

    init(_ ctx: StepContext) throws {
        self.ctx = ctx
        spec = ctx.spec
        // A camera-sized frame: the encoder's caller time includes the resize to 1024 x 1024.
        source = try PixelBuffers.make(width: 1920, height: 1440)
    }

    func record(_ event: String, _ fields: [String: Any]) {
        log.add(event, fields)
        var r = fields
        r["event"] = event
        records.append(r)
    }

    func run() throws -> StepResult {
        let mixArgs = spec.list("mix", [])
        var mixes: [Mix] = []
        for a in mixArgs {
            guard let m = Mix(arg: a) else { throw ProbeError("edgetam: bad mix '\(a)'; use <enc>.<ini>.<mem>.<prop>, each cpu, gpu, ane or all") }
            mixes.append(m)
        }
        let mixOnly = !mixes.isEmpty && spec.string("units") == nil
        let (units, bad) = Units.parse(mixOnly ? [] : spec.list("units", ["gpu", "all", "ane"]))
        guard bad.isEmpty, mixOnly || !units.isEmpty else { throw ProbeError("edgetam: unknown units \(bad); use cpu, gpu, ane, all") }
        let iters = spec.int("iters", 50), warmup = spec.int("warmup", 3)
        let floor = spec.flag("floor", true) && !units.contains(.cpu) && !mixOnly
        let seconds = spec.double("seconds", 60)
        let rate = spec.double("rate", 0)
        let memenc = spec.flag("memenc", false)
        record("edgetam_start", ["units": units.map { $0.label }, "iters": iters, "warmup": warmup, "floor_cpu_encoder": floor,
                                 "seconds": seconds, "memenc": memenc, "note": E.note, "mixes": mixes.map { $0.label },
                                 "thermal": thermalName(ProcessInfo.processInfo.thermalState)])
        // Compile (or find) all four first, so compile time is not inside any load figure.
        for n in E.names {
            ctx.status("EdgeTAM: preparing \(n)")
            do { _ = try ModelStore.shared.prepare(n) } catch { failures += 1 }
        }

        var results: [UnitResult] = []
        for u in units {
            if ctx.stopped { break }
            results.append(timeSetting(u, iters: iters, warmup: warmup))
        }
        if floor && !ctx.stopped {
            ctx.status("EdgeTAM: cpuOnly floor, image encoder")
            let (m, _) = ModelStore.shared.loadReport(E.encoder, units: .cpu, label: "edgetam floor") { m in
                try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: try self.resized())])
            }
            if let m { _ = timeEncoder(m, .cpu, iters: iters, warmup: warmup) } else { refused += 1 }
        }

        let estimates = results.map { r -> [String: Any] in
            ["units": r.units.label, "encoder_caller_ms": (r.encCaller ?? .nan) * 1000,
             "propagator_caller_ms": (r.propCaller ?? .nan) * 1000, "per_frame_ms": (r.perFrame ?? .nan) * 1000]
        }
        let working = results.filter { $0.perFrame != nil }
        let fastest = working.min { $0.perFrame! < $1.perFrame! }
        if fastest == nil && !mixOnly { failures += 1 }   // no setting ran both encoder and propagator
        var sustainedRuns: [Units] = []
        if spec.flag("sustained", true), !mixOnly, let f = fastest {
            sustainedRuns.append(f.units)
            if f.units != .gpu, working.contains(where: { $0.units == .gpu }) { sustainedRuns.append(.gpu) }
        }
        record("edgetam_choice", ["estimates": estimates, "fastest": fastest?.units.label ?? NSNull(),
                                  "sustained_on": sustainedRuns.map { $0.label }])
        var summary: [String] = []
        for u in sustainedRuns where !ctx.stopped {
            lastSustainedValid = false
            if let fps = sustained(Mix(u), seconds: seconds, memenc: memenc, rate: rate) { summary.append("\(u.label) \(fmt(fps, 1)) fps\(lastSustainedNote)") }
            // A back-to-back run that did not run as meant (seed failed, a call failed, no frame)
            // is a failure of the step, unless the step was stopped from outside.
            if !lastSustainedValid && !ctx.stopped { failures += 1 }
        }
        for m in mixes where !ctx.stopped {
            lastSustainedValid = false
            if let fps = sustained(m, seconds: seconds, memenc: memenc, rate: rate) { summary.append("\(m.label) \(fmt(fps, 1)) fps\(lastSustainedNote)") }
            if !lastSustainedValid && !ctx.stopped { failures += 1 }
        }
        record("edgetam_done", ["failures": failures, "refused": refused, "fastest": fastest?.units.label ?? NSNull(),
                                "note": E.note])
        ctx.writeJSON(["step": spec.raw, "contract_revision": "6bfdd4765e42508c7707566fff52e65add8b8e3a",
                       "note": E.note, "records": records], to: "edgetam-\(ctx.index).json")
        let best = fastest.map { "fastest \($0.units.label) \(fmt(($0.perFrame ?? .nan) * 1000, 1)) ms/frame (enc+prop, caller)" } ?? (mixOnly ? "mixes only" : "no setting ran encoder and propagator")
        return StepResult(message: "EdgeTAM: \(best); sustained: \(summary.isEmpty ? "none" : summary.joined(separator: ", "))"
                          + (refused > 0 ? "; \(refused) model/setting pairs refused (see model_load_failed)" : ""),
                          failures: failures, fields: ["refused": refused])
    }

    // MARK: One setting

    func loadSet(_ u: Units, label: String, plan: Bool) -> ModelSet { loadSet(Mix(u), label: label, plan: plan) }

    func loadSet(_ m: Mix, label: String, plan: Bool) -> ModelSet {
        var s = ModelSet()
        s.enc = ModelStore.shared.loadReport(E.encoder, units: m.enc, label: label, plan: plan).model
        s.ini = ModelStore.shared.loadReport(E.initializer, units: m.ini, label: label, plan: plan).model
        s.mem = ModelStore.shared.loadReport(E.memoryEncoder, units: m.mem, label: label, plan: plan).model
        s.prop = ModelStore.shared.loadReport(E.propagator, units: m.prop, label: label, plan: plan).model
        // A model that does not load on a setting is a logged result (model_load_failed), not
        // a failure of the step: the Neural Engine may refuse parts of these graphs.
        refused += [s.enc, s.ini, s.mem, s.prop].filter { $0 == nil }.count
        return s
    }

    func timeSetting(_ u: Units, iters: Int, warmup: Int) -> UnitResult {
        ctx.status("EdgeTAM: loading on \(u.label)")
        var result = UnitResult(units: u)
        let set = loadSet(u, label: "edgetam", plan: true)
        guard !ctx.stopped else { return result }
        ctx.status("EdgeTAM: seed and timing on \(u.label)")
        let state = TrackerState()
        let enc: [String: MLFeatureValue]
        do { enc = try seed(set, Mix(u), state) } catch {
            failures += 1
            record("edgetam_seed", ["units": u.label, "errors": ["seed: \(StepRunner.describe(error))"], "chained": false])
            return result
        }
        // Fill the bank to its steady state (six recent memories) with real propagator outputs.
        if let prop = set.prop {
            for _ in 0..<6 where !ctx.stopped {
                do { _ = try propagate(prop, enc, state) } catch { break }
            }
        } else {
            for _ in 0..<6 { state.commit(state.anchor ?? TrackerState.zeroMemory()) }
        }
        if let m = set.enc, !ctx.stopped { result.encCaller = timeEncoder(m, u, iters: iters, warmup: warmup) }
        if let m = set.ini, !ctx.stopped { _ = timeInitializer(m, u, enc, iters: iters, warmup: warmup) }
        if let m = set.mem, !ctx.stopped { _ = timeMemoryEncoder(m, u, enc, iters: iters, warmup: warmup) }
        if let m = set.prop, !ctx.stopped { result.propCaller = timePropagator(m, u, enc, state, iters: iters, warmup: warmup) }
        return result
    }

    /// Encoder outputs of the synthetic frame (real if the encoder ran on this setting, zeros
    /// of the contract's shapes otherwise), and the seed memory in `state`.
    func seed(_ set: ModelSet, _ u: Mix, _ state: TrackerState) throws -> [String: MLFeatureValue] {
        gateLast = [:]
        var errors: [String] = []
        var times: [String: Double] = [:]
        var enc: [String: MLFeatureValue] = [:]
        func zeros(_ shape: [Int]) throws -> MLFeatureValue {
            MLFeatureValue(multiArray: try Tensor.make(shape))
        }
        let encShapes: [String: [Int]] = ["raw_vision_features": [1, 256, 64, 64], "initial_vision_features": [1, 256, 64, 64],
                                          "high_res_feature_0": [1, 32, 256, 256], "high_res_feature_1": [1, 64, 128, 128]]
        if let m = set.enc {
            do {
                let image = try resized()
                let t0 = clockNow()
                let out = try m.prediction(from: try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: image)]))
                times["encoder_ms"] = (clockNow() - t0) * 1000
                for k in encShapes.keys {
                    guard let v = out.featureValue(for: k) else { throw ProbeError("encoder output \(k) missing") }
                    enc[k] = v
                }
            } catch { errors.append("encoder: \(StepRunner.describe(error))"); enc = [:] }
        }
        if enc.isEmpty {
            for (k, s) in encShapes { enc[k] = try zeros(s) }
            errors.append("encoder outputs replaced by zeros")
        }
        var highResMask = try zeros([1, 1, 1024, 1024])
        var objectScore = MLFeatureValue(multiArray: try Tensor.make([1, 1], fill: 1))
        var pointer = [Float16](repeating: 0, count: 256)
        if let m = set.ini {
            do {
                var f: [String: MLFeatureValue] = [:]
                for k in ["initial_vision_features", "high_res_feature_0", "high_res_feature_1"] { f[k] = enc[k] }
                for (k, v) in try promptInputs() { f[k] = v }
                let t0 = clockNow()
                let out = try m.prediction(from: try MLDictionaryFeatureProvider(dictionary: f))
                times["initializer_ms"] = (clockNow() - t0) * 1000
                guard let h = out.featureValue(for: "high_res_mask"), let s = out.featureValue(for: "object_score"),
                      let p = out.featureValue(for: "object_pointer")?.multiArrayValue else { throw ProbeError("initializer outputs missing") }
                highResMask = h
                objectScore = s
                pointer = Tensor.halves(p)
                gate(out)
            } catch { errors.append("initializer: \(StepRunner.describe(error))") }
        }
        var anchor = TrackerState.zeroMemory()
        anchor.pointer = pointer
        var temporal = [Float16](repeating: 0, count: 448)
        if let m = set.mem {
            do {
                let t0 = clockNow()
                let out = try m.prediction(from: try MLDictionaryFeatureProvider(dictionary: [
                    "raw_vision_features": enc["raw_vision_features"]!, "high_res_mask": highResMask, "object_score": objectScore]))
                times["memory_encoder_ms"] = (clockNow() - t0) * 1000
                guard let mf = out.featureValue(for: "memory_features")?.multiArrayValue,
                      let mp = out.featureValue(for: "memory_positions")?.multiArrayValue,
                      let tp = out.featureValue(for: "temporal_positions")?.multiArrayValue else { throw ProbeError("memory encoder outputs missing") }
                anchor.features = Tensor.halves(mf)
                anchor.positions = Tensor.halves(mp)
                temporal = Tensor.halves(tp)
                guard anchor.features.count == 32768, anchor.positions.count == 32768, temporal.count == 448 else {
                    throw ProbeError("memory encoder output shapes \(Tensor.shapeString(mf)), \(Tensor.shapeString(tp))")
                }
            } catch {
                errors.append("memory encoder: \(StepRunner.describe(error))")
                anchor = TrackerState.zeroMemory()
                anchor.pointer = pointer
                temporal = [Float16](repeating: 0, count: 448)
            }
        }
        state.anchor = anchor
        state.temporal = temporal
        lastSeedErrors = errors
        // mask_values: what the initializer's mask read as (empty if it did not run).
        var seedRec: [String: Any] = ["units": u.label, "times": times, "errors": errors,
                                      "chained": errors.isEmpty, "mask_values": gateLast]
        if u.isMix { seedRec["mix"] = u.names }
        record("edgetam_seed", seedRec)
        return enc
    }

    func promptInputs() throws -> [String: MLFeatureValue] {
        // One positive point at the frame centre: clamp(0.5 * 1024 - 0.5, 0, 1023).
        let coords = try Tensor.make([1, 1, 2])
        Tensor.set(coords, 0, 511.5)
        Tensor.set(coords, 1, 511.5)
        let labels = try MLMultiArray(shape: [1, 1], dataType: .int32)
        labels[0] = 1
        return ["point_coords": MLFeatureValue(multiArray: coords), "point_labels": MLFeatureValue(multiArray: labels)]
    }

    /// LiveSegmenter's provisional gate (iou >= 0.5, score > 0, mask area 64...58,981 of
    /// 256 x 256). Counted only: the synthetic image has no real object.
    func gate(_ out: MLFeatureProvider) {
        guard let iouA = out.featureValue(for: "best_iou")?.multiArrayValue,
              let scoreA = out.featureValue(for: "object_score")?.multiArrayValue,
              let maskA = out.featureValue(for: "low_res_mask")?.multiArrayValue else {
            gateRejects += 1
            gateReasons["outputs_missing", default: 0] += 1
            return
        }
        let mask = Tensor.halves(maskA)
        var area = 0, notFinite = 0
        for v in mask {
            if v > 0 { area += 1 }
            if !v.isFinite { notFinite += 1 }
        }
        let iou = Tensor.scalar(iouA), score = Tensor.scalar(scoreA)
        // A value that is not finite is written as null (JSON has no NaN); the reasons say which.
        let safe: (Float) -> Any = { $0.isFinite ? Double($0) : NSNull() }
        gateLast = ["iou": safe(iou), "object_score": safe(score), "mask_area": area, "mask_not_finite": notFinite]
        var reasons: [String] = []
        if !iou.isFinite { reasons.append("iou_not_finite") } else if iou < 0.5 { reasons.append("iou_below_0.5") }
        if !score.isFinite { reasons.append("score_not_finite") } else if score <= 0 { reasons.append("score_not_positive") }
        if area < 64 { reasons.append("area_below_64") } else if area >= 58_982 { reasons.append("area_too_large") }
        if !reasons.isEmpty {
            gateRejects += 1
            for r in reasons { gateReasons[r, default: 0] += 1 }
            if gateFirst == nil { gateFirst = gateLast }
        }
    }

    /// Resize of the 1920 x 1440 source into a new 1024 x 1024 BGRA buffer, as LiveSegmenter.
    func resized() throws -> CVPixelBuffer {
        var out: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        guard CVPixelBufferCreate(kCFAllocatorDefault, 1024, 1024, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &out) == kCVReturnSuccess,
              let output = out else { throw ProbeError("cannot allocate the model image") }
        let image = CIImage(cvPixelBuffer: source)
        let scaled = image.transformed(by: CGAffineTransform(scaleX: 1024 / image.extent.width, y: 1024 / image.extent.height))
        ci.render(scaled, to: output, bounds: CGRect(x: 0, y: 0, width: 1024, height: 1024), colorSpace: CGColorSpaceCreateDeviceRGB())
        return output
    }

    // MARK: Per-model timing

    func report(_ model: String, _ u: Units, _ loop: TimedLoop.LoopResult) {
        var r = loop.json
        r["model"] = model
        r["units"] = u.label
        r["note"] = E.note
        if loop.error != nil { refused += 1 }
        record("edgetam_model_timing", r)
    }

    func timeEncoder(_ m: MLModel, _ u: Units, iters: Int, warmup: Int) -> Double? {
        let loop = TimedLoop.run(iters: iters, warmup: warmup, stop: ctx.stop) {
            let t0 = clockNow()
            let image = try self.resized()
            let input = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: image)])
            let t1 = clockNow()
            let out = try m.prediction(from: input)
            let t2 = clockNow()
            for k in ["raw_vision_features", "initial_vision_features", "high_res_feature_0", "high_res_feature_1"] {
                guard out.featureValue(for: k)?.multiArrayValue != nil else { throw ProbeError("encoder output \(k) missing") }
            }
            return TimedLoop.Sample(predict: t2 - t1, pack: t1 - t0, read: clockNow() - t2)
        }
        report(E.encoder, u, loop)
        return loop.samples.isEmpty || loop.error != nil ? nil : loop.medianCaller
    }

    func timeInitializer(_ m: MLModel, _ u: Units, _ enc: [String: MLFeatureValue], iters: Int, warmup: Int) -> Double? {
        let loop = TimedLoop.run(iters: iters, warmup: warmup, stop: ctx.stop) {
            let t0 = clockNow()
            var f: [String: MLFeatureValue] = [:]
            for k in ["initial_vision_features", "high_res_feature_0", "high_res_feature_1"] { f[k] = enc[k] }
            for (k, v) in try self.promptInputs() { f[k] = v }
            let input = try MLDictionaryFeatureProvider(dictionary: f)
            let t1 = clockNow()
            let out = try m.prediction(from: input)
            let t2 = clockNow()
            self.readMaskOutputs(out)
            return TimedLoop.Sample(predict: t2 - t1, pack: t1 - t0, read: clockNow() - t2)
        }
        report(E.initializer, u, loop)
        return loop.samples.isEmpty || loop.error != nil ? nil : loop.medianCaller
    }

    func timeMemoryEncoder(_ m: MLModel, _ u: Units, _ enc: [String: MLFeatureValue], iters: Int, warmup: Int) -> Double? {
        guard let maskA = try? Tensor.make([1, 1, 1024, 1024], fill: 1), let scoreA = try? Tensor.make([1, 1], fill: 1) else { return nil }
        let mask = MLFeatureValue(multiArray: maskA), score = MLFeatureValue(multiArray: scoreA)
        let loop = TimedLoop.run(iters: iters, warmup: warmup, stop: ctx.stop) {
            let t0 = clockNow()
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "raw_vision_features": enc["raw_vision_features"]!, "high_res_mask": mask, "object_score": score])
            let t1 = clockNow()
            let out = try m.prediction(from: input)
            let t2 = clockNow()
            for k in ["memory_features", "memory_positions", "temporal_positions"] {
                guard let a = out.featureValue(for: k)?.multiArrayValue else { throw ProbeError("memory encoder output \(k) missing") }
                _ = Tensor.halves(a)
            }
            return TimedLoop.Sample(predict: t2 - t1, pack: t1 - t0, read: clockNow() - t2)
        }
        report(E.memoryEncoder, u, loop)
        return loop.samples.isEmpty || loop.error != nil ? nil : loop.medianCaller
    }

    func timePropagator(_ m: MLModel, _ u: Units, _ enc: [String: MLFeatureValue], _ state: TrackerState,
                        iters: Int, warmup: Int) -> Double? {
        let loop = TimedLoop.run(iters: iters, warmup: warmup, stop: ctx.stop) {
            try self.propagate(m, enc, state)
        }
        report(E.propagator, u, loop)
        return loop.samples.isEmpty || loop.error != nil ? nil : loop.medianCaller
    }

    /// One propagator call as the tracker makes it: bank, predict, read mask and memory,
    /// commit the memory (rolling the bank).
    func propagate(_ m: MLModel, _ enc: [String: MLFeatureValue], _ state: TrackerState) throws -> TimedLoop.Sample {
        let t0 = clockNow()
        var f = try state.bank()
        for k in ["raw_vision_features", "high_res_feature_0", "high_res_feature_1"] { f[k] = enc[k] }
        let input = try MLDictionaryFeatureProvider(dictionary: f)
        let t1 = clockNow()
        let out = try m.prediction(from: input)
        let t2 = clockNow()
        readMaskOutputs(out)
        guard let mf = out.featureValue(for: "memory_features")?.multiArrayValue,
              let mp = out.featureValue(for: "memory_positions")?.multiArrayValue,
              let op = out.featureValue(for: "object_pointer")?.multiArrayValue else { throw ProbeError("propagator outputs missing") }
        let mem = TrackerState.Memory(features: Tensor.halves(mf), positions: Tensor.halves(mp), pointer: Tensor.halves(op))
        guard mem.features.count == 32768, mem.positions.count == 32768, mem.pointer.count == 256 else {
            throw ProbeError("propagator memory shapes \(Tensor.shapeString(mf)), \(Tensor.shapeString(op))")
        }
        state.commit(mem)
        return TimedLoop.Sample(predict: t2 - t1, pack: t1 - t0, read: clockNow() - t2)
    }

    /// What the tracker reads from a mask output: the 256 x 256 logits thresholded at 0, the
    /// IoU and object score (the gate).
    func readMaskOutputs(_ out: MLFeatureProvider) {
        gate(out)
    }

    // MARK: Sustained

    /// Returns the mean frames per second, or nil if no frame ran.
    func sustained(_ u: Mix, seconds: Double, memenc: Bool, rate: Double = 0) -> Double? {
        let label = "EdgeTAM tracked frames \(u.label)" + (memenc ? " + memory encoder" : "")
        ctx.status("EdgeTAM: \(Int(seconds)) s of tracked frames on \(u.label)")
        let memWindow = MemorySampler.shared.begin()
        let set = loadSet(u, label: "edgetam sustained", plan: false)
        let mixField: Any = u.isMix ? u.names : NSNull()
        guard let enc0 = set.enc, let prop = set.prop else {
            record("edgetam_sustained", ["label": label, "units": u.label, "mix": mixField, "valid": false,
                                         "error": "encoder or propagator did not load",
                                         "memory": MemorySampler.shared.end(memWindow)])
            lastSustainedValid = true      // the setting refused a model: counted by loadSet, not a failure
            return nil
        }
        let state = TrackerState()
        guard let seedEnc = try? seed(set, u, state) else {
            record("edgetam_sustained", ["label": label, "units": u.label, "mix": mixField, "valid": false, "error": "seed failed",
                                         "memory": MemorySampler.shared.end(memWindow)])
            return nil
        }
        // The six fill propagations: their gate values, in order (frames 1 to 6 after the seed).
        var fillGate: [[String: Any]] = []
        for i in 0..<6 {
            let before = gateRejects
            gateLast = [:]
            do {
                _ = try propagate(prop, seedEnc, state)
                var g = gateLast
                g["passed"] = gateRejects == before
                g["fill"] = i + 1
                fillGate.append(g)
            } catch {
                fillGate.append(["fill": i + 1, "passed": false, "error": StepRunner.describe(error)])
            }
        }
        let rejectsBefore = gateRejects
        let seedErrors = lastSeedErrors
        gateReasons = [:]
        gateFirst = nil

        var frameEnds: [Double] = []            // seconds since start, per completed frame
        var frameTimes: [Double] = []
        var parts: [String: [Double]] = ["resize": [], "encoder": [], "bank": [], "propagator": [], "read": [], "memory_encoder": []]
        var windowFPS: [Double] = []
        var errors = 0
        var firstError: String?
        var worst = ProcessInfo.processInfo.thermalState
        let start = clockNow()
        var nextSample = 5.0, lastSampleT = 0.0, lastSampleFrames = 0
        var late = 0, lastSampleLate = 0
        let period = rate > 0 ? 1 / rate : 0
        func sample(_ t: Double) {
            let n = frameEnds.count - lastSampleFrames
            let encW = parts["encoder"]!.suffix(n), propW = parts["propagator"]!.suffix(n)
            let mean: (ArraySlice<Double>) -> Double = { $0.isEmpty ? .nan : $0.reduce(0, +) / Double($0.count) * 1000 }
            let span = max(t - lastSampleT, 1e-6)
            let th = ProcessInfo.processInfo.thermalState
            if th.rawValue > worst.rawValue { worst = th }
            let recentTimes = frameTimes.suffix(n)
            let meanMS = n > 0 ? recentTimes.reduce(0, +) / Double(n) * 1000 : Double.nan
            if span >= 4.5 { windowFPS.append(Double(n) / span) }
            var s: [String: Any] = ["label": label, "units": u.label, "t_s": t, "span_s": span, "frames": n,
                                    "fps": Double(n) / span, "frame_ms_mean": meanMS, "thermal": thermalName(th),
                                    "encoder_ms_mean": mean(encW), "propagator_ms_mean": mean(propW),
                                    "late_frames": late - lastSampleLate, "since_launch_s": ProbeLog.shared.sinceLaunch]
            for (k, v) in DeviceState.snapshot() { s[k] = v }
            log.add("edgetam_sample", s)
            lastSampleLate = late
            log.save()
            ctx.live("\(label): \(fmt(t, 0))/\(fmt(seconds, 0)) s, \(fmt(Double(n) / span, 1)) fps, \(thermalName(th))")
            lastSampleT = t
            lastSampleFrames = frameEnds.count
        }
        var nextStart = start
        while clockNow() - start < seconds && !ctx.stopped {
            if period > 0 {
                let now = clockNow()
                if now < nextStart { Thread.sleep(forTimeInterval: nextStart - now) }
                if clockNow() - start >= seconds || ctx.stopped { break }
            }
            do {
                try autoreleasepool {
                    let f0 = clockNow()
                    let image = try resized()
                    let f1 = clockNow()
                    let out = try enc0.prediction(from: try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: image)]))
                    let f2 = clockNow()
                    var encF: [String: MLFeatureValue] = [:]
                    for k in ["raw_vision_features", "high_res_feature_0", "high_res_feature_1"] {
                        guard let v = out.featureValue(for: k) else { throw ProbeError("encoder output \(k) missing") }
                        encF[k] = v
                    }
                    let s = try propagate(prop, encF, state)
                    var memS = 0.0
                    if memenc, let mm = set.mem {
                        let m0 = clockNow()
                        let mo = try mm.prediction(from: try MLDictionaryFeatureProvider(dictionary: [
                            "raw_vision_features": encF["raw_vision_features"]!,
                            "high_res_mask": MLFeatureValue(multiArray: try Tensor.make([1, 1, 1024, 1024], fill: 1)),
                            "object_score": MLFeatureValue(multiArray: try Tensor.make([1, 1], fill: 1))]))
                        _ = mo.featureValue(for: "memory_features")?.multiArrayValue.map { Tensor.halves($0) }
                        memS = clockNow() - m0
                    }
                    let end = clockNow()
                    frameEnds.append(end - start)
                    frameTimes.append(end - f0)
                    parts["resize"]!.append(f1 - f0)
                    parts["encoder"]!.append(f2 - f1)
                    parts["bank"]!.append(s.pack)
                    parts["propagator"]!.append(s.predict)
                    parts["read"]!.append(s.read)
                    if memenc { parts["memory_encoder"]!.append(memS) }
                }
            } catch {
                errors += 1
                if firstError == nil { firstError = StepRunner.describe(error) }
                if errors >= 5 { break }
            }
            if period > 0 {
                // The next frame starts on the grid; a frame that ended after that grid time is late.
                nextStart += period
                if clockNow() > nextStart {
                    late += 1
                    nextStart = clockNow()
                }
            }
            let t = clockNow() - start
            if t >= nextSample {
                sample(t)
                nextSample += 5
            }
        }
        let end = clockNow() - start
        sample(end)
        var r: [String: Any] = ["label": label, "units": u.label, "mix": mixField, "fill_gate": fillGate,
                                "seconds": seconds, "wall_seconds": end,
                                "rate_hz": rate > 0 ? rate : NSNull(), "late_frames": late,
                                "device_end": DeviceState.snapshot(),
                                "frames": frameEnds.count, "fps": Double(frameEnds.count) / max(end, 1e-6),
                                "frame_ms": Stats.ms(frameTimes), "errors": errors, "first_error": firstError ?? NSNull(),
                                "memenc": memenc, "worst_thermal": thermalName(worst),
                                "min5s_fps": windowFPS.min() ?? Double.nan,
                                "gate_rejects": gateRejects - rejectsBefore,
                                "gate_reasons": gateReasons, "gate_first": gateFirst ?? NSNull(),
                                "gate_last": gateLast, "seed_errors": seedErrors,
                                "stop_reason": ctx.stop.reason ?? NSNull(),
                                // valid = the timing ran as meant (seeded without errors, no failed
                                // call, not stopped). Whether the masks passed is gate_rejects.
                                "valid": ctx.stop.reason == nil && errors == 0 && !frameEnds.isEmpty && seedErrors.isEmpty,
                                "note": E.note]
        var partMS: [String: Any] = [:]
        for (k, v) in parts where !v.isEmpty { partMS[k] = Stats.ms(v) }
        r["parts_ms"] = partMS
        if end >= 60 {
            r["first30_fps"] = Double(frameEnds.filter { $0 <= 30 }.count) / 30
            r["last30_fps"] = Double(frameEnds.filter { $0 >= end - 30 }.count) / 30
        } else {
            r["first30_fps"] = NSNull()
            r["last30_fps"] = NSNull()
        }
        r["memory"] = MemorySampler.shared.end(memWindow)
        lastSustainedValid = (r["valid"] as? Bool) ?? false
        let rejected = gateRejects - rejectsBefore
        lastSustainedNote = rejected > 0 ? " (\(rejected) of \(frameEnds.count) masks failed the acceptance check)" : ""
        record("edgetam_sustained", r)
        log.save()
        return frameEnds.isEmpty ? nil : Double(frameEnds.count) / max(end, 1e-6)
    }
}
