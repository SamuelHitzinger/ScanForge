import CoreML
import Foundation

/// `replay:data=<folder under Documents/data>:units=gpu+ane`
///
/// Runs saved real inputs through models and saves every output, for checking results on the
/// host (not timing). The folder holds `manifest.json` and `tensors.bin`:
///
///     {"format": "probe-tensors/1",
///      "samples": [{"id": "...", "model": "<model name>",
///                   "inputs": {"<input>": {"shape": [..], "offset": <byte offset in tensors.bin>}}}]}
///
/// All tensors float32, little-endian, C order. For each setting and sample: the model by name
/// through ModelStore (loaded once per model and setting, one warm-up prediction on its first
/// sample), one prediction, every output as float32 appended to
/// `out/<run id>/replay-<step>-<units>.bin`, described in `replay-<step>-<units>.json`
/// (per sample: id, model, predict_ms, outputs {name: {shape, offset}}). A setting that refuses a
/// model is a result (logged once, its samples skipped); a missing folder or model fails the step.
enum ReplayStep {
    struct Sample {
        let id: String
        let model: String
        let inputs: [(name: String, shape: [Int], offset: Int)]
    }

    static func def() -> StepDef {
        StepDef(name: "replay", limit: { spec in
            let u = max(1, spec.list("units", ["gpu"]).count)
            let n = (try? load(spec).samples.count) ?? 0
            return 120 + Double(u) * 60 + Double(n * u)
        }) { ctx in try run(ctx) }
    }

    static func load(_ spec: StepSpec) throws -> (folder: URL, samples: [Sample]) {
        guard let name = spec.string("data"), !name.isEmpty else { throw ProbeError("replay: give data=<folder under Documents/data>") }
        guard let folder = DataStore.url(name) else { throw ProbeError("replay: Documents/data/\(name) not found") }
        let data = try Data(contentsOf: folder.appendingPathComponent("manifest.json"))
        guard let m = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              (m["format"] as? String) == "probe-tensors/1",
              let list = m["samples"] as? [[String: Any]] else {
            throw ProbeError("replay: \(name)/manifest.json is not a probe-tensors/1 manifest")
        }
        let samples = try list.map { s -> Sample in
            guard let id = s["id"] as? String, let model = s["model"] as? String,
                  let ins = s["inputs"] as? [String: [String: Any]] else { throw ProbeError("replay: bad sample \(s["id"] ?? "?")") }
            let inputs = try ins.keys.sorted().map { k -> (String, [Int], Int) in
                guard let shape = ins[k]?["shape"] as? [Int], let off = ins[k]?["offset"] as? Int else {
                    throw ProbeError("replay: sample \(id) input \(k): shape and offset needed")
                }
                return (k, shape, off)
            }
            return Sample(id: id, model: model, inputs: inputs)
        }
        return (folder, samples)
    }

    /// The sample's inputs as Float32 MLMultiArrays (own, contiguous copies of the bytes).
    static func features(_ s: Sample, _ blob: Data) throws -> MLFeatureProvider {
        var f: [String: MLFeatureValue] = [:]
        for inp in s.inputs {
            let count = inp.shape.reduce(1, *)
            let bytes = count * 4
            guard inp.offset >= 0, inp.offset + bytes <= blob.count else {
                throw ProbeError("replay: sample \(s.id) input \(inp.name) outside tensors.bin")
            }
            let a = try MLMultiArray(shape: inp.shape.map { NSNumber(value: $0) }, dataType: .float32)
            guard Tensor.isContiguous(a) else { throw ProbeError("replay: new float32 array not contiguous") }
            blob.withUnsafeBytes { raw in
                memcpy(a.dataPointer, raw.baseAddress! + inp.offset, bytes)
            }
            f[inp.name] = MLFeatureValue(multiArray: a)
        }
        return try MLDictionaryFeatureProvider(dictionary: f)
    }

    static func run(_ ctx: StepContext) throws -> StepResult {
        let (folder, samples) = try load(ctx.spec)
        guard !samples.isEmpty else { throw ProbeError("replay: no samples") }
        let (units, bad) = Units.parse(ctx.spec.list("units", ["gpu"]))
        guard bad.isEmpty, !units.isEmpty else { throw ProbeError("replay: unknown units \(bad); use cpu, gpu, ane, all") }
        let blob = try Data(contentsOf: folder.appendingPathComponent("tensors.bin"), options: .alwaysMapped)
        var modelNames: [String] = []
        for s in samples where !modelNames.contains(s.model) { modelNames.append(s.model) }
        for name in modelNames { _ = try ModelStore.shared.prepare(name) }     // missing model: the step fails

        var totalRun = 0, totalSkipped = 0, refusedPairs = 0
        for u in units {
            if ctx.stopped { break }
            let mem = MemorySampler.shared.begin()
            let base = "replay-\(ctx.index)-\(u.label)"
            let binURL = ctx.outFile(base + ".bin")
            FileManager.default.createFile(atPath: binURL.path, contents: nil)
            let fh = try FileHandle(forWritingTo: binURL)
            defer { try? fh.close() }
            var offset = 0
            var models: [String: MLModel] = [:], refused: Set<String> = []
            var times: [String: [Double]] = [:]
            var records: [[String: Any]] = []
            var run = 0, skipped = 0
            for (k, s) in samples.enumerated() {
                if ctx.stopped { break }
                if refused.contains(s.model) { skipped += 1; continue }
                if models[s.model] == nil {
                    ctx.status("replay: loading \(s.model) on \(u.label)")
                    // loadReport's first prediction on this sample's inputs is the warm-up.
                    let (m, rec) = ModelStore.shared.loadReport(s.model, units: u, plan: false) { _ in try features(s, blob) }
                    guard let m else {
                        refused.insert(s.model)
                        refusedPairs += 1
                        ProbeLog.shared.add("replay_refused", ["model": s.model, "units": u.label,
                                                               "error": rec["error"] ?? "?", "stage": rec["stage"] ?? "?"])
                        skipped += 1
                        continue
                    }
                    models[s.model] = m
                }
                ctx.live("replay \(u.label): \(k + 1)/\(samples.count)")
                do {
                    let ok = try autoreleasepool { () -> Bool in
                        let input = try features(s, blob)
                        let t0 = clockNow()
                        let out = try models[s.model]!.prediction(from: input)
                        let dt = clockNow() - t0
                        var outs: [String: Any] = [:]
                        for name in out.featureNames.sorted() {
                            guard let a = out.featureValue(for: name)?.multiArrayValue else { continue }
                            let v = Tensor.floats(a)
                            let d = v.withUnsafeBytes { Data($0) }
                            fh.write(d)
                            outs[name] = ["shape": a.shape.map { $0.intValue }, "offset": offset]
                            offset += d.count
                        }
                        times[s.model, default: []].append(dt)
                        records.append(["id": s.id, "model": s.model, "predict_ms": dt * 1000, "outputs": outs])
                        return true
                    }
                    if ok { run += 1 }
                } catch {
                    refused.insert(s.model)
                    refusedPairs += 1
                    ProbeLog.shared.add("replay_refused", ["model": s.model, "units": u.label, "sample": s.id,
                                                           "stage": "prediction", "error": StepRunner.describe(error)])
                    skipped += 1
                }
            }
            models.removeAll()
            ctx.writeJSON(["step": ctx.spec.raw, "units": u.label, "data": ctx.spec.string("data") ?? "",
                           "bin": base + ".bin", "samples": records], to: base + ".json")
            var med: [String: Any] = [:]
            for (m, t) in times { med[m] = Stats.median(t) * 1000 }
            ProbeLog.shared.add("replay_done", ["units": u.label, "samples_run": run, "skipped": skipped,
                                                "refused_models": Array(refused).sorted(), "median_predict_ms": med,
                                                "memory": MemorySampler.shared.end(mem)])
            totalRun += run
            totalSkipped += skipped
        }
        return StepResult(message: "replay: \(totalRun) predictions on \(units.count) settings, \(totalSkipped) skipped (\(refusedPairs) model/setting pairs refused)",
                          fields: ["samples_run": totalRun, "skipped": totalSkipped, "refused": refusedPairs])
    }
}
