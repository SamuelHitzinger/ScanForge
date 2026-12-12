import CoreML
import Foundation

/// `models:names=A+B:units=gpu+all:iters=20:warmup=3`
///
/// For each named model and each compute-unit setting: where it came from, compile time,
/// first and second load, compute plan, first prediction, then `iters` timed predictions on
/// synthetic inputs (zeros / a synthetic image, from the model's own description). A model
/// that fails on one setting is logged and skipped for that setting only.
///
/// This is the general part the LightGlue steps build on: ModelStore by name, then a timing
/// loop (TimedLoop) over real inputs read from Documents/data instead of SyntheticInputs.
enum ModelsStep {
    static func def() -> StepDef {
        StepDef(name: "models", limit: { spec in
            let n = max(1, spec.list("names", []).count)
            let u = max(1, spec.list("units", ["gpu"]).count)
            return 120 + Double(n * u) * 90
        }) { ctx in try run(ctx) }
    }

    static func run(_ ctx: StepContext) throws -> StepResult {
        let names = ctx.spec.list("names", [])
        guard !names.isEmpty else { throw ProbeError("models: give names=<model>+<model>") }
        let (units, bad) = Units.parse(ctx.spec.list("units", ["gpu"]))
        guard bad.isEmpty, !units.isEmpty else { throw ProbeError("models: unknown units \(bad); use cpu, gpu, ane, all") }
        let iters = ctx.spec.int("iters", 20), warmup = ctx.spec.int("warmup", 3)
        // A model that is missing or does not compile is a failure of the step. A setting on
        // which a model does not load or run (an fp32 model on the Neural Engine, say) is a
        // result: logged with its error as "refused", the step goes on and stays valid.
        var failures = 0, refused = 0, timed = 0
        var records: [[String: Any]] = []
        outer: for name in names {
            do { _ = try ModelStore.shared.prepare(name) } catch {
                failures += 1
                records.append(["model": name, "result": "missing", "error": StepRunner.describe(error)])
                continue
            }
            for u in units {
                if ctx.stopped { break outer }
                ctx.status("models: \(name) on \(u.label)")
                let (model, rec) = ModelStore.shared.loadReport(name, units: u) { m in
                    try SyntheticInputs.make(for: m.modelDescription)
                }
                var r = rec
                guard let model else {
                    refused += 1
                    r["result"] = "refused"
                    records.append(r)
                    continue
                }
                r["inputs"] = SyntheticInputs.describe(model.modelDescription)
                let mem = MemorySampler.shared.begin()
                do {
                    let input = try SyntheticInputs.make(for: model.modelDescription)
                    let loop = TimedLoop.run(iters: iters, warmup: warmup, stop: ctx.stop) {
                        let t0 = clockNow()
                        _ = try model.prediction(from: input)
                        return TimedLoop.Sample(predict: clockNow() - t0)
                    }
                    r.merge(loop.json) { a, _ in a }
                    r["memory_timing"] = MemorySampler.shared.end(mem)
                    if loop.error != nil {
                        refused += 1
                        r["result"] = "refused"
                    } else if loop.stopped {
                        r["result"] = "stopped"     // cut by the stop token: not a full timing
                    } else {
                        timed += 1
                        r["result"] = "timed"
                    }
                    ProbeLog.shared.add("model_timing", r)
                } catch {
                    refused += 1
                    r["result"] = "refused"
                    r["error"] = StepRunner.describe(error)
                    r["memory_timing"] = MemorySampler.shared.end(mem)
                    ProbeLog.shared.add("model_timing_failed", r)
                }
                records.append(r)
            }
        }
        ctx.writeJSON(["step": ctx.spec.raw, "records": records,
                       "note": "synthetic inputs: times the models, not their results"], to: "models-\(ctx.index).json")
        return StepResult(message: "models: \(timed) model/setting pairs timed, \(refused) refused by their setting, \(failures) models missing or not compiled",
                          failures: failures, fields: ["timed": timed, "refused": refused])
    }
}

/// A timing loop: `warmup` untimed calls, then up to `iters` timed ones (fewer if stopped).
/// Each call returns its prediction time and, optionally, what the caller paid around it
/// (packing inputs, reading outputs). The first thrown error ends the loop and is reported.
enum TimedLoop {
    struct Sample {
        var predict: Double
        var pack: Double = 0
        var read: Double = 0
        var caller: Double { pack + predict + read }
    }

    struct LoopResult {
        var samples: [Sample] = []
        var error: String?
        var stopped = false

        var json: [String: Any] {
            var j: [String: Any] = ["iters": samples.count,
                                    "predict_ms": Stats.ms(samples.map { $0.predict })]
            if samples.contains(where: { $0.pack > 0 || $0.read > 0 }) {
                j["caller_ms"] = Stats.ms(samples.map { $0.caller })
                j["pack_ms"] = Stats.ms(samples.map { $0.pack })
                j["read_ms"] = Stats.ms(samples.map { $0.read })
            }
            if let error { j["error"] = error }
            if stopped { j["stopped"] = true }
            return j
        }

        var medianPredict: Double { Stats.median(samples.map { $0.predict }) }
        var medianCaller: Double { Stats.median(samples.map { $0.caller }) }
    }

    static func run(iters: Int, warmup: Int, stop: StopToken, _ body: () throws -> Sample) -> LoopResult {
        var r = LoopResult()
        do {
            for _ in 0..<max(0, warmup) {
                if stop.isSet { r.stopped = true; return r }
                _ = try autoreleasepool { try body() }
            }
            for _ in 0..<max(0, iters) {
                if stop.isSet { r.stopped = true; break }
                r.samples.append(try autoreleasepool { try body() })
            }
        } catch {
            r.error = StepRunner.describe(error)
        }
        return r
    }
}
