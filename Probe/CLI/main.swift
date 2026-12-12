import Foundation

// SF Probe dry run: the shared step runner, model store, memory sampler, timing loops and log
// writing of the iOS app (Probe/Core), on a Mac's CPU. For CI: so the code has run once for
// real before a phone session. Its timings mean nothing.
//
//   ProbeCLI --docs <folder> --steps "edgetam:units=cpu:iters=5:seconds=10" [--cache <folder>] [--runid <id>]
//
// <folder> plays the app's Documents: models in <folder>/models, data in <folder>/data,
// results in <folder>/out/<run id>/, the log as <folder>/probe-cli-<time>.json.

var args = Array(CommandLine.arguments.dropFirst())
func value(_ flag: String) -> String? {
    guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
    return args[i + 1]
}
guard let docs = value("--docs"), let steps = value("--steps") ?? ProcessInfo.processInfo.environment["PROBE_AUTORUN"] else {
    FileHandle.standardError.write("usage: ProbeCLI --docs <folder> --steps <steps> [--cache <folder>] [--runid <id>]\n".data(using: .utf8)!)
    exit(2)
}
let docsURL = URL(fileURLWithPath: docs, isDirectory: true).standardizedFileURL
setenv("PROBE_DOCUMENTS", docsURL.path, 1)
setenv("PROBE_CACHE", (value("--cache").map { URL(fileURLWithPath: $0).standardizedFileURL.path }) ?? docsURL.appendingPathComponent(".cache").path, 1)
if let r = value("--runid") { setenv("PROBE_RUNID", r, 1) }
Documents.echo = true
Documents.makeFolders()

let probeLog = ProbeLog.shared
let specs = StepSpec.parse(steps)
probeLog.add("launch", ["bundle_id": "cli", "model": Mem.modelIdentifier(), "ios": Mem.osVersion(), "platform": "macOS",
                   "physical_mb": Double(ProcessInfo.processInfo.physicalMemory) / Mem.mb,
                   "available_mb": NSNull(), "footprint_mb": Double(Mem.footprint()) / Mem.mb, "limit_estimate_mb": NSNull(),
                   "thermal": thermalName(ProcessInfo.processInfo.thermalState),
                   "autorun": steps, "steps": specs.map { $0.raw }])
probeLog.save()
DataStore.unpackPending()

let runner = StepRunner(defs: CommonSteps.defs(), stop: StopToken())
runner.status = { print("STATUS " + $0) }
runner.live = { print("LIVE " + $0) }
let ends = runner.run(specs)
probeLog.save()
print("LOG \(probeLog.url.path)")
print("OUT \(Documents.out.path)")
for e in ends {
    print("STEP \(e["step"] ?? "?") -> \(e["status"] ?? "?"): \(e["outcome"] ?? "")")
}
exit(0)
