"""Checkpointed CPU replay of bounded Swift tracking hypotheses on real and known-pose inputs."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from object_swift_replay import evaluate

CONFIGS = {
    "mature20": {"maturity_angle_deg": 20},
    "depth30": {"depth_sigma_m": .03},
    "baseline08": {"keyframe_period_s": .8, "patch_age_s": 2.5},
    "combined": {"depth_sigma_m": .03, "maturity_angle_deg": 20,
                 "keyframe_period_s": .8, "patch_age_s": 2.5},
}


def wsl(path: Path) -> str:
    resolved = str(path.resolve()).replace("\\", "/")
    return "/mnt/" + resolved[0].lower() + resolved[2:]


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    work = args.root / "work"
    datasets = {
        "real": (work / "build16_swift_object_inputs_20261118", 1,
                 work / "build16_stereounifyfinal_20261117/registration.npz"),
        "fixture": (work / "fixtureb_swift_object_inputs_20261118", 3,
                    args.root / "synthetic/fixture_b/gt/poses.json"),
    }
    for name, config in CONFIGS.items():
        (args.output / f"{name}.json").write_text(json.dumps(config))

    def run(name, dataset):
        prefix = args.output / f"{dataset}-{name}"
        report = prefix.with_suffix(".report.json")
        if prefix.with_suffix(".done").exists():
            return json.loads(report.read_text())
        source, stride, truth = datasets[dataset]
        telemetry = prefix.with_suffix(".jsonl")
        with telemetry.open("w", encoding="utf-8") as handle:
            subprocess.run(["wsl", "-d", "Ubuntu", "--exec", "env",
                "LD_LIBRARY_PATH=/tmp/scanforge-swift.ULVZzY/runtime/usr/lib/x86_64-linux-gnu:/tmp/scanforge-swift.ULVZzY/runtime/lib/x86_64-linux-gnu",
                args.binary, wsl(source), "0", str(stride), "false", wsl(args.output / f"{name}.json")],
                stdout=handle, check=True)
        result = evaluate(source, telemetry, truth, prefix.with_suffix(".npz"))
        result.update(dataset=dataset, configuration=CONFIGS[name], name=name)
        report.write_text(json.dumps(result, indent=2))
        prefix.with_suffix(".done").write_text("complete\n")
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(run, name, dataset) for name in CONFIGS for dataset in datasets]
        for task in as_completed(tasks):
            result = task.result()
            print(json.dumps({k: result[k] for k in ("dataset", "name", "tracked", "chronology", "elapsed_ms_p90")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", default="/tmp/scanforge-object-drift")
    main(parser.parse_args())
