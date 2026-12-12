"""Table of the end-to-end arms with the regression suite's metrics for the stationary duck cases.

    python summarize_e2e.py <root>/cap8/e2e [<root>/statbase/e2e ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

METRICS = [
    ("trusted", "evaluation", "report.consensus.trusted"),
    ("IoU", "evaluation", "report.consensus.trusted_iou.median"),
    ("size %", "comparison", "model_size_relative_to_reference"),
    ("m→ref med", "comparison", "rigid.model_to_reference_mm.median_mm"),
    ("m→ref p90", "comparison", "rigid.model_to_reference_mm.p90_mm"),
    ("ref→m med", "comparison", "rigid.reference_to_model_mm.median_mm"),
    ("ref→m p90", "comparison", "rigid.reference_to_model_mm.p90_mm"),
    ("F@2mm", "comparison", "rigid.fscore_2mm"),
]


def get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def main() -> int:
    print("| arm | " + " | ".join(m[0] for m in METRICS) + " |")
    print("|---" * (len(METRICS) + 1) + "|")
    for root in map(Path, sys.argv[1:]):
        for arm in sorted(p for p in root.iterdir() if p.is_dir()):
            files = {"evaluation": arm / "result" / "evaluation.json", "comparison": arm / "result" / "reference_comparison.json"}
            data = {k: json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None for k, f in files.items()}
            cells = []
            for name, src, path in METRICS:
                v = get(data[src], path) if data[src] else None
                if v is None:
                    cells.append("–")
                elif name == "size %":
                    cells.append(f"{(v - 1) * 100:+.2f}")
                elif isinstance(v, float):
                    cells.append(f"{v:.3f}")
                else:
                    cells.append(str(v))
            print(f"| {root.parent.name}/{arm.name} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
