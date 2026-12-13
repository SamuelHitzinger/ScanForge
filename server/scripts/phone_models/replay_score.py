"""Score the outputs of the Probe step ``replay`` for a LightGlue pack against the PC's reference matches.

    python replay_score.py --pairs <pack>.pairs.json --data <test-set dir> <out dir with replay-*.json + .bin> ...

Per replay file (one per compute-unit setting): ``postprocess`` on the saved outputs, then per case the columns of
CHECK-RESULTS.md (pairs, reference matches, share reproduced, share of produced not in the reference, share of
pairs agreeing on kept-or-dropped by the 15-match rule, score differences, median predict ms per package size).
Prints a Markdown table and writes it to <out dir>/replay-score.md. numpy only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from check_lightglue import Case, compare
from lg_common import keep_rule
from lightglue_export import postprocess

HEADER = ("| Setting | Case | Pairs | Ref matches | Reproduced | Produced, not in ref | Keep/drop agrees "
          "| Score diff max / median | ms per call by size (calls) |\n|---|---|---:|---:|---:|---:|---:|---|---|")


def score(rep: Path, info: dict, cases: dict, flips: list) -> list[str]:
    meta = json.loads(rep.read_text())
    blob = np.fromfile(rep.with_name(meta["bin"]), "<f4")
    out = lambda o: blob[o["offset"] // 4: o["offset"] // 4 + int(np.prod(o["shape"]))].reshape(o["shape"])
    acc = {}
    for s in meta["samples"]:
        p = info["pairs"][s["id"]]
        c = cases[p["case"]]
        o = s["outputs"]
        m, sc = postprocess(out(o["mdesc0"])[0], out(o["mdesc1"])[0], out(o["logit0"])[0], out(o["logit1"])[0],
                            p["n0"], p["n1"])
        rm, rs = c.ref(p["pair"])
        r, co, pr, ex, d = compare(rm, rs, m, sc)
        a = acc.setdefault(p["case"], {"n": 0, "ref": 0, "co": 0, "pr": 0, "ex": 0, "keep": 0, "d": [], "ms": {}})
        a["n"] += 1; a["ref"] += r; a["co"] += co; a["pr"] += pr; a["ex"] += ex; a["d"] += d
        same = (len(keep_rule(rm)) > 0) == (len(keep_rule(m)) > 0)
        a["keep"] += same
        if not same:
            flips.append((meta["units"], p["case"], p["pair"], len(rm), len(m)))
        a["ms"].setdefault(p["size"], []).append(s["predict_ms"])
    rows = []
    for case in sorted(acc, key=list(cases).index):
        a = acc[case]
        ms = " / ".join(f"{k}: {np.median(v):.0f} ({len(v)})" for k, v in sorted(a["ms"].items()))
        d = a["d"] or [0.0]
        rows.append(f"| {meta['units']} | {case} | {a['n']} | {a['ref']:,} | {100 * a['co'] / max(a['ref'], 1):.2f} % "
                    f"| {100 * a['ex'] / max(a['pr'], 1):.2f} % | {100 * a['keep'] / a['n']:.1f} % "
                    f"| {max(d):.2g} / {np.median(d):.2g} | {ms} |")
    expected = sum(1 for v in info["pairs"].values())
    if len(meta["samples"]) != expected:
        rows.append(f"| {meta['units']} | (all) | {len(meta['samples'])} of {expected} samples run | | | | | | |")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("outs", type=Path, nargs="+")
    args = ap.parse_args()
    info = json.loads(args.pairs.read_text())
    names = list(dict.fromkeys(v["case"] for v in info["pairs"].values()))
    cases = {n: Case(args.data / n) for n in names}
    for d in args.outs:
        lines, flips = [HEADER], []
        for rep in sorted(d.glob("replay-*.json")):
            lines += score(rep, info, cases, flips)
        lines.append("\nPairs on the other side of the 15-match rule (setting, case, pair index, reference matches, "
                     "matches here):" + ("" if flips else " none"))
        lines += [f"- {u}, {c}, pair {p}: reference {r}, here {n}" for u, c, p, r, n in flips]
        text = "\n".join(lines)
        print(f"{d}:\n{text}\n")
        (d / "replay-score.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
