"""Run the converted LightGlue packages with coremltools on a Mac on saved real pairs and compare their matches with
the PC's PyTorch float32 reference matches (``ref_fp32_*`` of the test sets).

    python check_lightglue.py --packages <dir with LightGlue{F32,F16}_B1N{256,512,1024}.mlpackage> \
        --wr <rotary_wr.json> --data <dir with <case>/manifest.json + testset.bin> [--cases duck fixture_b syn_turn_a] \
        [--sample 300] [--out results.json]

Rule (fixed before the run): 300 pairs per case drawn with numpy.random.default_rng(0) (all if fewer); each pair
padded with ``prepare`` to the smallest of 256/512/1024 holding its larger side, run through that fixed-size package,
``postprocess`` to matches with scores. A = F32 on CPU_ONLY, B = F16 on CPU_AND_GPU, C = F16 on CPU_AND_NE.
A passes at >= 99.5 % of reference matches reproduced on every case; B and C at >= 98.5 % and >= 99.5 % of pairs
agreeing on kept-or-dropped by the 15-match rule. Edge cases (A only): padding to a larger size than needed,
very unequal keypoint counts, the pair with the fewest reference matches. Needs coremltools and numpy only."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from lg_common import keep_rule, ragged, read_testset
from lightglue_export import postprocess, prepare

SIZES = (256, 512, 1024)
CONFIGS = {"A": ("F32", "CPU_ONLY"), "B": ("F16", "CPU_AND_GPU"), "C": ("F16", "CPU_AND_NE")}


class Case:
    def __init__(self, directory: Path):
        self.manifest, a = read_testset(directory)
        self.a = a
        self.name = self.manifest["case"]
        self.npairs = len(a["pairs"])

    def image(self, idx):
        a = self.a
        return (ragged(a["keypoint_offsets"], a["keypoints"], idx), ragged(a["keypoint_offsets"], a["descriptors"], idx),
                tuple(int(v) for v in a["image_sizes"][idx]))

    def ref(self, p):
        a = self.a
        return ragged(a["ref_fp32_offsets"], a["ref_fp32_matches"], p), ragged(a["ref_fp32_offsets"], a["ref_fp32_scores"], p)

    def counts(self, p):
        i, j = self.a["pairs"][p]
        o = self.a["keypoint_offsets"]
        return int(o[i + 1] - o[i]), int(o[j + 1] - o[j])


def bucket(n):
    for s in SIZES:
        if n <= s:
            return s
    return None


def run_pair(model, case: Case, p: int, size: int, wr):
    i, j = case.a["pairs"][p]
    k0, d0, s0 = case.image(i)
    k1, d1, s1 = case.image(j)
    n0, n1 = len(k0), len(k1)
    if n0 == 0 or n1 == 0:
        return np.zeros((0, 2), np.int32), np.zeros(0, np.float32), 0.0
    inputs = prepare(k0, k1, d0, d1, s0, s1, size, size, wr)
    t = time.perf_counter()
    out = model.predict(inputs)
    ms = (time.perf_counter() - t) * 1000
    m, s = postprocess(np.asarray(out["mdesc0"])[0], np.asarray(out["mdesc1"])[0], np.asarray(out["logit0"])[0],
                       np.asarray(out["logit1"])[0], n0, n1)
    return m, s, ms


def compare(ref_m, ref_s, m, s):
    rd = {(int(a), int(b)): float(v) for (a, b), v in zip(ref_m, ref_s)}
    md = {(int(a), int(b)): float(v) for (a, b), v in zip(m, s)}
    common = rd.keys() & md.keys()
    return len(rd), len(common), len(md), len(md) - len(common), [abs(rd[k] - md[k]) for k in common]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packages", type=Path, required=True)
    ap.add_argument("--wr", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cases", nargs="+", default=["duck", "fixture_b", "syn_turn_a"])
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--out", type=Path, default=Path("check_results.json"))
    args = ap.parse_args()

    import coremltools as ct

    w = json.loads(args.wr.read_text())
    wr = np.array(w["row_major"], np.float32).reshape(w["shape"])
    cases = [Case(args.data / c) for c in args.cases]
    samples = {}
    for c in cases:
        rng = np.random.default_rng(0)
        idx = np.arange(c.npairs) if c.npairs <= args.sample else np.sort(rng.choice(c.npairs, args.sample, replace=False))
        samples[c.name] = [int(p) for p in idx if bucket(max(c.counts(p))) is not None]
        print(f"{c.name}: {c.npairs} pairs, sampled {len(idx)}, runnable {len(samples[c.name])}", flush=True)

    results = {"machine": platform.platform(), "python": platform.python_version(), "coremltools": ct.__version__,
               "numpy": np.__version__, "date": time.strftime("%Y-%m-%d %H:%M"), "configs": {}, "edge": {}}
    for cfg in args.configs:
        prec, unit = CONFIGS[cfg]
        models = {s: ct.models.MLModel(str(args.packages / f"LightGlue{prec}_B1N{s}.mlpackage"),
                                       compute_units=getattr(ct.ComputeUnit, unit)) for s in SIZES}
        for s, mdl in models.items():                                     # warm-up (first call loads/compiles)
            run_pair(mdl, cases[0], next(p for c in cases for p in samples[c.name]
                                         if c is cases[0] and bucket(max(c.counts(p))) <= s), s, wr)
        res = results["configs"][cfg] = {}
        for c in cases:
            t0 = time.time()
            ref_total = common = produced = extra = keep_agree = 0
            diffs, times = [], {s: [] for s in SIZES}
            for p in samples[c.name]:
                size = bucket(max(c.counts(p)))
                m, s, ms = run_pair(models[size], c, p, size, wr)
                if ms:
                    times[size].append(ms)
                rm, rs = c.ref(p)
                r, co, pr, ex, d = compare(rm, rs, m, s)
                ref_total += r; common += co; produced += pr; extra += ex; diffs += d
                keep_agree += (len(keep_rule(rm)) > 0) == (len(keep_rule(m)) > 0)
            n = len(samples[c.name])
            res[c.name] = {"pairs": n, "ref_matches": ref_total, "reproduced": common / max(ref_total, 1),
                           "produced": produced, "not_in_ref": extra / max(produced, 1), "keep_agree": keep_agree / n,
                           "score_diff_max": float(max(diffs) if diffs else 0), "score_diff_median": float(np.median(diffs) if diffs else 0),
                           "ms_median": {s: (float(np.median(v)), len(v)) for s, v in times.items() if v}}
            print(cfg, c.name, json.dumps(res[c.name]), f"{time.time() - t0:.0f}s", flush=True)
        if cfg == "A":
            e = results["edge"]
            # 1. a 256-size pair run in the 512 package must give the 256 package's matches
            c, p = next((c, p) for c in cases for p in samples[c.name] if bucket(max(c.counts(p))) == 256
                        and len(c.ref(p)[0]) >= 15)
            m256, s256, _ = run_pair(models[256], c, p, 256, wr)
            m512, s512, _ = run_pair(models[512], c, p, 512, wr)
            same = np.array_equal(m256, m512)
            e["padded_larger"] = {"case": c.name, "pair": p, "counts": c.counts(p), "matches_256": len(m256),
                                  "matches_512": len(m512), "identical": bool(same),
                                  "score_diff_max": float(np.abs(s256 - s512).max()) if same and len(m256) else None,
                                  "vs_ref": compare(*c.ref(p), m512, s512)[:4]}
            # 2. very unequal keypoint counts (largest ratio over all pairs of all cases with at least one match)
            c, p = max(((c, p) for c in cases for p in range(c.npairs) if min(c.counts(p)) > 0 and bucket(max(c.counts(p)))),
                       key=lambda cp: max(cp[0].counts(cp[1])) / min(cp[0].counts(cp[1])))
            size = bucket(max(c.counts(p)))
            m, s, _ = run_pair(models[size], c, p, size, wr)
            r, co, pr, ex, d = compare(*c.ref(p), m, s)
            e["unequal_counts"] = {"case": c.name, "pair": p, "counts": c.counts(p), "size": size, "ref": r,
                                   "reproduced": co, "produced": pr, "not_in_ref": ex}
            # 3. fewest reference matches (over all pairs of all cases with keypoints on both sides)
            c, p = min(((c, p) for c in cases for p in range(c.npairs) if min(c.counts(p)) > 0 and bucket(max(c.counts(p)))),
                       key=lambda cp: (len(cp[0].ref(cp[1])[0]), cp[1]))
            size = bucket(max(c.counts(p)))
            m, s, _ = run_pair(models[size], c, p, size, wr)
            r, co, pr, ex, d = compare(*c.ref(p), m, s)
            e["fewest_ref"] = {"case": c.name, "pair": p, "counts": c.counts(p), "size": size, "ref": r,
                               "reproduced": co, "produced": pr, "not_in_ref": ex}
            print("edge", json.dumps(e), flush=True)
        del models
        args.out.write_text(json.dumps(results, indent=1))
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
