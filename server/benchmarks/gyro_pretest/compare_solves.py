"""Compare COLMAP mapper solves of one recording with a reference solve (pycolmap environment).

    python compare_solves.py --ref <sfm>/scene/sparse/0 --mpu 0.0537 --runs <run dir>... [--json out.json]

Each run dir holds ``sparse/<n>``; the model with most registered images is used. Per run: registered
images, rotation difference to the reference (median, p90, max), camera-centre difference after a
similarity fit (mm), mean reprojection error; the same between the runs of one name (repeatability).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pycolmap  # noqa: E402
from gyro_ba import reproj  # noqa: E402


def largest(run: Path):
    best = None
    for d in sorted((run / "sparse").iterdir()):
        if d.is_dir() and (d / "images.bin").exists():
            rec = pycolmap.Reconstruction(str(d))
            if best is None or rec.num_reg_images() > best.num_reg_images():
                best = rec
    return best


def names(rec):
    return {im.name: im.frame_id for im in rec.images.values() if rec.frame(im.frame_id).has_pose}


def compare_by_name(rec, ref, mpu):
    """compare() needs shared frame ids; frames are matched by image name."""
    a, b = names(rec), names(ref)
    common = sorted(set(a) & set(b))
    # re-key rec onto ref's frame ids through a name map: compare() looks frames up per reconstruction
    import numpy as np
    from gyro_ba import angle, centre, w2c
    A = np.stack([centre(rec, a[n]) for n in common])
    B = np.stack([centre(ref, b[n]) for n in common])
    from gyro_ba import robust_alignment
    s, R, t, Ra = robust_alignment(A, B, [w2c(rec, a[n]).T @ w2c(ref, b[n]) for n in common])
    dc = np.linalg.norm((s * A @ R.T + t) - B, axis=1) * mpu * 1000
    rot = np.array([angle((w2c(rec, a[n]) @ Ra) @ w2c(ref, b[n]).T) for n in common])
    return {"registered": len(a), "common": len(common), "reproj_px": reproj(rec),
            "rot_deg": {"median": float(np.median(rot)), "p90": float(np.percentile(rot, 90)), "max": float(rot.max())},
            "centre_mm": {"median": float(np.median(dc)), "p90": float(np.percentile(dc, 90)), "max": float(dc.max())}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--mpu", type=float, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    ref = pycolmap.Reconstruction(str(a.ref))
    recs = {r.name: largest(r) for r in a.runs}
    out = {"reference_registered": len(names(ref)), "vs_reference": {}, "repeat": {}}
    for name, rec in recs.items():
        out["vs_reference"][name] = compare_by_name(rec, ref, a.mpu)
    groups = {}
    for name in recs:
        groups.setdefault(name.rsplit("_run", 1)[0], []).append(name)
    for g, members in groups.items():
        out["repeat"][g] = {f"{x} vs {y}": compare_by_name(recs[x], recs[y], a.mpu)
                            for x, y in itertools.combinations(members, 2)}
    if a.json:
        a.json.write_text(json.dumps(out, indent=1), encoding="utf-8")

    def fmt(v):
        return (f"reg {v['registered']:>3}  rot med/p90/max {v['rot_deg']['median']:.3f} / {v['rot_deg']['p90']:.3f} / "
                f"{v['rot_deg']['max']:.2f} deg  centre med/p90/max {v['centre_mm']['median']:.2f} / "
                f"{v['centre_mm']['p90']:.2f} / {v['centre_mm']['max']:.1f} mm  reproj {v['reproj_px']:.3f}")
    print(f"reference registers {out['reference_registered']}")
    for name, v in out["vs_reference"].items():
        print(f"  {name:<22} vs ref: {fmt(v)}")
    for g, pairs in out["repeat"].items():
        for k, v in pairs.items():
            print(f"  repeat {k:<36} {fmt(v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
