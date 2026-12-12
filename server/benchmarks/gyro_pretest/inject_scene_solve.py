"""Write the scene solve of one comparison arm as ``<out>/injected_scene.npz`` for evaluate_injected.py.

    python inject_scene_solve.py --source <result dir> --model <text model dir> --job <job dir> --out <arm dir>

The model (COLMAP text) is read the way the pipeline reads COLMAP (``sfm._read``), with the original solve's
intrinsics, size and stats. Without ``--model`` the original solve ``<source>/sfm/scene/sfm.npz`` is written
unchanged (the control arm), so every arm goes through the same injection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SERVER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER))

from scanforge_server.handheld.recon import sfm as F  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    a.out.mkdir(parents=True)
    original = F.SfmResult.load(a.source / "sfm" / "scene" / "sfm.npz")
    solved = original
    if a.model:
        solved = F._read(a.model, original.K, original.size)
        stats = dict(original.stats)
        stats.update(frames_registered=len(solved.poses), points=len(solved.points),
                     unregistered=sorted(set(original.poses) - set(solved.poses)), injected_from=str(a.model))
        solved.stats = stats
    solved.save(a.out / "injected_scene.npz")
    (a.out / "injected.json").write_text(json.dumps({"source": str(a.source), "model": str(a.model) if a.model else None,
                                                    "poses": len(solved.poses), "points": len(solved.points)}),
                                         encoding="utf-8")
    print(f"prepared {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
