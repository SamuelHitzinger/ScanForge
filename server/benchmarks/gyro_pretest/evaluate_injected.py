"""evaluate_job.py with the scene pose solve replaced by a given SfmResult; everything else as in production.

    python evaluate_injected.py --scene-npz <sfm.npz> -- <evaluate_job arguments>

Any ``sfm.run_sfm`` call whose work folder is named ``scene`` returns the injected solve instead of solving;
the object-only solve, the gyro check, the reduction to the object, the depth scale, the outline consensus,
stereo and the shape prior run unchanged. Used for every arm of a comparison, the control included (its
npz is the original solve), so the arms differ in the poses only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

SERVER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "scripts" / "recon"))

from scanforge_server.handheld.recon import sfm as F  # noqa: E402
import evaluate_job  # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    split = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene-npz", type=Path, required=True)
    a = ap.parse_args(argv[:split])
    injected = F.SfmResult.load(a.scene_npz)
    original = F.run_sfm
    calls = []

    def run_sfm(obs, segment, work, *args, **kwargs):
        if Path(work).name == "scene":
            calls.append(str(work))
            print(f"[inject] scene solve replaced by {a.scene_npz} ({len(injected.poses)} poses)", flush=True)
            return injected
        return original(obs, segment, work, *args, **kwargs)

    with patch.object(F, "run_sfm", side_effect=run_sfm):
        code = evaluate_job.main(argv[split + 1:])
    if not calls:
        print("[inject] WARNING: the scene solve was never asked for", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
