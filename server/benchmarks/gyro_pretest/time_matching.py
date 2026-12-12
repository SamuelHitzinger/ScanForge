"""Time COLMAP's matching (ALIKED + LightGlue and geometric verification, the production settings) on all
pairs and on a pair list, each on a fresh copy of a database whose features are kept and matches cleared.

    python time_matching.py --database <sfm>/database.db --pairs k30.pairs.txt --work <dir> [--skip-exhaustive]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

SERVER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER))

from scanforge_server.handheld.recon import sfm as F  # noqa: E402


def fresh(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    con = sqlite3.connect(target)
    con.execute("delete from matches")
    con.execute("delete from two_view_geometries")
    con.commit()
    con.execute("vacuum")
    con.close()
    return target


def run(args, log: Path) -> float:
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.run([str(F.colmap_executable()), *args], stdout=f, stderr=subprocess.STDOUT,
                              env=F.tool_env()).returncode
    if code:
        raise SystemExit(f"COLMAP failed ({code}), see {log}")
    return time.perf_counter() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--database", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--skip-exhaustive", action="store_true")
    a = ap.parse_args(argv)
    config = F.SfmConfig()
    common = ["--FeatureMatching.type", config.matcher, "--default_random_seed", str(config.seed)]
    out = {}
    db = fresh(a.database, a.work / "pairs.db")
    out["pair_list_s"] = run(["matches_importer", "--database_path", str(db), "--match_list_path", str(a.pairs),
                              "--match_type", "pairs", *common], a.work / "pairs.log")
    out["pairs"] = sum(1 for line in a.pairs.read_text(encoding="utf-8").splitlines() if line.strip())
    print(json.dumps(out), flush=True)
    if not a.skip_exhaustive:
        db = fresh(a.database, a.work / "exhaustive.db")
        out["exhaustive_s"] = run(["exhaustive_matcher", "--database_path", str(db), *common], a.work / "exhaustive.log")
    (a.work / "timing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
