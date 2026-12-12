"""Largest model of a mapper run (or a text/binary model dir) -> COLMAP text model."""
import sys
from pathlib import Path
import pycolmap
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cands = [d for d in (src / "sparse").iterdir() if d.is_dir()] if (src / "sparse").is_dir() else [src]
best = max((pycolmap.Reconstruction(str(d)) for d in cands), key=lambda r: r.num_reg_images())
dst.mkdir(parents=True, exist_ok=True)
best.write_text(str(dst))
print(dst, best.num_reg_images())
