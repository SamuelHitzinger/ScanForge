"""Printable ScanForge scale sheet: four ArUco markers with known geometry on A4.

The layout (marker corner positions in millimetres on the sheet) is the single source of truth
for both the printable PDF/PNG and the scale estimation in the pipeline. Using distances between
corners of DIFFERENT markers (up to ~170 mm apart) gives a much better scale estimate than a single
marker's 40 mm edge.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DICTIONARY = "DICT_4X4_50"
MARKER_MM = 40.0
PAGE_MM = (210.0, 297.0)
DPI = 300
# top-left corner of each marker on the page (mm), ids 0..3
MARKER_ORIGINS_MM = {0: (25.0, 40.0), 1: (145.0, 40.0), 2: (25.0, 200.0), 3: (145.0, 200.0)}


def layout() -> dict[int, np.ndarray]:
    """Marker id -> 4x2 corner coordinates in mm (ArUco order: TL, TR, BR, BL)."""
    out = {}
    for mid, (x, y) in MARKER_ORIGINS_MM.items():
        out[mid] = np.array([[x, y], [x + MARKER_MM, y], [x + MARKER_MM, y + MARKER_MM], [x, y + MARKER_MM]])
    return out


def _mm(v: float) -> int:
    return int(round(v / 25.4 * DPI))


def render(out_dir: Path) -> dict[str, Path]:
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = _mm(PAGE_MM[0]), _mm(PAGE_MM[1])
    page = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(page)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    size_px = _mm(MARKER_MM)
    for mid, (x, y) in MARKER_ORIGINS_MM.items():
        marker = cv2.aruco.generateImageMarker(dictionary, mid, size_px)
        page.paste(Image.fromarray(marker), (_mm(x), _mm(y)))
    try:
        font = ImageFont.truetype("arial.ttf", 46)
        small = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = small = ImageFont.load_default()
    # 100 mm check line
    y0 = _mm(140)
    draw.line([(_mm(55), y0), (_mm(155), y0)], fill=0, width=6)
    for xm in (55, 155):
        draw.line([(_mm(xm), y0 - 30), (_mm(xm), y0 + 30)], fill=0, width=6)
    draw.text((_mm(55), y0 + 45), "This line must measure exactly 100 mm", font=small, fill=0)
    draw.text((_mm(25), _mm(15)), "ScanForge scale sheet - print at 100% (no 'fit to page')", font=font, fill=0)
    draw.text((_mm(25), _mm(260)), "Lay flat next to the object. Keep it visible in many photos.", font=small, fill=0)
    draw.text((_mm(25), _mm(272)), "Don't cover the black squares. Measure the line; if it isn't 100 mm,", font=small, fill=0)
    draw.text((_mm(25), _mm(284)), "enter the measured length in the app.", font=small, fill=0)

    png = out_dir / "scanforge-scale-sheet.png"
    pdf = out_dir / "scanforge-scale-sheet.pdf"
    page.save(png, dpi=(DPI, DPI))
    page.convert("RGB").save(pdf, resolution=DPI)
    meta = out_dir / "scanforge-scale-sheet.json"
    meta.write_text(json.dumps({"dictionary": DICTIONARY, "marker_mm": MARKER_MM, "page_mm": PAGE_MM,
                                "markers": {str(k): v.tolist() for k, v in layout().items()}}, indent=1))
    return {"png": png, "pdf": pdf, "json": meta}


if __name__ == "__main__":
    import sys
    print(render(Path(sys.argv[1] if len(sys.argv) > 1 else ".")))
