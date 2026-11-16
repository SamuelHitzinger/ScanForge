"""Write the fiducial board as a printable A4 page: a PDF (the one to print) and a PNG.

    python server/scripts/recon/make_board.py OUT_DIR [--px-per-mm 24]

The board of ``fiducial.DEFAULT_BOARD`` is placed at its true size on a page of exactly
210 x 297 mm, with a 100 mm check line and the line "print at 100 % (no scaling)" below it.
Printer dialogs like to shrink a page to the printable area ("fit to page"); a board printed
that way gives poses at the wrong scale, and the check line is how to notice: lay a ruler on it
after printing.

The PDF draws the board as filled rectangles in millimetres, one per run of black modules, so
it is exact at any printer resolution and no viewer resamples it. The PNG is the same page as
pixels (24 per mm by default, 609.6 dpi, which makes every edge fall on a pixel border) with
its resolution stored in the file; whether a program prints a PNG at true size is up to that
program, so print the PDF.

Page layout, millimetres from the top-left corner of the page: the board 15 from the top and
centred between the sides; the check line 7 below the board, starting at the board's left
edge; two lines of text below that. Nothing is nearer to a page edge than 10 mm, which every
common printer can print (their unprintable border is 3 to 6 mm).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scanforge_server.handheld.recon import fiducial  # noqa: E402

PAGE_MM = (210.0, 297.0)                 # A4
TOP_MM = 15.0                            # page top to the board
EDGE_MM = 10.0                           # nothing is printed nearer to a page edge
CHECK_MM = 100.0
TEXT_MM = 3.5                            # font size
PRINT_NOTE = "print at 100 % (no scaling)"


def layout(spec: fiducial.BoardSpec) -> dict:
    """Where everything goes, millimetres from the page's top-left corner (y down):
    ``board`` (left, top, width, height); ``check`` the rectangles (left, top, width, height) of
    the check line, a 0.5 mm bar with an end tick at each end whose outer edges are 100 mm apart;
    ``text`` [(left, baseline, string), ...]. Raises when the board does not fit the page."""
    width, height = (1000.0 * s for s in spec.size_m)
    left = (PAGE_MM[0] - width) / 2
    bar = TOP_MM + height + 7.0
    lines = [(left, bar + 8.0, f"{PRINT_NOTE} - the line above must measure {CHECK_MM:.0f} mm"),
             (left, bar + 14.0, f"ScanForge board: {spec.squares_x} x {spec.squares_y} squares of {1000 * spec.square_m:g} mm, "
                                f"markers {1000 * spec.marker_m:g} mm, {spec.dictionary}")]
    if left < EDGE_MM or lines[-1][1] > PAGE_MM[1] - EDGE_MM:
        raise ValueError(f"A board of {width:g} x {height:g} mm does not fit an A4 page with the check line and "
                         f"{EDGE_MM:g} mm margins")
    return {"board": (left, TOP_MM, width, height),
            "check": [(left, bar - 0.25, CHECK_MM, 0.5), (left, bar - 2.0, 0.5, 4.0), (left + CHECK_MM - 0.5, bar - 2.0, 0.5, 4.0)],
            "text": lines}


def rectangles(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(column, row, columns, rows) of rectangles that cover exactly the True cells of a grid:
    runs along each row, joined downwards while the same run repeats."""
    out, running = [], {}
    for r in range(ink.shape[0] + 1):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ink[r].astype(np.int8), [0]]))) if r < ink.shape[0] else []
        runs = set(zip(edges[::2], edges[1::2]))
        for run in [run for run in running if run not in runs]:
            first = running.pop(run)
            out.append((int(run[0]), first, int(run[1] - run[0]), r - first))
        for run in runs:
            running.setdefault(run, r)
    return sorted(out, key=lambda rect: (rect[1], rect[0]))


def _number(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def write_pdf(path: Path, spec: fiducial.BoardSpec) -> None:
    """One A4 page. The content stream first scales the unit to a millimetre, so every number in
    it is a length on paper; y counts up from the bottom of the page as in every PDF."""
    page = layout(spec)
    left, top, _, _ = page["board"]
    module = 1000.0 * spec.square_m / spec.modules_per_square

    def rect(x, y_top, w, h):
        return f"{_number(x)} {_number(PAGE_MM[1] - y_top - h)} {_number(w)} {_number(h)} re"

    mm = 72.0 / 25.4
    ops = [f"{mm:.10f} 0 0 {mm:.10f} 0 0 cm", "0 g"]
    ops += [rect(left + c * module, top + r * module, w * module, h * module) for c, r, w, h in rectangles(fiducial.modules(spec))]
    ops.append("f")                                          # one path: abutting rectangles leave no seams
    ops += [rect(*bar) for bar in page["check"]] + ["f"]
    for x, baseline, text in page["text"]:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"BT /F1 {_number(TEXT_MM)} Tf {_number(x)} {_number(PAGE_MM[1] - baseline)} Td ({escaped}) Tj ET")
    stream = "\n".join(ops).encode("latin-1")
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_MM[0] * mm:.4f} {PAGE_MM[1] * mm:.4f}] "
                "/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>").encode("latin-1"),
               b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    Path(path).write_bytes(bytes(out))


def page_image(spec: fiducial.BoardSpec, px_per_mm: int) -> np.ndarray:
    """The page as a uint8 image (0 ink, 255 paper). ``px_per_mm`` must put the page's size and
    the board's corner on whole pixels (any multiple of 2 does for the default board)."""
    page = layout(spec)

    def px(mm_value: float) -> int:
        value = mm_value * px_per_mm
        if abs(value - round(value)) > 1e-6:
            raise ValueError(f"{mm_value:g} mm is not a whole number of pixels at {px_per_mm} px per mm")
        return int(round(value))

    image = np.full((px(PAGE_MM[1]), px(PAGE_MM[0])), 255, np.uint8)
    board = fiducial.board_image(spec, px_per_mm * 25.4)
    left, top = px(page["board"][0]), px(page["board"][1])
    image[top:top + board.shape[0], left:left + board.shape[1]] = board
    for x, y, w, h in page["check"]:
        image[int(round(y * px_per_mm)):int(round((y + h) * px_per_mm)), px(x):px(x + w)] = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    for x, baseline, text in page["text"]:
        # Capital letters about 0.72 of the font size high, as in the PDF's Helvetica.
        scale = 0.72 * TEXT_MM * px_per_mm / cv2.getTextSize("H", font, 1.0, 1)[0][1]
        cv2.putText(image, text, (px(x), int(round(baseline * px_per_mm))), font, scale, 0,
                    max(1, int(round(0.3 * px_per_mm))), cv2.LINE_AA)
    return image


def write_png(path: Path, spec: fiducial.BoardSpec, px_per_mm: int) -> None:
    dpi = px_per_mm * 25.4
    Image.fromarray(page_image(spec, px_per_mm)).save(path, dpi=(dpi, dpi))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--px-per-mm", type=int, default=24, help="resolution of the PNG (default 24 = 609.6 dpi)")
    args = parser.parse_args(argv)
    spec = fiducial.DEFAULT_BOARD
    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = f"board_{spec.squares_x}x{spec.squares_y}_{1000 * spec.square_m:g}mm_{spec.dictionary}"
    write_pdf(args.out_dir / f"{name}.pdf", spec)
    write_png(args.out_dir / f"{name}.png", spec, args.px_per_mm)
    width, height = (1000 * s for s in spec.size_m)
    print(f"{args.out_dir / name}.pdf and .png: board {width:g} x {height:g} mm on A4. {PRINT_NOTE}; "
          f"afterwards the check line must measure {CHECK_MM:.0f} mm.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
