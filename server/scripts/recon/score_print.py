"""Score a scan of a printed benchmark object feature by feature (VDI/VDE 2634 Part 2 style).

    python server/scripts/recon/score_print.py SCAN_MESH --manifest .../print_models/v3/manifest.json --object 02_ball_bar
        [--measured inspection_sheet.csv] [--out result.json] [--units auto|m|mm]

SCAN_MESH is any mesh trimesh reads (PLY, GLB, OBJ, STL), in metres or millimetres (``--units auto``
takes metres when the scan is smaller than 2 units). It may be in any pose: a scan that is not already in
the manifest frame is placed by the coarse alignment of compare_models.py, then fitted rigidly (never with
a scale) on the datum surfaces. With ``--measured`` (the inspection sheet with measured_mm filled in) every
mapped dimension is reported against the CAD and against the measured print, and the measured values are
the references of the lengths that give the scale. Library: scanforge_server/handheld/recon/feature_score.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scanforge_server.handheld.recon import feature_score  # noqa: E402


def _f(x, k=3):
    return "-" if x is None else f"{x:.{k}f}"


def table(result) -> str:
    sc = result["scale"]
    reg = result["registration"]
    lines = [f"{result['object']} ({result['manifest']['set']})",
             f"registration: {reg['coarse']}; datum residual median {_f(reg['residual']['median_abs_mm'])} mm"
             + (f"; turn {reg['turn']['turn']}" if reg.get("turn") else ""),
             f"scale: {_f(sc['error_pct'])} % ({sc['method']}); surface offset {_f(sc['offset_mm'])} mm; "
             f"global similarity scale (comparison only) {_f(sc['similarity_scale_comparison_only'], 5)}"
             + ("" if not sc.get("anisotropy") else "\nANISOTROPIC scale, per axis %: " +
                ", ".join(f"{a} {_f(v['error_pct'])}{'' if v['measured'] else ' (not measured)'}" for a, v in sc["per_axis"].items())),
             f"surface deviation scan->CAD: signed mean {_f(result['surface_deviation']['signed_mm']['mean'])}, "
             f"|d| p90 {_f(result['surface_deviation']['abs_mm']['p90'])}, max {_f(result['surface_deviation']['abs_mm']['max'])} mm; "
             f"CAD covered within 1 mm {_f(result['surface_deviation']['cad_coverage_within_1mm'], 3)}",
             "",
             f"{'feature':34s} {'kind':10s} {'status':15s} {'nominal':>9s} {'measured':>9s} {'error':>8s} {'ratio':>6s} {'form':>7s} {'pts':>6s}"]
    for r in result["features"]:
        if r["kind"] == "plane" and r.get("implicit"):
            continue
        form = (r.get("form") or {}).get("range")
        status = r["status"] + ("*" if r.get("offset_observable") is False else "")
        lines.append(f"{r['id'][:34]:34s} {r['kind'][:10]:10s} {status[:15]:15s} {_f(r.get('nominal')):>9s} "
                     f"{_f(r.get('measured')):>9s} {_f(r.get('error')):>8s} {_f(r.get('ratio'), 2):>6s} {_f(form):>7s} {r.get('points', 0):>6d}")
    if any(r.get("offset_observable") is False for r in result["features"]):
        lines.append("* offset along the normal not observable (no datum faces against it): number kept, not in the summaries")
    implicit = [r for r in result["features"] if r["kind"] == "plane" and r.get("implicit")]
    if implicit:
        flat = [r["form"]["range"] for r in implicit if r["status"] == "scored"]
        lines.append(f"(+ {len(implicit)} unlisted CAD planes scored; flatness max {_f(max(flat) if flat else None)} mm)")
    lines.append("")
    lines.append("summaries (as measured | scale removed): mean, std, p90 |e|, max |e|")
    sa, sb = result["summaries"]["as_measured"], result["summaries"]["scale_removed"] or {}
    for k, v in sa.items():
        if k == "status_counts" or v is None:
            continue
        w = sb.get(k)
        lines.append(f"  {k:28s} {_f(v['mean'])} {_f(v['std'])} {_f(v['p90'])} {_f(v['max'])}"
                     + (f"  |  {_f(w['mean'])} {_f(w['std'])} {_f(w['p90'])} {_f(w['max'])}" if w else ""))
    lines.append(f"  status counts: {sa['status_counts']}")
    lad = {k: v for k, v in result["ladders"]["as_measured"].items() if not k.startswith("_")}
    if lad:
        lines.append("ladders (hardest member recovered >= 50 % / >= 90 %): " +
                     "; ".join(f"{k}: {v['smallest_recovered']} / {v['smallest_recovered_strict']}" for k, v in lad.items()))
    if result.get("inspection"):
        lines.append("inspection sheet:")
        for m in result["inspection"]["mapped"]:
            lines.append(f"  {m['dimension']:30s} CAD {_f(m['nominal_mm'])} print {_f(m['measured_print_mm'])} scan {_f(m['scan_mm'])}"
                         f"  scan-CAD {_f(m['scan_vs_cad_mm'])} scan-print {_f(m['scan_vs_print_mm'])}")
        for a in result["inspection"].get("ambiguous", []):
            lines.append(f"  {a['dimension']:30s} AMBIGUOUS: {', '.join(a['candidates'])} (not used)")
        if result["inspection"]["unmapped"]:
            lines.append("  not mapped: " + "; ".join(result["inspection"]["unmapped"]))
    for w in result["warnings"]:
        lines.append(f"warning: {w}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scan", type=Path)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--object", required=True, help="NN_name, name or id")
    ap.add_argument("--measured", type=Path, help="inspection_sheet.csv with measured_mm filled in")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--units", choices=["auto", "m", "mm"], default="auto")
    a = ap.parse_args(argv)
    mesh = trimesh.load(a.scan, force="mesh", process=False)
    result = feature_score.score(mesh.vertices, mesh.faces, a.manifest, a.object, units=a.units, sheet_path=a.measured)
    result["scan"] = str(a.scan)
    if a.out:
        a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(table(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
