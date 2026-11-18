"""Per-feature scorer of printed benchmark scans (scanforge_server/handheld/recon/feature_score.py), proved on
simulated scans: the CAD reference with known injected errors must come back as those errors."""
import csv
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from scanforge_server.handheld.recon import feature_score as fs

DATA = Path.home() / "ScanForgeServer" / "data" / "print_models"
V3 = DATA / "v3" / "manifest.json"
COMPOSITE = DATA / "composite_v2" / "manifest.json"
pytestmark = pytest.mark.skipif(not V3.exists() or not COMPOSITE.exists(), reason="print_models v3 / composite_v2 not built")
pytest.importorskip("skimage")

P = fs.Params(cad_density=2.5, scan_density=1.6, coarse_seeds=3)
_RUNS = {}


def run(manifest, name, **sim):
    key = (str(manifest), name, tuple(sorted((k, str(v)) for k, v in sim.items())))
    if key not in _RUNS:
        cad = fs.get_cad(manifest, name, P)
        V, F, _ = fs.simulate(cad.V, cad.F, obj=cad.obj, **sim)
        _RUNS[key] = fs.score(V, F, manifest, name, params=P, cad_baseline=not sim)   # the CAD floor: clean runs
    return _RUNS[key]


def feats(result, scale_removed=False):
    return {f["id"]: f for f in result["features_scale_removed" if scale_removed else "features"]}


@pytest.mark.parametrize("manifest,name", [(V3, "ball_bar"), (V3, "step_gauge"), (V3, "groove_fan")])
def test_clean_scan_scores_zero(manifest, name):
    r = run(manifest, name)
    assert r["schema"] == fs.SCHEMA
    assert abs(r["scale"]["error_pct"]) < 0.01
    scored = [f for f in r["features"] if f["status"] == "scored"]
    assert scored and not [f for f in r["features"] if f["status"] in ("absent", "ill_conditioned")]
    for f in scored:
        # the CAD scored by itself sets the floor (tessellation, ray spacing); the clean scan sits on it
        assert abs(f["cad_self"] - f["nominal"]) < 0.05, f
        assert abs(f["measured"] - f["cad_self"]) < 0.01 + 1e-3 * abs(f["nominal"]), f
        if f.get("form"):
            assert f["form"]["range"] < 0.02, f
        assert f["points"] > 0


def test_scale_error_is_measured_from_lengths_and_removed_from_shape():
    for name in ("ball_bar", "step_gauge"):
        clean, scaled = run(V3, name), run(V3, name, scale=1.01)
        assert abs(scaled["scale"]["error_pct"] - 1.0) < 0.05, scaled["scale"]
        assert scaled["scale"]["method"].startswith("unidirectional")
        a, b = feats(clean), feats(scaled, scale_removed=True)
        for fid, f in a.items():
            if f["status"] != "scored" or b[fid]["status"] != "scored":
                continue
            assert abs(b[fid]["measured"] - f["measured"]) < 0.02, (fid, f["measured"], b[fid]["measured"])
            if f.get("form"):
                assert abs(b[fid]["form"]["range"] - f["form"]["range"]) < 0.02
    # as measured the scale shows: spacings and steps are 1 % long
    s = feats(run(V3, "ball_bar", scale=1.01))
    assert abs(s["spacing:sphere_a|sphere_b"]["measured"] / 72.2069 - 1.01) < 2e-4
    st = feats(run(V3, "step_gauge", scale=1.01))
    assert abs(st["step_6:tread_6|tread_5"]["measured"] - 15.15) < 0.01


def test_surface_offset_is_not_a_length_error():
    r = run(V3, "ball_bar", offset=0.3)
    f = feats(r)
    for k in "abc":
        assert abs(f[f"sphere_{k}"]["error"] - 0.6) < 0.02, f[f"sphere_{k}"]
        assert f[f"sphere_{k}"]["form"]["range"] < 0.02
    for k in ("ab", "ac", "bc"):
        sp = f[f"spacing:sphere_{k[0]}|sphere_{k[1]}"]
        assert abs(sp["error"]) < 0.01
    assert abs(r["scale"]["error_pct"]) < 0.02
    assert abs(r["scale"]["offset_mm"] - 0.3) < 0.02
    # a global similarity fit takes the fat scan for a larger one; the lengths do not
    assert r["scale"]["similarity_scale_comparison_only"] > 1.003
    g = feats(run(V3, "step_gauge", offset=0.3))
    for fid, x in g.items():
        if x["kind"] == "step":
            assert abs(x["error"]) < 0.01, x
        if x["kind"] == "plane" and x["status"] == "scored":
            assert x["form"]["range"] < 0.01
            assert abs(x["error"] - 0.3) < 0.02, x


def test_rounded_edges_fill_v_grooves_by_the_expected_amount():
    r_ = 1.0
    r = run(V3, "groove_fan", round_r=r_, voxel=0.35)
    f = feats(r)
    for fid, x in f.items():
        if x["kind"] != "groove":
            continue
        a = x["apex_angle_deg"]
        expected = x["nominal"] - r_ * (1 / math.sin(math.radians(a / 2)) - 1)
        assert abs(x["measured"] - expected) < 0.1, (fid, x["measured"], expected)
    lad = r["ladders"]["as_measured"]["grooves_apex_angle_deg"]
    assert lad["smallest_recovered_strict"] >= 45          # clean: 20 degrees
    assert run(V3, "groove_fan")["ladders"]["as_measured"]["grooves_apex_angle_deg"]["smallest_recovered_strict"] == 20
    top = f["implicit_+z@18"]                                  # the flat top away from the edges is untouched
    assert top["form"]["range"] < 0.03 and abs(top["error"]) < 0.02


def test_rounding_separates_narrow_bars():
    r = run(V3, "relief_tile", round_r=1.0, voxel=0.35)
    lad = r["ladders"]["as_measured"]
    clean = run(V3, "relief_tile")["ladders"]["as_measured"]
    assert clean["bars_width_mm"]["smallest_recovered"] == 1.2
    assert lad["bars_width_mm"]["smallest_recovered"] > 1.2      # moves to wider bars
    f = feats(r)
    assert abs(f["top"]["error"]) < 0.02 and f["top"]["form"]["range"] < 0.03
    assert abs(f["pad_+1.2"]["measured"] - 1.2) < 0.05            # 12 mm pads keep their height in the middle


def test_deleted_ball_is_absent_not_zero():
    r = run(V3, "ball_bar", delete=("sphere_c",))
    f = feats(r)
    assert f["sphere_c"]["status"] == "absent" and "error" not in f["sphere_c"]
    assert f["spacing:sphere_a|sphere_c"]["status"] == "absent"
    assert f["sphere_a"]["status"] == "scored" and abs(f["sphere_a"]["error"]) < 0.02
    assert any("sphere_c" in w for w in r["warnings"])


def test_deleted_hole_is_absent_not_zero():
    r = run(COMPOSITE, "mechanical", delete=("hole_6x12",))
    f = feats(r)
    assert f["hole_6x12"]["status"] == "absent"
    for h in ("hole_9x4.5", "hole_7.5x7.5", "hole_4.5x13.5"):
        assert f[h]["status"] == "scored" and abs(f[h]["error"]) < 0.02
        assert f[h]["diameter_status"] == "scored" and abs(f[h]["diameter_error"]) < 0.05
    assert f["step_1:tread_0|top"]["status"] == "scored" and abs(f["step_1:tread_0|top"]["error"]) < 0.01


def test_random_pose_noise_and_holes():
    r = run(V3, "ball_bar", pose=True, noise=0.1, holes=25, seed=3)
    assert r["registration"]["coarse"].startswith("compare_models")
    f = feats(r)
    for k in "abc":
        assert f[f"sphere_{k}"]["status"] == "scored"
        assert abs(f[f"sphere_{k}"]["error"]) < 0.05
        assert 0.2 < f[f"sphere_{k}"]["form"]["range"] < 1.2      # noise shows as form error, as it should
    assert abs(r["scale"]["error_pct"]) < 0.05
    assert r["registration"]["residual"]["median_abs_mm"] < 0.1


def test_keyed_prism_turn_is_chosen_by_the_key():
    cad = fs.get_cad(V3, "keyed_prism", P)
    V, F, _ = fs.simulate(cad.V, cad.F)
    T = fs._rot([0, 0, 1], 120)                       # the scan sits at another of the twelve turns
    r = fs.score(fs.gt_eval.apply(T, V), F, V3, "keyed_prism", params=P)
    assert r["registration"]["turn"]["turn"] == "z 240 deg"
    key = feats(r)["key"]
    assert key["status"] == "scored" and abs(key["measured"] - 3.75) < 0.02


def test_measured_print_values_become_the_references(tmp_path):
    """A print 1 % too large, measured with calipers: against the print the scan is right, against the CAD 1 %."""
    sheet = tmp_path / "sheet.csv"
    with open(DATA / "v3" / "inspection_sheet.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with open(sheet, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["object", "dimension", "nominal_mm", "measured_mm"])
        w.writeheader()
        for row in rows:
            if row["object"] == "01_step_gauge":
                row["measured_mm"] = f"{float(row['nominal_mm']) * 1.01:.4f}"
            w.writerow(row)
    cad = fs.get_cad(V3, "step_gauge", P)
    V, F, _ = fs.simulate(cad.V, cad.F, scale=1.01)
    r = fs.score(V, F, V3, "step_gauge", params=P, sheet_path=sheet)
    insp = {m["dimension"]: m for m in r["inspection"]["mapped"]}
    assert {"riser 1 height", "riser 6 height", "overall size along x", "overall size along z"} <= set(insp)
    m = insp["riser 6 height"]
    assert abs(m["scan_vs_print_mm"]) < 0.01 and abs(m["scan_vs_cad_mm"] - 0.15) < 0.01
    assert abs(insp["overall size along x"]["scan_vs_print_mm"]) < 0.02
    assert abs(r["scale"]["error_pct"]) < 0.05                      # scale against the print
    assert any(x["reference_source"].startswith("print") for x in r["scale"]["lengths"] if x.get("used"))


def test_cli_prints_a_table(tmp_path, capsys):
    import trimesh
    spec = importlib.util.spec_from_file_location("score_print", Path(__file__).resolve().parents[1] / "scripts" / "recon" / "score_print.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cad = fs.get_cad(V3, "angle_block", P)
    V, F, _ = fs.simulate(cad.V, cad.F)
    path = tmp_path / "scan.ply"
    trimesh.Trimesh(V / 1000, F, process=False).export(path)
    out = tmp_path / "r.json"
    assert mod.main([str(path), "--manifest", str(V3), "--object", "03_angle_block", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "angle:side_45|side_30" in text and out.exists()
    import json
    r = json.loads(out.read_text(encoding="utf-8"))
    errs = [abs(f["error"]) for f in r["features"] if f["kind"] == "angle"]
    assert len(errs) == 10 and max(errs) < 0.01


def test_partial_fits_are_ill_conditioned_not_numbers():
    """A ball seen only as a small cap, a tread seen only as a strip: no number, status ill_conditioned."""
    import trimesh
    cad = fs.get_cad(V3, "ball_bar", P)
    V, F, _ = fs.simulate(cad.V, cad.F)
    c = np.array([3.0, 36.0, 15.1706])
    C = V[F].mean(1)
    d = C - c
    on_c = np.abs(np.linalg.norm(d, axis=1) - 12.0) < 0.3
    polar = np.degrees(np.arccos(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1)))
    r = fs.score(V, F[~(on_c & (polar > 40))], V3, "ball_bar", params=P)    # an 80 degree cap is left
    f = feats(r)
    assert f["sphere_c"]["status"] == "ill_conditioned" and "measured" not in f["sphere_c"]
    assert f["spacing:sphere_a|sphere_c"]["status"] == "ill_conditioned"
    assert f["sphere_a"]["status"] == "scored"

    cad = fs.get_cad(V3, "step_gauge", P)
    V, F, _ = fs.simulate(cad.V, cad.F)
    C = V[F].mean(1)
    tread6 = (np.abs(C[:, 2] - 49.5) < 1e-6) & (C[:, 0] < 53.5)            # keep a 4 mm strip of a 16.5 mm tread
    g = feats(fs.score(V, F[~tread6], V3, "step_gauge", params=P))
    assert g["tread_6"]["status"] == "ill_conditioned"
    assert g["step_6:tread_6|tread_5"]["status"] == "ill_conditioned"
    assert g["step_5:tread_5|tread_4"]["status"] == "scored"


# --- review fixes (Sol, 2026-11-18) -------------------------------------------------------------------------

def test_anisotropic_stretch_is_reported_per_direction_not_averaged_away():
    """z stretched 1 %, x and y not: no direction is rejected as outliers, the anisotropy is reported, and the
    scale removal takes z alone back."""
    r = run(V3, "step_gauge", scale=(1.0, 1.0, 1.01))
    sc = r["scale"]
    assert sc["anisotropy"] is not None and abs(sc["anisotropy"]["max_difference_pct"] - 1.0) < 0.05
    by_axis = {tuple(abs(v) for v in d["axis"]): d for d in sc["per_direction"]}
    assert abs(by_axis[(0.0, 0.0, 1.0)]["error_pct"] - 1.0) < 0.05 and abs(by_axis[(1.0, 0.0, 0.0)]["error_pct"]) < 0.05
    assert abs(sc["per_axis"]["z"]["error_pct"] - 1.0) < 0.05 and abs(sc["per_axis"]["x"]["error_pct"]) < 0.05
    assert all(x.get("used", True) for x in sc["lengths"] if x["kind"] == "uni")
    assert abs(sc["offset_mm"]) < 0.02
    assert any("anisotropic" in w for w in r["warnings"])
    f, fb = feats(r), feats(r, scale_removed=True)
    assert abs(f["step_6:tread_6|tread_5"]["error"] - 0.15) < 0.01
    assert abs(fb["step_6:tread_6|tread_5"]["error"]) < 0.01
    assert run(V3, "step_gauge", scale=1.01)["scale"]["anisotropy"] is None


def test_bulge_beyond_the_band_is_not_read_as_flat():
    r = run(V3, "step_gauge", bulge=(((30.0, -27.0, 17.0), 6.0, 3.0),))
    side = feats(r)["implicit_-y@27"]
    assert side["status"] == "deviates"
    assert side["beyond_band"]["max_deviation_mm"] > 2.5 and side["beyond_band"]["largest_patch_mm2"] > 0.5
    assert r["summaries"]["as_measured"]["plane_flatness_range_mm"]["max"] < 0.01    # left out, not averaged in
    assert any("beyond the band" in w for w in r["warnings"])
    assert feats(run(V3, "step_gauge"))["implicit_-y@27"]["beyond_band"]["points"] == 0


def test_missing_reference_surface_gives_no_depth():
    r = run(COMPOSITE, "mechanical", delete_boxes=(((-60, -40, 32.99), (60, 40, 33.01)),))
    f = feats(r)
    assert f["top"]["status"] == "absent"
    for h in ("hole_9x4.5", "hole_7.5x7.5", "hole_6x12", "hole_4.5x13.5", "hole_6x21_cross"):
        assert f[h]["status"] == "no_reference" and "measured" not in f[h], f[h]
    lad = r["ladders"]["as_measured"]["holes_depth_over_diameter"]
    assert lad["smallest_recovered"] is None
    assert f["step_5:tread_4|tread_3"]["status"] == "scored"         # the stair keeps its own surfaces


def test_ambiguous_sheet_row_is_not_used_unless_resolved():
    r = run(COMPOSITE, "mechanical", delete=("hole_6x12",))
    cad = fs.get_cad(COMPOSITE, "mechanical", P)
    res = r["features"]
    rows = [{"dimension": "hole diameter 6", "nominal_mm": 6.0, "measured_mm": 6.05},
            {"dimension": "hole diameter 9", "nominal_mm": 9.0, "measured_mm": 9.1}]
    bare = fs.map_sheet(rows, cad, res, explicit={})
    assert [a["dimension"] for a in bare["ambiguous"]] == ["hole diameter 6"]
    assert set(bare["ambiguous"][0]["candidates"]) == {"hole_6x12", "hole_6x21_cross"}
    assert [m["dimension"] for m in bare["mapped"]] == ["hole diameter 9"]
    table = fs.map_sheet(rows, cad, res)
    m6 = [m for m in table["mapped"] if m["dimension"] == "hole diameter 6"][0]
    assert m6["feature"] == "hole_6x12" and m6["mapped_by"] == "explicit table" and not table["ambiguous"]


def test_offset_is_unobservable_without_an_opposing_datum():
    r = run(V3, "step_gauge", offset=0.3, delete_boxes=(((-70, -40, -1), (70, 40, 0.01)),))
    f = feats(r)
    for k in range(7):
        t = f[f"tread_{k}"]
        assert t["offset_observable"] is False and t["status"] == "scored"   # number kept, flagged
    assert f["riser_5"]["offset_observable"] is True and abs(f["riser_5"]["error"] - 0.3) < 0.02
    off = r["summaries"]["as_measured"]["plane_offset_error_mm"]
    assert abs(off["mean"] - 0.3) < 0.02                                    # the absorbed treads are left out
    assert any("not observable" in w for w in r["warnings"])
    assert all(abs(x["error"]) < 0.01 for x in f.values() if x["kind"] == "step" and x["status"] == "scored")
    assert feats(run(V3, "step_gauge", offset=0.3))["tread_3"]["offset_observable"] is True
