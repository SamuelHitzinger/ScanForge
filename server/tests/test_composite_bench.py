"""Fast checks of the composite benchmark harness (server/benchmarks/composite_bench.py); no GPU, no real scans."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

SERVER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("composite_bench", SERVER / "benchmarks" / "composite_bench.py")
cb = importlib.util.module_from_spec(spec)
sys.modules["composite_bench"] = cb
spec.loader.exec_module(cb)


def test_object_names_and_scan_ids():
    assert cb.resolve_object("2") == "02_mechanical"
    assert cb.resolve_object("benchy") == "03_benchy"
    assert cb.resolve_object("05_near_symmetric") == "05_near_symmetric"
    with pytest.raises(SystemExit):
        cb.resolve_object("duck")
    assert cb.scan_id_for("01_control", "static", "flip", 2) == "r2_01_control_static_flip"


def test_tree_digest_changes_with_any_byte(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"123")
    (tmp_path / "y.json").write_text("{}")
    first = cb.tree_digest(tmp_path)
    assert first["files"] == 2 and first["bytes"] == 5
    (tmp_path / "a" / "x.bin").write_bytes(b"124")
    assert cb.tree_digest(tmp_path)["tree_sha256"] != first["tree_sha256"]


def test_surface_scores_leave_out_the_grip():
    reference = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
    reference.apply_translation((0, 0, 0.02))
    model = reference.copy()
    low = model.vertices[:, 2] < 0.001          # push the bottom face 3 mm down: only the grip box holds it
    model.vertices[low, 2] -= 0.003
    boxes = [(np.array([-0.03, -0.03, -0.001]), np.array([0.03, 0.03, 0.0015]))]
    kept = cb.surface_scores(model, reference, np.eye(4), boxes, samples=40000)
    whole = cb.surface_scores(model, reference, np.eye(4), [], samples=40000)
    assert kept["grip_excluded_reference_share"] > 0.1
    assert kept["completeness"]["p90_mm"] < whole["completeness"]["p90_mm"]
    same = cb.surface_scores(reference, reference, np.eye(4), boxes, samples=40000)
    assert same["fscore_1mm"] > 0.99 and same["accuracy"]["median_mm"] < 0.3


def test_grip_boxes_come_from_the_manifest():
    if not (cb.TRUTH / "manifest.json").exists():
        pytest.skip("composite_v2 truth not on this machine")
    for obj in cb.OBJECTS:
        assert len(cb.grip_boxes_m(obj)) == 1


def test_report_marks_direction(tmp_path, capsys):
    for tag, acc in (("a", 0.5), ("b", 0.4)):
        run = tmp_path / "runs" / tag
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"tier": "recon", "commit": "abc", "dirty": False}))
        row = {"scan_id": "r1_02_mechanical_static_first", "status": "scored", "acc_med_mm": acc, "f2mm": 0.8}
        (run / "results.json").write_text(json.dumps({"results": [row]}))
    cb.main(["--root", str(tmp_path), "report", "--tags", "a,b"])
    out = capsys.readouterr().out
    assert "-0.10 ✓" in out and "02_mechanical_static_first" in out


def _run(root, tag, rows):
    run = root / "runs" / tag
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"tier": "recon", "commit": "abc", "dirty": False}))
    (run / "results.json").write_text(json.dumps({"results": rows}))


def test_report_size_closer_to_zero_and_never_pairs_different_recordings(tmp_path, capsys):
    base = {"scan_id": "r1_01_control_in_hand_first", "status": "scored", "tree_sha256": "t1"}
    _run(tmp_path, "a", [{**base, "size_err_pct": 1.0}, {**base, "scan_id": "r1_x", "tree_sha256": "old"}])
    _run(tmp_path, "b", [{**base, "size_err_pct": 3.0}, {**base, "scan_id": "r1_x", "tree_sha256": "retake"}])
    cb.main(["--root", str(tmp_path), "report", "--tags", "a,b"])
    out = capsys.readouterr().out
    assert "+2.00 ✗" in out
    assert "not comparable" in out


def test_finish_merges_results_and_keeps_one_ledger_line_per_scan(tmp_path):
    run = tmp_path / "runs" / "t"
    run.mkdir(parents=True)
    info = {"tag": "t", "commit": "abcdef123456", "dirty": False, "tier": "recon"}
    cb.finish(run, info, [{"scan_id": "s1", "f2mm": 0.5}, {"scan_id": "s2", "f2mm": 0.6}], tmp_path)
    cb.finish(run, info, [{"scan_id": "s1", "f2mm": 0.7}], tmp_path)       # a rescore of one scan
    rows = {r["scan_id"]: r for r in json.loads((run / "results.json").read_text())["results"]}
    assert rows["s1"]["f2mm"] == 0.7 and rows["s2"]["f2mm"] == 0.6
    ledger = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert sorted(x["scan_id"] for x in ledger) == ["s1", "s2"]


def test_headline_keeps_unscored_features_unknown():
    surf = {"accuracy": {"median_mm": 1, "p90_mm": 2}, "completeness": {"median_mm": 1, "p90_mm": 2},
            "fscore_1mm": 0.5, "fscore_2mm": 0.8}
    score = {"status": "scored", "features_status": "failed", "surface_grip_excluded": {"rigid": surf},
             "size_error": 0.01, "model_sha256": "m", "features": {"error": "x"}}
    line = cb.headline(score, {"status": "model"})
    assert line["status"] == "scored+features_failed" and "feat_missing" not in line
    assert cb.headline(None, {"status": "model"})["status"] == "score_failed"
