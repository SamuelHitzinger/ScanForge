"""A clean handheld segmentation continues past the object review by itself, once per revision."""
import json

from scanforge_server import jobs
from scanforge_server.handheld.provenance import atomic_json


def job_with_masks(root, status, revision="0123456789abcdef"):
    (root / f"hh/masks/{revision}").mkdir(parents=True)
    atomic_json(root / "hh/masks/current.json", {"revision": revision})
    atomic_json(root / f"hh/masks/{revision}/report.json", {"status": status, "frames": []})
    return {"input_type": "handheld", "auto_confirm": False}


def test_clean_revision_passes_once_and_a_reopened_review_waits(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs.settings, "handheld_auto_review", True)
    job = job_with_masks(tmp_path, "ok")
    assert jobs.review_passes(job, tmp_path) and jobs.auto_review_revision(job, tmp_path) == "0123456789abcdef"
    job["review_approval"] = {"gate": "review", "mask_revision": "0123456789abcdef", "auto": True}
    assert not jobs.review_passes(job, tmp_path)  # reopened: the user wants to look again


def test_doubtful_segmentation_or_disabled_setting_waits_for_the_user(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs.settings, "handheld_auto_review", True)
    assert not jobs.review_passes(job_with_masks(tmp_path / "a", "needs_review"), tmp_path / "a")
    monkeypatch.setattr(jobs.settings, "handheld_auto_review", False)
    assert not jobs.review_passes(job_with_masks(tmp_path / "b", "ok"), tmp_path / "b")
    assert jobs.review_passes({**job_with_masks(tmp_path / "c", "ok"), "auto_confirm": True}, tmp_path / "c")
