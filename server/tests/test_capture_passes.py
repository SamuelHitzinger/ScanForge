"""Recordings of one object (the app's project) are kept together and exposed together (2026-11-18, R7 phone side).
Each pass stays its own job; nothing joins them."""

import json
import subprocess
from pathlib import Path

from scanforge_server.handheld import passes
from scanforge_server.jobs import JobStore

GROUP = "6F1C2D3E-4A5B-4C6D-8E7F-901234567890"


def _job(store, name, manifest, *, stored=True):
    job = store.create(name, "handheld")
    root = store.dir(job["id"]) / "bundle" / "rec"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    changes = {"recording": {"root": "bundle/rec", "errors": [], "warnings": []}}
    if stored:                                   # what stages.prepare records since 2026-11-18
        changes["capture"] = passes.capture_identity(manifest)
    store.update(job["id"], changes)
    return job["id"]


def _manifest(pass_id, **extra):
    return {"format": "scanforge-rgbd", "capture_group_id": GROUP, "pass_id": pass_id, "workflow": "static",
            "rgb_format": {"width": 1920, "height": 1440}, **extra}


def test_passes_of_one_object_are_listed_together_in_pass_order(tmp_path):
    store = JobStore(tmp_path / "jobs")
    flip = _job(store, "flip", _manifest("B" * 8 + "-0000-4000-8000-000000000002", pass_index=2, pass_role="flip",
                                         previous_pass_id="a" * 8 + "-0000-4000-8000-000000000001",
                                         capture_settings={"resolution": "4032x3024"},
                                         rgb_format={"width": 4032, "height": 3024}))
    first = _job(store, "first", _manifest("a" * 8 + "-0000-4000-8000-000000000001", pass_index=1, pass_role="first"))
    # A recording made before pass fields existed, its identity read from the unpacked manifest.
    old = _job(store, "old", _manifest("c" * 8 + "-0000-4000-8000-000000000003"), stored=False)
    other = _job(store, "other", {**_manifest("d" * 8 + "-0000-4000-8000-000000000004"),
                                  "capture_group_id": "00000000-0000-4000-8000-000000000000"})

    group = passes.group_summary(store, GROUP)
    ids = [p["job_id"] for p in group["passes"]]
    assert ids == [first, flip, old] and other not in ids
    assert group["flip_pass"] and "not available" in group["joint_solve"]
    by_id = {p["job_id"]: p for p in group["passes"]}
    assert by_id[flip]["pass_role"] == "flip" and by_id[flip]["pass_index"] == 2
    assert by_id[flip]["previous_pass_id"] == by_id[first]["pass_id"]           # ids are lower-cased
    assert by_id[flip]["rgb_size"] == [4032, 3024]
    assert by_id[flip]["capture_settings"] == {"resolution": "4032x3024"}
    assert by_id[old]["pass_index"] is None and by_id[old]["pass_role"] is None
    for p in group["passes"]:
        assert Path(p["recording"], "manifest.json").is_file()
    assert not any(p["superseded"] for p in group["passes"])
    # A retake of the flip pass keeps its index and role and supersedes the recording it replaces.
    retake = _job(store, "flip again", _manifest("e" * 8 + "-0000-4000-8000-000000000005", pass_index=2,
                                                pass_role="flip", replaces_pass_id=by_id[flip]["pass_id"]))
    again = {p["job_id"]: p for p in passes.passes(store, GROUP)}
    assert again[flip]["superseded"] and not again[retake]["superseded"]
    assert again[retake]["replaces_pass_id"] == by_id[flip]["pass_id"]
    ids = [p["job_id"] for p in passes.passes(store, GROUP)]
    # Group ids are compared case-insensitively; the jobs themselves are untouched.
    assert [p["job_id"] for p in passes.passes(store, GROUP.lower())] == ids
    assert store.get(old).get("capture") is None


def test_capture_identity_ignores_what_it_cannot_read():
    assert passes.capture_identity({}) == {k: None for k in passes.capture_identity({})}
    odd = passes.capture_identity({"pass_index": True, "pass_role": "sideways", "rgb_format": "x", "capture_group_id": 5})
    assert odd["pass_index"] is None and odd["pass_role"] is None and odd["rgb_size"] is None
    assert odd["capture_group_id"] is None
    assert passes.valid_group_id(GROUP) and not passes.valid_group_id("../jobs")


def test_web_page_names_the_passes():
    source = (Path(__file__).parents[2] / "web/app.js").read_text(encoding="utf-8")
    source = source.rstrip().removesuffix("route();")
    script = """
const assert=require('node:assert/strict');
const document={getElementById(){return {};}};
const window={addEventListener(){}};
""" + source + """
const job={id:'b',capture:{pass_index:2,pass_role:'flip',rgb_size:[4032,3024]},
 passes:[{job_id:'a',name:'Cup',pass_role:'first',rgb_size:[1920,1440],status:'done'},
         {job_id:'b',name:'Cup',pass_role:'flip',rgb_size:[4032,3024],status:'running'}]};
const html=passesNote(job);
assert.ok(html.includes('Passes of this object')&&html.includes('flip pass')&&html.includes('4032 × 3024'));
assert.ok(html.includes('#/job/a')&&!html.includes('#/job/b'));
assert.ok(passesNote({id:'x',capture:{pass_index:1,pass_role:'first'},passes:[{job_id:'x'}]}).includes('Pass 1'));
assert.equal(passesNote({id:'x'}),'');
const note=stereoNote({stereo_status:'not_checked',stereo_check:{reason:'only 12 distinct pose-solve points'}});
assert.ok(note.includes('Stereo not checked')&&note.includes('only 12'));
assert.equal(stereoNote({stereo_status:'unused'}),'');
"""
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
