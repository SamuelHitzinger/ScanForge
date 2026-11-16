"""The regression gate's own logic (scripts/recon/run_suite.py) on fabricated result folders.

Nothing is reconstructed here: the tests write the few files a finished case leaves behind
(model.glb, evaluation.json, the run record and log) and check how the gate judges them.
"""

import importlib.util
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "recon" / "run_suite.py"
spec = importlib.util.spec_from_file_location("recon_run_suite", SCRIPT)
suite_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite_tool)

NOW = time.time()
RULE = {"error": {"factor": 1.3, "slack": 0.1}, "signed_fraction": {"factor": 1.3, "slack": 0.005},
        "share": {"drop": 0.03}, "count": {"factor": 0.95}}
REFUSED_LOG = (" 0.52 Checking the views against each other\nTraceback (most recent call last):\n  File \"x.py\", line 1\n"
               "scanforge_server.handheld.recon.errors.NotReconstructable: The views show the object from only 13% of "
               "the directions around it. From one side the poses cannot be pinned down.\n")


def metric(name, kind, path, baseline, source="evaluation", **more):
    row = {"name": name, "kind": kind, "from": source, "path": path, "baseline": baseline, **more}
    return {**row, **suite_tool.bounds_for(kind, baseline, RULE)}


def make_suite(tmp_path):
    """Root folder with inputs for three cases and the suite that describes them."""
    root = tmp_path / "root"
    for folder in ("jobs/box", "jobs/partial", "jobs/duck", "truth/box/gt", "truth/partial/gt", "work"):
        (root / folder).mkdir(parents=True)
    (root / "reference.glb").write_bytes(b"glb")
    suite = {
        "root": str(root), "work": "work", "bound_rule": RULE,
        "cases": [
            {"name": "box", "title": "`box`, true masks", "job": "jobs/box", "gt": "truth/box/gt", "oracle_labels": True,
             "options": ["--mvs-views", "40"], "result": "box_result", "reference": None, "expect": "model",
             "metrics": [metric("views trusted", "count", "report.consensus.trusted", 150),
                         metric("pose ADD median", "error", "truth.pose.add_mm.median", 1.4, unit="mm"),
                         metric("scale error", "signed_fraction", "truth.scale_error", 0.001),
                         metric("F-score 1 mm", "share", "truth.surface.fscore_1mm", 0.77)]},
            {"name": "partial", "job": "jobs/partial", "gt": "truth/partial/gt", "oracle_labels": False, "options": [],
             "result": "partial_result", "reference": None, "expect": "refused", "reason": "of the directions around it"},
            {"name": "duck", "job": "jobs/duck", "gt": None, "oracle_labels": False, "options": [],
             "result": "duck_result", "reference": "reference.glb", "expect": "model",
             "metrics": [metric("size vs reference", "signed_fraction", "model_size_relative_to_reference", 0.013,
                                "comparison", minus=1),
                         metric("model to reference median", "error", "rigid.model_to_reference_mm.median_mm", 0.92,
                                "comparison", unit="mm")]},
        ],
    }
    file = tmp_path / "suite.json"
    file.write_text(json.dumps(suite), encoding="utf-8")
    return suite, file, root


def evaluation(job="box", labels="oracle", add=1.4, truth=True):
    data = {"job": f"C:\\somewhere\\jobs\\{job}", "labels": labels, "seconds": 10.0,
            "report": {"consensus": {"trusted": 150, "views": 150}}, "self_consistency": {"frames": [1, 2]}}
    if truth:
        data["truth"] = {"scale_error": 0.0012, "pose": {"add_mm": {"median": add, "p90": 3.0}},
                         "surface": {"accuracy": {"median_mm": 0.44, "p90_mm": 1.2}, "fscore_1mm": 0.77, "fscore_2mm": 0.88}}
    return data


def touch(path: Path, when: float, content="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    os.utime(path, (when, when))


def model_result(paths, data, *, model_at=NOW - 100, evaluation_at=NOW - 90, record=True):
    """The files of a result and, unless the folder has one or ``record`` is False, the record of
    the run that wrote them."""
    touch(paths["out"] / "surface_object.ply", model_at - 5)
    touch(paths["out"] / "model.glb", model_at)
    touch(paths["out"] / "evaluation.json", evaluation_at, data)
    if record and not paths["run"].exists():
        run_record(paths, started=min(model_at, evaluation_at) - 100)


def run_record(paths, *, started=NOW - 200, exit_code=0, log="wrote evaluation.json\n"):
    """A record as run_case writes it: the case, its command and the hash of the finished log."""
    case = paths["_case"]
    record = {"case": case["name"], "command": ["python", *suite_tool.case_command(case, paths)], "started": started}
    touch(paths["log"], started + 50, log)
    if exit_code is not None:
        record.update(finished=started + 50, exit_code=exit_code, log_sha256=suite_tool.file_sha256(paths["log"]))
    touch(paths["run"], started + 50, record)


def paths_of(suite, root, name, suffix=""):
    case = next(c for c in suite["cases"] if c["name"] == name)
    paths = suite_tool.case_paths(suite, case, root, suffix)
    paths["_case"] = case                                    # for run_record; the tool does not read it
    return case, paths


def no_compare(*_):
    raise AssertionError("compare_models must not run for this case")


def by_name(result):
    return {m["name"]: m for m in result["metrics"]}


# ---------------------------------------------------------------- a model is expected

def test_model_case_within_bounds_passes(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    model_result(paths, evaluation())
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "PASS" and result["outcome"] == "model, 150 / 150 views trusted"
    assert all(m["status"] == "PASS" for m in result["metrics"]) and len(result["metrics"]) == 4
    assert result["notes"] == []


def test_result_without_a_run_record_is_never_a_pass(tmp_path):
    """Files alone do not say which command made them: a hand-made result is NOT RUN."""
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    model_result(paths, evaluation(), record=False)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "NOT RUN" and "no run record" in result["outcome"] and result["metrics"] == []
    run_record(paths, started=NOW - 200)                                   # the same files with their run: PASS
    assert suite_tool.check_case(case, paths, no_compare)["status"] == "PASS"


def test_metric_just_outside_its_bound_fails_only_that_metric(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    limit = case["metrics"][1]["max"]
    assert limit == pytest.approx(1.82)
    model_result(paths, evaluation(add=limit))
    assert suite_tool.check_case(case, paths, no_compare)["status"] == "PASS"       # on the bound is inside
    model_result(paths, evaluation(add=limit + 0.01))
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL"
    assert {name: m["status"] for name, m in by_name(result).items()} == {
        "views trusted": "PASS", "pose ADD median": "FAIL", "scale error": "PASS", "F-score 1 mm": "PASS"}


def test_signed_and_share_bounds(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    data = evaluation()
    data["truth"]["scale_error"] = -0.0065                                 # too small counts like too large
    data["truth"]["surface"]["fscore_1mm"] = 0.735
    model_result(paths, data)
    rows = by_name(suite_tool.check_case(case, paths, no_compare))
    assert rows["scale error"]["status"] == "FAIL" and rows["scale error"]["value_text"] == "-0.65 %"
    assert rows["F-score 1 mm"]["status"] == "FAIL" and rows["F-score 1 mm"]["bound_text"] == ">= 0.740"


def test_missing_metric_fails(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    model_result(paths, evaluation(truth=False))                           # evaluated without --gt
    result = suite_tool.check_case(case, paths, no_compare)
    rows = by_name(result)
    assert result["status"] == "FAIL" and rows["views trusted"]["status"] == "PASS"
    assert rows["pose ADD median"]["status"] == "FAIL" and rows["pose ADD median"]["value_text"] == "missing"
    data = evaluation()
    data["truth"]["pose"]["add_mm"]["median"] = float("nan")
    model_result(paths, data)
    assert by_name(suite_tool.check_case(case, paths, no_compare))["pose ADD median"]["status"] == "FAIL"


def test_metric_without_a_bound_fails(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    del case["metrics"][3]["min"]
    model_result(paths, evaluation())
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "no bound" in by_name(result)["F-score 1 mm"]["why"]


def test_result_of_another_job_or_other_labels_fails(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    model_result(paths, evaluation(job="other"))
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "made from job 'other'" in result["outcome"]
    model_result(paths, evaluation(labels="dataset"))
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "dataset labels" in result["outcome"]


def test_model_case_without_result_is_not_run(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    assert suite_tool.check_case(case, paths, no_compare)["status"] == "NOT RUN"
    touch(paths["out"] / "model.glb", NOW - 100)                           # the model alone is not a result
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "NOT RUN" and "no run record" in result["outcome"]
    run_record(paths, started=NOW - 200)                                   # a run that left no evaluation failed
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "evaluation.json missing" in result["outcome"]


def test_stale_files_do_not_pass_a_model_case(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    # A logged run wrote the model, but the evaluation in the folder is older than that run.
    run_record(paths, started=NOW - 200)
    model_result(paths, evaluation(), model_at=NOW - 100, evaluation_at=NOW - 500)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "evaluation.json older than the logged run" in result["outcome"]
    # Logged run that ended well, but the files in the folder are older than it.
    model_result(paths, evaluation(), model_at=NOW - 900, evaluation_at=NOW - 890)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "not written by it" in result["outcome"]
    # The same run with files it wrote passes, without the hand-made note.
    model_result(paths, evaluation(), model_at=NOW - 160, evaluation_at=NOW - 155)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "PASS" and result["notes"] == []


def test_model_case_that_was_refused_or_crashed_fails_despite_old_results(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    model_result(paths, evaluation(), model_at=NOW - 900, evaluation_at=NOW - 890)     # a good earlier result
    run_record(paths, exit_code=1, log=REFUSED_LOG)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL"
    assert result["outcome"] == "refused: The views show the object from only 13% of the directions around it"
    run_record(paths, exit_code=1, log="Traceback (most recent call last):\nRuntimeError: CUDA out of memory\n")
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "exit code 1" in result["outcome"] and "CUDA out of memory" in result["outcome"]
    run_record(paths, exit_code=None)                                      # killed before it ended
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "did not finish" in result["outcome"]


# ---------------------------------------------------------------- a refusal is expected

def test_refusal_for_the_expected_reason_passes(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "partial")
    run_record(paths, exit_code=1, log=REFUSED_LOG)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "PASS" and result["outcome"].startswith("refused: The views show")
    assert result["notes"] == [] and result["metrics"] == []


def test_refusal_with_a_stale_model_passes_and_says_so(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "partial")
    model_result(paths, evaluation(job="partial", labels="dataset"), model_at=NOW - 900, evaluation_at=NOW - 890)
    run_record(paths, started=NOW - 200, exit_code=1, log=REFUSED_LOG)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "PASS" and len(result["notes"]) == 1 and "earlier run" in result["notes"][0]


def test_refusal_is_never_read_from_files_alone(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "partial")
    assert suite_tool.check_case(case, paths, no_compare)["status"] == "NOT RUN"      # empty folder proves nothing
    touch(paths["log"], NOW - 100, REFUSED_LOG)                            # a log without its run record neither
    assert suite_tool.check_case(case, paths, no_compare)["status"] == "NOT RUN"
    model_result(paths, evaluation(job="partial", labels="dataset"), record=False)   # nor does an old model make it fail
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "NOT RUN" and "earlier run" in result["notes"][0]


def test_expected_refusal_that_produced_a_model_fails(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "partial")
    run_record(paths, started=NOW - 200, exit_code=0)
    model_result(paths, evaluation(job="partial", labels="dataset"), model_at=NOW - 160, evaluation_at=NOW - 155)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL"
    assert result["outcome"] == "model, 150 / 150 views trusted; a refusal was expected"
    # Even a refusal message does not count when the same run also wrote a model.
    run_record(paths, started=NOW - 200, exit_code=1, log=REFUSED_LOG)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "same run wrote model.glb" in result["outcome"]


def test_refusal_for_another_reason_or_a_crash_fails(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "partial")
    other = "scanforge_server.handheld.recon.errors.NotReconstructable: Only 140 of 300 views agree on the object's outline\n"
    run_record(paths, exit_code=1, log=other)
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and "expected a refusal that says" in result["outcome"]
    # NotReconstructable somewhere in the log is not enough: the run must end with it.
    run_record(paths, exit_code=1, log=REFUSED_LOG + "ValueError: something else broke\n")
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == "FAIL" and result["outcome"].startswith("failed (exit code 1)")
    run_record(paths, exit_code=0, log="nothing\n")
    assert "without a model" in suite_tool.check_case(case, paths, no_compare)["outcome"]


# ---------------------------------------------------------------- reference comparison

def test_reference_comparison_runs_only_when_missing_or_older_than_the_surface(tmp_path):
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "duck")
    model_result(paths, evaluation(job="duck", labels="dataset", truth=False))
    comparison = {"model_size_relative_to_reference": 1.013, "rigid": {
        "model_to_reference_mm": {"median_mm": 0.92, "p90_mm": 4.7}, "fscore_2mm": 0.78, "T_reference_model": [[1]]}}
    calls = []

    def compare(model, reference, out, log):
        calls.append((model.name, reference.name, out.name))
        out.write_text(json.dumps({**comparison, "reference": str(reference)}), encoding="utf-8")
        return 0

    result = suite_tool.check_case(case, paths, compare)                   # missing: compared
    assert calls == [("surface_object.ply", "reference.glb", "reference_comparison.json")]
    assert result["status"] == "PASS" and by_name(result)["size vs reference"]["value_text"] == "+1.30 %"
    assert suite_tool.check_case(case, paths, no_compare)["status"] == "PASS"         # current: not compared again
    saved = {**comparison, "reference": str(paths["reference"])}
    touch(paths["out"] / "reference_comparison.json", NOW - 5000, saved)              # older than the surface
    suite_tool.check_case(case, paths, compare)
    assert len(calls) == 2
    assert suite_tool.check_case(case, paths, no_compare)["status"] == "PASS"
    later = (paths["out"] / "reference_comparison.json").stat().st_mtime + 50          # relative to the file: NOW is
    os.utime(paths["reference"], (later, later))                                      # import time, the reference changed
    suite_tool.check_case(case, paths, compare)
    assert len(calls) == 3
    elsewhere = {**comparison, "reference": str(paths["reference"].with_name("other.glb"))}
    touch(paths["out"] / "reference_comparison.json", later + 100, elsewhere)          # made against another model
    suite_tool.check_case(case, paths, compare)
    assert len(calls) == 4

    touch(paths["out"] / "reference_comparison.json", NOW - 5000, comparison)
    result = suite_tool.check_case(case, paths, lambda *_: 1)              # the comparison fails: old numbers are not used
    assert result["status"] == "FAIL" and "compare_models.py failed" in result["outcome"]
    assert all(m["value_text"] == "missing" for m in result["metrics"])

    # A failed comparison beside a fresh file made with another reference: the timestamps are in
    # order, the numbers are of the wrong model, and they must not count.
    recent = max(f.stat().st_mtime for f in (paths["out"] / "surface_object.ply", paths["reference"])) + 100
    touch(paths["out"] / "reference_comparison.json", recent, elsewhere)
    result = suite_tool.check_case(case, paths, lambda *_: 1)
    assert result["status"] == "FAIL" and all(m["value_text"] == "missing" for m in result["metrics"])

    def wrong(model, reference, out, log):                                 # ends well, but compared something else
        touch(out, recent + 100, elsewhere)
        return 0

    result = suite_tool.check_case(case, paths, wrong)
    assert result["status"] == "FAIL" and "left none for this reference" in result["outcome"]
    assert all(m["value_text"] == "missing" for m in result["metrics"])


# ---------------------------------------------------------------- the command

def test_check_only_command_reports_and_exits_by_result(tmp_path, capsys):
    suite, file, root = make_suite(tmp_path)
    _, box = paths_of(suite, root, "box")
    _, partial = paths_of(suite, root, "partial")
    model_result(box, evaluation())
    run_record(partial, exit_code=1, log=REFUSED_LOG)
    report = tmp_path / "report.md"
    assert suite_tool.main(["--suite", str(file), "--check-only", "--cases", "box,partial", "--report", str(report)]) == 0
    printed = capsys.readouterr().out
    assert "box" in printed and "PASS" in printed and "suite PASSED" in printed and "<= 1.82 mm" in printed
    summary = json.loads((root / "work" / "suite-summary.json").read_text(encoding="utf-8"))
    assert summary["passed"] and [c["status"] for c in summary["cases"]] == ["PASS", "PASS"]
    text = report.read_text(encoding="utf-8")
    assert "| `box`, true masks | model, 150 / 150 views trusted | 1.4 / 3.0 mm | +0.1 % | 0.44 / 1.2 mm | 0.77 / 0.88 |" in text
    assert "| partial | refused: The views show the object from only 13% of the directions around it | — | — | — | — |" in text

    model_result(box, evaluation(add=2.5))
    assert suite_tool.main(["--suite", str(file), "--check-only", "--cases", "box"]) == 1
    assert "suite FAILED" in capsys.readouterr().out
    assert suite_tool.main(["--suite", str(file), "--check-only"]) == 1    # duck was never run: NOT RUN fails
    with pytest.raises(SystemExit):
        suite_tool.main(["--suite", str(file), "--check-only", "--cases", "nosuchcase"])


def test_missing_inputs_skip_the_case_and_fail_only_when_strict(tmp_path, capsys):
    suite, file, root = make_suite(tmp_path)
    _, box = paths_of(suite, root, "box")
    model_result(box, evaluation())
    (root / "truth" / "box" / "gt").rmdir()
    arguments = ["--suite", str(file), "--check-only", "--cases", "box"]
    assert suite_tool.main(arguments) == 0
    printed = capsys.readouterr().out
    assert "SKIPPED" in printed and "gt not found" in printed
    assert suite_tool.main(arguments + ["--strict"]) == 1
    # A root that does not exist skips everything and writes nothing into it.
    assert suite_tool.main(["--suite", str(file), "--check-only", "--root", str(tmp_path / "nowhere")]) == 0
    assert not (tmp_path / "nowhere").exists()


def test_root_comes_from_argument_then_environment_then_suite(tmp_path, monkeypatch):
    suite = {"root": "~/somewhere"}
    monkeypatch.delenv(suite_tool.ROOT_ENV, raising=False)
    assert suite_tool.suite_root(suite, None) == Path("~/somewhere").expanduser()
    monkeypatch.setenv(suite_tool.ROOT_ENV, str(tmp_path / "env"))
    assert suite_tool.suite_root(suite, None) == tmp_path / "env"
    assert suite_tool.suite_root(suite, tmp_path / "arg") == tmp_path / "arg"


def test_running_a_case_logs_it_and_checks_what_that_run_wrote(tmp_path, monkeypatch, capsys):
    suite, file, root = make_suite(tmp_path)
    commands = []

    def fake_run(command, stdout, stderr, env):
        """Stands in for evaluate_job.py: the box gets a model, the partial turn is refused."""
        assert env["PYTHONUNBUFFERED"] == "1"                              # the log must keep the order of events
        commands.append(command)
        out = Path(command[3])
        if out.name.startswith("box"):
            later = time.time() + 5
            touch(out / "model.glb", later)
            touch(out / "evaluation.json", later + 1, evaluation())
            stdout.write("wrote evaluation.json\n")
            return SimpleNamespace(returncode=0)
        stdout.write(REFUSED_LOG)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(suite_tool.subprocess, "run", fake_run)
    touch(root / "work" / "partial_result_try" / "model.glb", NOW - 900)   # left by an earlier run
    assert suite_tool.main(["--suite", str(file), "--cases", "box,partial", "--out-suffix", "_try"]) == 0
    box, partial = commands
    assert box[1].endswith("evaluate_job.py") and box[2:] == [
        str(root / "jobs" / "box"), str(root / "work" / "box_result_try"), "--gt", str(root / "truth" / "box" / "gt"),
        "--oracle-labels", "--mvs-views", "40"]
    assert "--oracle-labels" not in partial and partial[3] == str(root / "work" / "partial_result_try")
    record = json.loads((root / "work" / "box_result_try.run.json").read_text(encoding="utf-8"))
    assert record["exit_code"] == 0 and record["finished"] >= record["started"] and record["command"] == box
    assert "NotReconstructable" in (root / "work" / "partial_result_try.log").read_text(encoding="utf-8")
    summary = json.loads((root / "work" / "suite-summary_try.json").read_text(encoding="utf-8"))
    assert [c["status"] for c in summary["cases"]] == ["PASS", "PASS"] and summary["suffix"] == "_try"
    assert "earlier run" in summary["cases"][1]["notes"][0]
    assert "running box" in capsys.readouterr().out


# ---------------------------------------------------------------- bounds and rebaseline

def test_bound_rule():
    assert suite_tool.bounds_for("error", 1.0, RULE) == {"max": 1.3}
    assert suite_tool.bounds_for("error", 0.2, RULE) == {"max": 0.3}              # the slack, not 30 % of little
    assert suite_tool.bounds_for("signed_fraction", -0.001, RULE) == {"abs_max": 0.006}
    assert suite_tool.bounds_for("signed_fraction", 0.05, RULE) == {"abs_max": 0.065}
    assert suite_tool.bounds_for("share", 0.773, RULE) == {"min": 0.743}
    assert suite_tool.bounds_for("share", 0.01, RULE) == {"min": 0.0}
    assert suite_tool.bounds_for("count", 150, RULE) == {"min": 142}


def test_rebaseline_writes_a_new_suite_and_leaves_the_old_one(tmp_path, capsys):
    suite, file, root = make_suite(tmp_path)
    before = file.read_bytes()
    _, box = paths_of(suite, root, "box")
    data = evaluation(add=2.5)                                             # worse than the old bound
    data["truth"]["surface"]["fscore_1mm"] = 0.9
    model_result(box, data)
    new_file = tmp_path / "suite.new.json"
    assert suite_tool.main(["--suite", str(file), "--check-only", "--cases", "box", "--rebaseline", str(new_file)]) == 1
    assert file.read_bytes() == before
    assert "pose ADD median: baseline 1.4 -> 2.5" in capsys.readouterr().out
    new = json.loads(new_file.read_text(encoding="utf-8"))
    rows = {m["name"]: m for m in new["cases"][0]["metrics"]}
    assert rows["pose ADD median"]["baseline"] == 2.5 and rows["pose ADD median"]["max"] == 3.25
    assert rows["F-score 1 mm"]["baseline"] == 0.9 and rows["F-score 1 mm"]["min"] == 0.87
    assert rows["views trusted"] == suite["cases"][0]["metrics"][0]          # unchanged value, unchanged bound
    assert rows["scale error"]["baseline"] == 0.0012 and rows["scale error"]["abs_max"] == 0.0062
    assert new["cases"][0]["baseline_date"] == time.strftime("%Y-%m-%d")
    assert new["cases"][1] == suite["cases"][1]                            # a refused case has nothing to rebaseline
    assert new["cases"][2]["metrics"] == suite["cases"][2]["metrics"]      # not selected: numbers kept
    assert new_file.read_text(encoding="utf-8").count("\n") < 60          # one metric per line, not one key per line
    assert suite_tool.main(["--suite", str(new_file), "--check-only", "--cases", "box"]) == 0
    with pytest.raises(SystemExit):
        suite_tool.main(["--suite", str(file), "--check-only", "--rebaseline", str(file)])
    assert file.read_bytes() == before


def test_shipped_suite_is_consistent():
    """suite.json itself: known kinds, a bound for every metric, each baseline inside its own bound."""
    suite = json.loads((SCRIPT.parent / "suite.json").read_text(encoding="utf-8"))
    names = [case["name"] for case in suite["cases"]]
    assert len(names) == len(set(names)) and "regression" in suite["description"]
    assert {case["expect"] for case in suite["cases"]} == {"model", "refused"}
    for case in suite["cases"]:
        assert not Path(case["job"]).is_absolute() and isinstance(case["options"], list)
        if case["expect"] == "refused":
            assert case["reason"] and "metrics" not in case
            continue
        assert case["metrics"]
        for m in case["metrics"]:
            assert m["from"] == ("comparison" if case["reference"] and m["path"].split(".")[0] in
                                 ("rigid", "similarity", "model_size_relative_to_reference") else "evaluation")
            assert {k: m[k] for k in suite_tool.BOUND_KEYS if k in m} == suite_tool.bounds_for(
                m["kind"], m["baseline"], suite["bound_rule"]), (case["name"], m["name"])
            passing = {"evaluation": {}, "comparison": {}}
            target = passing[m["from"]]
            *parents, leaf = m["path"].split(".")
            for key in parents:
                target = target.setdefault(key, {})
            target[leaf] = m["baseline"] + m.get("minus", 0)
            assert suite_tool.check_metric(m, passing)["status"] == "PASS", (case["name"], m["name"])


# ---------------------------------------------------------------- a result must belong to its run

@pytest.mark.parametrize("damage, message", [("other case", "belongs to case"), ("other command", "another command"),
                                             ("log replaced", "not the one the recorded run wrote")])
def test_a_record_that_does_not_match_the_case_or_its_log_fails(tmp_path, damage, message):
    """A passing log and record copied from another case, a record made with other options, or
    a log edited afterwards must not vouch for this case."""
    suite, _, root = make_suite(tmp_path)
    case, paths = paths_of(suite, root, "box")
    run_record(paths, started=NOW - 200)
    model_result(paths, evaluation())
    assert suite_tool.check_case(case, paths, no_compare)["status"] == suite_tool.PASS
    record = json.loads(paths["run"].read_text(encoding="utf-8"))
    if damage == "other case":
        record["case"] = "someone_else"
    elif damage == "other command":
        record["command"] = record["command"] + ["--mvs-views", "7"]
    if damage == "log replaced":
        paths["log"].write_text("another run's output\n", encoding="utf-8")
    else:
        paths["run"].write_text(json.dumps(record), encoding="utf-8")
    result = suite_tool.check_case(case, paths, no_compare)
    assert result["status"] == suite_tool.FAIL and message in result["outcome"]


def test_generality_classes_judge_absolutely_and_do_not_pass_an_incomplete_or_locally_wrong_model():
    """The generality runner's outcome classes: medians alone must not carry a model that misses much
    of the object or is far off in places, and neither refusing everything nor delivering everything
    passes."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "recon" / "run_generality.py"
    spec = importlib.util.spec_from_file_location("recon_run_generality", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    def truth(add=0.8, accuracy=0.5, p90=2.0, completeness=0.7, scale=0.004):
        return {"pose": {"add_mm": {"median": add}}, "scale_error": scale,
                "surface": {"accuracy": {"median_mm": accuracy, "p90_mm": p90}, "completeness": {"median_mm": completeness}}}

    assert tool.classify(truth(), None, False, "model")[0] == "good"
    assert tool.classify(truth(completeness=4.0), None, False, "model")[0] == "degraded"          # right, but much is missing
    assert tool.classify(truth(completeness=12.0), None, False, "model")[0] == "WRONG MODEL"
    assert tool.classify(truth(p90=9.0), None, False, "model")[0] == "degraded"                   # a local defect
    assert tool.classify(truth(p90=30.0), None, False, "model")[0] == "WRONG MODEL"
    assert tool.classify(truth(add=9.0), None, False, "open")[0] == "WRONG MODEL"
    assert tool.classify(truth(scale=-0.09), None, False, "model")[0] == "WRONG MODEL"
    assert tool.classify(None, "too few views connect", False, "refusal")[0] == "correct refusal"
    assert tool.classify(None, "too few views connect", False, "model")[0] == "INCORRECT REFUSAL"
    assert tool.classify(None, None, True, "model")[0] == "CRASH"
    # What passes: a model case needs a good model, a refusal case a refusal; an open case anything
    # but a wrong model or a crash.
    assert "INCORRECT REFUSAL" not in tool.ALLOWED["model"] and "good" not in tool.ALLOWED["refusal"]
    assert not {"WRONG MODEL", "CRASH"} & set().union(*tool.ALLOWED.values())
