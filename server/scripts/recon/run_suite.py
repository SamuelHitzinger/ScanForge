"""Regression gate for the reconstruction stage: run every case, check it against stored bounds.

    python server/scripts/recon/run_suite.py [--root R] [--cases a,b] [--out-suffix TAG]
        [--check-only] [--report FILE.md] [--rebaseline NEW_SUITE.json] [--strict] [--suite FILE]

``suite.json`` beside this script lists the cases: prepared jobs with or without ground truth,
what each must deliver (a model, or a refusal for a stated reason) and, for every watched number,
the value measured when the bounds were set and the bound itself. A change to the reconstruction
code is accepted when this script exits with 0 and rejected otherwise.

For every selected case ``evaluate_job.py`` runs as its own process into
``ROOT/work/<result><suffix>``, one case after the other (they share the GPU). Without a suffix
the standing result folders are reused, and with them the cached pose solve and stereo, which
``evaluate_job`` recomputes only when their inputs changed; a suffix gives fresh folders. Beside
each result folder the run leaves ``<result><suffix>.log`` (everything the case printed) and
``<result><suffix>.run.json`` (command, start, end, exit code). ``--check-only`` runs nothing
and checks what is there.

How a case is judged:

``"expect": "model"``: the run ended with exit code 0 and wrote ``model.glb`` and
``evaluation.json`` after it started; the evaluation belongs to this case's job and labels;
every metric lies within its bound. A metric that is missing fails. A case with a reference
model is compared with it by ``compare_models.py`` (CPU only, also under ``--check-only``)
when ``reference_comparison.json`` is missing, older than the surface or the reference, or
made with another reference; a comparison that fails, or leaves no such file, fails the case.
A result without ``.run.json`` (made by hand) is NOT RUN, never PASS: only a run this script
logged says which command made the files.

``"expect": "refused"``: the logged run ended with a non-zero exit code, the last line of its
log is the ``NotReconstructable`` error, and that message contains the case's ``reason`` text
(case-insensitive). No model may come from that run: a ``model.glb`` written after the run
started fails the case; an older one is a leftover of an earlier run in the same folder, is
named in a note and does not count either way. A refusal is only ever read from a run this
script logged, so a refused case without ``.run.json`` is NOT RUN as well.

A case whose job, truth or reference folder is missing is SKIPPED (exit code 0 unless
``--strict``); FAIL and NOT RUN give exit code 1. The table goes to stdout, the same content
to ``ROOT/work/suite-summary<suffix>.json`` and, with ``--report``, to a Markdown file whose
first table has the columns of the Results table in docs/RECONSTRUCTION.md.

``--rebaseline NEW.json`` writes a copy of the suite in which the baselines of the selected
cases are the values just checked and the bounds follow from them by the suite's ``bound_rule``.
It never writes the suite it read: a person compares the two files and adopts the new one.
The bounds are a gate against regressions, not a statement of accuracy.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_ENV = "SCANFORGE_RECON_ROOT"
PASS, FAIL, NOT_RUN, SKIPPED = "PASS", "FAIL", "NOT RUN", "SKIPPED"
BOUND_KEYS = ("min", "max", "abs_max")
REFUSAL = re.compile(r"^(?:[\w.]+\.)?NotReconstructable: (.*)$")


# --------------------------------------------------------------------------- files of a case

def suite_root(suite: dict, argument: Path | None) -> Path:
    """--root, else the environment variable, else the suite's own default."""
    if argument:
        return argument
    return Path(os.environ.get(ROOT_ENV) or suite["root"]).expanduser()


def case_paths(suite: dict, case: dict, root: Path, suffix: str = "") -> dict:
    work = root / suite["work"]
    name = case["result"] + suffix
    return {"job": root / case["job"], "gt": root / case["gt"] if case.get("gt") else None,
            "reference": root / case["reference"] if case.get("reference") else None,
            "out": work / name, "log": work / f"{name}.log", "run": work / f"{name}.run.json",
            "compare_log": work / f"{name}.compare.log"}


def missing_inputs(paths: dict) -> list[str]:
    return [f"{kind} not found: {paths[kind]}" for kind in ("job", "gt", "reference")
            if paths[kind] is not None and not paths[kind].exists()]


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def last_line(log: Path) -> str:
    try:
        lines = [line.strip() for line in log.read_text(encoding="utf-8", errors="replace").splitlines()]
    except OSError:
        return ""
    return next((line for line in reversed(lines) if line), "")


def written_since(path: Path, moment: float) -> bool:
    return path.exists() and path.stat().st_mtime >= moment


def stamp(seconds: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(seconds))


# --------------------------------------------------------------------------- running

def case_command(case: dict, paths: dict) -> list[str]:
    """The evaluate_job arguments of a case (without the interpreter, which may differ between runs)."""
    command = [str(HERE / "evaluate_job.py"), str(paths["job"]), str(paths["out"])]
    if paths["gt"] is not None:
        command += ["--gt", str(paths["gt"])]
    if case.get("oracle_labels"):
        command.append("--oracle-labels")
    return command + case.get("options", [])


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_case(case: dict, paths: dict) -> int:
    """One evaluate_job process; its output goes to the log, its bookkeeping to the run record.
    The record names the case, the command and the hash of the finished log, so a later check
    can tell that log, record and case belong together."""
    command = [sys.executable, *case_command(case, paths)]
    paths["log"].parent.mkdir(parents=True, exist_ok=True)
    record = {"case": case["name"], "command": command, "started": time.time()}
    paths["run"].write_text(json.dumps(record, indent=1), encoding="utf-8")    # no exit code yet: unfinished
    # Unbuffered, so that the log keeps the order of events: a buffered print would otherwise land
    # after the traceback and the refusal would no longer be the last line.
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with open(paths["log"], "w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    record.update(finished=time.time(), exit_code=code, log_sha256=file_sha256(paths["log"]))
    paths["run"].write_text(json.dumps(record, indent=1), encoding="utf-8")
    return code


def record_problem(record: dict | None, case: dict, paths: dict) -> str | None:
    """Why a run record cannot vouch for this case, or None. No record is not a problem here."""
    if record is None:
        return None
    if record.get("case") != case["name"]:
        return f"the run record belongs to case '{record.get('case')}'"
    if list(record.get("command", []))[1:] != case_command(case, paths):
        return "the run record was made with another command than the case asks for now"
    if "exit_code" in record:
        if not paths["log"].is_file() or record.get("log_sha256") != file_sha256(paths["log"]):
            return "the log is not the one the recorded run wrote"
    return None


def run_compare(model: Path, reference: Path, out: Path, log: Path) -> int:
    command = [sys.executable, str(HERE / "compare_models.py"), str(model), str(reference), "--out", str(out)]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with open(log, "w", encoding="utf-8") as stream:
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env).returncode


# --------------------------------------------------------------------------- metrics and bounds

def lookup(data, path: str):
    for key in path.split("."):
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def show(kind: str, value: float, unit: str = "") -> str:
    if kind == "signed_fraction":
        return f"{100 * value:+.2f} %"
    if kind == "count":
        return f"{value:.0f}"
    if kind == "share":
        return f"{value:.3f}"
    return f"{value:.2f} {unit}".strip()


def show_bound(metric: dict) -> str:
    kind, unit = metric["kind"], metric.get("unit", "")
    parts = [f"{sign} {show(kind, metric[key], unit).lstrip('+')}"
             for key, sign in (("min", ">="), ("max", "<="), ("abs_max", "|x| <=")) if metric.get(key) is not None]
    return ", ".join(parts) or "none"


def check_metric(metric: dict, sources: dict) -> dict:
    kind, unit = metric["kind"], metric.get("unit", "")
    row = {"name": metric["name"], "kind": kind, "unit": unit, "value": None, "baseline": metric.get("baseline"),
           "value_text": "missing", "bound_text": show_bound(metric),
           "baseline_text": "none" if metric.get("baseline") is None else show(kind, metric["baseline"], unit)}
    value = lookup(sources.get(metric["from"]), metric["path"])
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return {**row, "status": FAIL, "why": f"{metric['from']} has no number at {metric['path']}"}
    value = value - metric.get("minus", 0)
    row.update(value=value, value_text=show(kind, value, unit))
    if all(metric.get(key) is None for key in BOUND_KEYS):
        return {**row, "status": FAIL, "why": "no bound set (see --rebaseline)"}
    ok = ((metric.get("min") is None or value >= metric["min"])
          and (metric.get("max") is None or value <= metric["max"])
          and (metric.get("abs_max") is None or abs(value) <= metric["abs_max"]))
    return {**row, "status": PASS if ok else FAIL}


def digits(value: float, significant: int) -> float:
    return float(f"{value:.{significant}g}")


def bounds_for(kind: str, baseline: float, rule: dict) -> dict:
    """The bound that follows from a measured value. ``rule`` is the suite's ``bound_rule``:
    error (lower is better) and signed_fraction (nearer zero is better) may grow by a factor
    but always get an absolute slack, so a value near zero is not held to its own noise;
    share (0..1, higher is better) may drop by a fixed amount; count by a factor."""
    r = rule[kind]
    if kind == "error":
        return {"max": digits(max(r["factor"] * baseline, baseline + r["slack"]), 3)}
    if kind == "signed_fraction":
        return {"abs_max": digits(max(r["factor"] * abs(baseline), abs(baseline) + r["slack"]), 3)}
    if kind == "share":
        return {"min": round(max(0.0, baseline - r["drop"]), 3)}
    if kind == "count":
        return {"min": math.floor(r["factor"] * baseline)}
    raise ValueError(f"unknown metric kind {kind!r}")


# --------------------------------------------------------------------------- judging a case

def first_sentence(text: str) -> str:
    return re.split(r"(?<=[^.])\.\s", text, maxsplit=1)[0].rstrip(".")


def model_outcome(evaluation: dict) -> str:
    consensus = lookup(evaluation, "report.consensus") or {}
    if "trusted" in consensus and "views" in consensus:
        return f"model, {consensus['trusted']} / {consensus['views']} views trusted"
    return "model"


def run_outcome(record: dict | None, log: Path):
    """What the logged run did: (kind, text, reason). kind is 'none' (no record), 'unfinished',
    'ok' (exit code 0), 'refused' (NotReconstructable, with its message) or 'crashed'."""
    if record is None:
        return "none", "", None
    if "exit_code" not in record:
        return "unfinished", f"the run started {stamp(record['started'])} did not finish", None
    if record["exit_code"] == 0:
        return "ok", "", None
    line = last_line(log)
    refused = REFUSAL.match(line)
    if refused:
        return "refused", f"refused: {first_sentence(refused.group(1))}", refused.group(1)
    return "crashed", f"failed (exit code {record['exit_code']}): {line[:160] or 'empty log'}", None


def check_case(case: dict, paths: dict, compare=run_compare) -> dict:
    """Status, outcome, notes and metric rows of one case, from the files of its result."""
    result = {"name": case["name"], "title": case.get("title", case["name"]), "expect": case["expect"],
              "result": str(paths["out"]), "status": FAIL, "outcome": "", "notes": [], "metrics": [],
              "evaluation": None, "comparison": None}

    def done(status, outcome):
        result.update(status=status, outcome=outcome)
        return result

    missing = missing_inputs(paths)
    if missing:
        return done(SKIPPED, "; ".join(missing))

    out, record = paths["out"], read_json(paths["run"])
    unbound = record_problem(record, case, paths)
    if unbound:
        return done(FAIL, unbound + "; run the case again")
    model, evaluation_file = out / "model.glb", out / "evaluation.json"
    kind, text, reason = run_outcome(record, paths["log"])
    started = record["started"] if record else math.inf      # nothing on disk counts as written by "no run"
    if kind == "none" and case["expect"] != "refused":
        found = [f.name for f in (model, evaluation_file) if f.exists()]
        return done(NOT_RUN, "no run record: " + (f"{' and '.join(found)} in {out} were not made by a run this script "
                                                  "logged and do not count" if found else f"no result in {out}"))

    if case["expect"] == "refused":
        if model.exists() and not written_since(model, started):
            result["notes"].append(f"model.glb of {stamp(model.stat().st_mtime)} was not written by the checked run "
                                   "(left by an earlier run in this folder) and does not count")
        if kind == "none":
            return done(NOT_RUN, "no run record: a refusal is only read from a run logged by this script")
        if kind in ("unfinished", "crashed"):
            return done(FAIL, text)
        if written_since(model, started):
            evaluation = read_json(evaluation_file) or {}
            return done(FAIL, f"{model_outcome(evaluation)}; a refusal was expected"
                        if kind == "ok" else f"{text}; but the same run wrote model.glb")
        if kind == "ok":
            return done(FAIL, "the run ended without an error and without a model; a refusal was expected")
        if case["reason"].lower() not in (reason or "").lower():
            return done(FAIL, f"{text}; expected a refusal that says '{case['reason']}'")
        return done(PASS, text)

    # ---- a model is expected
    if kind in ("unfinished", "refused", "crashed"):
        return done(FAIL, text)
    if not model.exists() or not evaluation_file.exists():
        absent = " and ".join(f.name for f in (model, evaluation_file) if not f.exists())
        return done(FAIL, f"no result: {absent} missing in {out}")
    stale = [f.name for f in (model, evaluation_file) if not written_since(f, started)]
    if stale:
        return done(FAIL, f"{' and '.join(stale)} older than the logged run: not written by it")
    evaluation = read_json(evaluation_file)
    if not isinstance(evaluation, dict):
        return done(FAIL, "evaluation.json cannot be read")
    result["evaluation"] = {key: evaluation.get(key) for key in ("job", "labels", "seconds", "report", "truth")}
    result["evaluation"]["self_consistency"] = {k: v for k, v in (evaluation.get("self_consistency") or {}).items()
                                                if k != "frames"}
    problems = []
    made_from = re.split(r"[\\/]", str(evaluation.get("job", "")).rstrip("\\/"))[-1]
    if made_from != paths["job"].name:
        problems.append(f"result was made from job '{made_from}', not '{paths['job'].name}'")
    labels = "oracle" if case.get("oracle_labels") else "dataset"
    if evaluation.get("labels") != labels:
        problems.append(f"result was made with {evaluation.get('labels')} labels, the case asks for {labels}")

    comparison = None
    if paths["reference"] is not None:
        surface, file = out / "surface_object.ply", out / "reference_comparison.json"
        if not surface.exists():
            problems.append("surface_object.ply missing: nothing to compare with the reference")
        else:
            reference = paths["reference"]

            def current():
                """The saved comparison, if it is of this surface with this reference as both are now."""
                saved = read_json(file) if file.exists() else None
                if (isinstance(saved, dict) and file.stat().st_mtime >= max(surface.stat().st_mtime, reference.stat().st_mtime)
                        and Path(str(saved.get("reference", ""))).resolve() == reference.resolve()):
                    return saved
                return None

            comparison, code = current(), 0
            if comparison is None:                           # other model, other reference, or a changed reference
                code = compare(surface, reference, file, paths["compare_log"])
                result["notes"].append(f"compared with the reference (exit code {code}, log {paths['compare_log'].name})")
                comparison = current() if code == 0 else None
            if comparison is None:
                problems.append("no current reference_comparison.json (compare_models.py failed)" if code else
                                "no current reference_comparison.json (compare_models.py left none for this reference)")
    if isinstance(comparison, dict):
        result["comparison"] = {k: v for k, v in comparison.items() if k not in ("rigid", "similarity")}
        for fit in ("rigid", "similarity"):
            result["comparison"][fit] = {k: v for k, v in (comparison.get(fit) or {}).items() if k != "T_reference_model"}

    sources = {"evaluation": evaluation, "comparison": comparison}
    result["metrics"] = [check_metric(metric, sources) for metric in case["metrics"]]
    failed = [m["name"] for m in result["metrics"] if m["status"] != PASS]
    outcome = model_outcome(evaluation) + "".join(f"; {p}" for p in problems)
    return done(FAIL if failed or problems else PASS, outcome)


# --------------------------------------------------------------------------- rebaseline

def rebaseline(suite: dict, results: list[dict], today: str) -> tuple[dict, list[str]]:
    """A copy of the suite with baselines and bounds of the checked model cases taken from
    their current values. Cases without a readable model result keep their numbers."""
    new, lines = copy.deepcopy(suite), []
    by_name = {r["name"]: r for r in results}
    for case in new["cases"]:
        result = by_name.get(case["name"])
        if case["expect"] != "model":
            continue
        if result is None or not result["metrics"]:
            lines.append(f"{case['name']}: kept ({'not selected' if result is None else result['outcome']})")
            continue
        values = {m["name"]: m["value"] for m in result["metrics"]}
        for metric in case["metrics"]:
            value = values.get(metric["name"])
            if value is None:
                lines.append(f"{case['name']}: {metric['name']} kept (no value)")
                continue
            old = (metric.get("baseline"), {k: metric[k] for k in BOUND_KEYS if k in metric})
            for key in BOUND_KEYS:
                metric.pop(key, None)
            metric["baseline"] = value if metric["kind"] == "count" else digits(value, 4)
            metric.update(bounds_for(metric["kind"], metric["baseline"], suite["bound_rule"]))
            now = (metric["baseline"], {k: metric[k] for k in BOUND_KEYS if k in metric})
            if now != old:
                lines.append(f"{case['name']}: {metric['name']}: baseline {old[0]} -> {now[0]}, bound {old[1]} -> {now[1]}")
        case["baseline_date"] = today
    return new, lines


def dump_suite(suite: dict) -> str:
    """JSON with one metric per line, so that value, baseline and bound read side by side."""
    def flat(match):
        return match.group(1) + re.sub(r"\n\s+", " ", match.group(2)) + match.group(3)

    text = json.dumps(suite, indent=1, ensure_ascii=False)
    text = re.sub(r"(\{)\n\s+([^{}\[\]]*?)\n\s+(\})", flat, text)
    return re.sub(r"(\[)\n\s+([^{}\[\]]*?)\n\s+(\])", flat, text) + "\n"


# --------------------------------------------------------------------------- output

def table(results: list[dict]) -> str:
    width = max([len(m["name"]) for r in results for m in r["metrics"]] + [6])
    lines = []
    for r in results:
        lines.append(f"{r['name']:<16} {r['status']:<8} {r['outcome']}")
        if r["metrics"]:
            lines.append(f"    {'metric':<{width}}  {'value':>10}  {'baseline':>10}  {'bound':<16} result")
        for m in r["metrics"]:
            lines.append(f"    {m['name']:<{width}}  {m['value_text']:>10}  {m['baseline_text']:>10}  "
                         f"{m['bound_text']:<16} {m['status']}" + (f" ({m['why']})" if m.get("why") else ""))
        lines += [f"    note: {note}" for note in r["notes"]]
    counts = {s: sum(r["status"] == s for r in results) for s in (PASS, FAIL, NOT_RUN, SKIPPED)}
    lines.append(f"{len(results)} cases: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n))
    return "\n".join(lines)


def results_row(r: dict) -> str:
    """One row with the columns of the Results table in docs/RECONSTRUCTION.md."""
    dash = "—"
    pose = scale = accuracy = fscore = dash
    truth = (r["evaluation"] or {}).get("truth")
    comparison = r["comparison"]
    if truth:
        add, surface = truth["pose"]["add_mm"], truth["surface"]
        pose = f"{add['median']:.1f} / {add['p90']:.1f} mm"
        scale = f"{100 * truth['scale_error']:+.1f} %"
        accuracy = f"{surface['accuracy']['median_mm']:.2f} / {surface['accuracy']['p90_mm']:.1f} mm"
        fscore = f"{surface['fscore_1mm']:.2f} / {surface['fscore_2mm']:.2f}"
    elif comparison and comparison.get("rigid"):
        to_reference = comparison["rigid"]["model_to_reference_mm"]
        scale = f"size {100 * (comparison['model_size_relative_to_reference'] - 1):+.1f} % vs reference"
        accuracy = f"{to_reference['median_mm']:.2f} / {to_reference['p90_mm']:.1f} mm to the reference"
        fscore = f"F@2 mm {comparison['rigid']['fscore_2mm']:.2f}"
    outcome = r["outcome"] if r["status"] in (PASS, FAIL) else f"{r['status'].lower()}: {r['outcome']}"
    return f"| {r['title']} | {outcome} | {pose} | {scale} | {accuracy} | {fscore} |"


def markdown(results: list[dict], heading: str) -> str:
    lines = [heading, "",
             "| Case | Outcome | Pose ADD median / p90 | Scale error | Surface accuracy median / p90 | F-score @1 mm / @2 mm |",
             "|---|---|---|---|---|---|"]
    lines += [results_row(r) for r in results]
    lines += ["", "| Case | Gate | Metric | Value | Baseline | Bound | Result |", "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['title']} | {r['status']} | outcome: {r['outcome']} | | | expected: {r['expect']} | {r['status']} |")
        lines += [f"| | | {m['name']} | {m['value_text']} | {m['baseline_text']} | {m['bound_text']} | {m['status']} |"
                  for m in r["metrics"]]
    notes = [f"- {r['name']}: {note}" for r in results for note in r["notes"]]
    return "\n".join(lines + ([""] + notes if notes else [])) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suite", type=Path, default=HERE / "suite.json")
    ap.add_argument("--root", type=Path, help=f"folder with jobs, truth and results (default: ${ROOT_ENV}, then the suite's root)")
    ap.add_argument("--cases", help="comma-separated case names (default: all)")
    ap.add_argument("--out-suffix", default="", help="appended to every result folder name; empty reuses the standing folders")
    ap.add_argument("--check-only", action="store_true", help="run nothing, check the results that exist")
    ap.add_argument("--report", type=Path, help="also write a Markdown report")
    ap.add_argument("--rebaseline", type=Path, metavar="NEW_SUITE", help="write a suite with baselines and bounds from the current results")
    ap.add_argument("--strict", action="store_true", help="a skipped case fails the suite")
    a = ap.parse_args(argv)

    suite = json.loads(a.suite.read_text(encoding="utf-8"))
    names = [c["name"] for c in suite["cases"]]
    selected = a.cases.split(",") if a.cases else names
    unknown = [n for n in selected if n not in names]
    if unknown:
        ap.error(f"unknown case {', '.join(unknown)}; the suite has {', '.join(names)}")
    if a.rebaseline and a.rebaseline.resolve() == a.suite.resolve():
        ap.error("--rebaseline must name a new file; the suite itself is never overwritten")
    root = suite_root(suite, a.root)

    results = []
    for case in (c for c in suite["cases"] if c["name"] in selected):
        paths = case_paths(suite, case, root, a.out_suffix)
        if not a.check_only and not missing_inputs(paths):
            print(f"running {case['name']} -> {paths['out']} (log {paths['log'].name})", flush=True)
            started = time.time()
            code = run_case(case, paths)
            print(f"  exit code {code} after {time.time() - started:.0f} s", flush=True)
        results.append(check_case(case, paths))

    print(table(results))
    passed = all(r["status"] == PASS or (r["status"] == SKIPPED and not a.strict) for r in results)
    print("suite " + ("PASSED" if passed else "FAILED") + (" (strict: skipped cases count)" if a.strict else ""))
    summary = {"suite": str(a.suite), "root": str(root), "suffix": a.out_suffix, "check_only": a.check_only,
               "checked": time.strftime("%Y-%m-%dT%H:%M:%S"), "passed": passed, "cases": results}
    if root.is_dir():
        file = root / suite["work"] / f"suite-summary{a.out_suffix}.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"wrote {file}")
    if a.report:
        heading = f"Reconstruction suite, {summary['checked'][:10]}: {'passed' if passed else 'FAILED'}"
        a.report.write_text(markdown(results, heading), encoding="utf-8")
        print(f"wrote {a.report}")
    if a.rebaseline:
        new, lines = rebaseline(suite, results, summary["checked"][:10])
        a.rebaseline.write_text(dump_suite(new), encoding="utf-8")
        print("\n".join(lines + [f"wrote {a.rebaseline}: compare it with {a.suite} before adopting it"]))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
