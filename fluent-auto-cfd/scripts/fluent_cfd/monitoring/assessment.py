"""Offline diagnostic summaries. A failure replay never grants an acceptance flag."""
from __future__ import annotations

import json
from pathlib import Path

from .collector import collect
from .diagnosis import diagnose
from ..config.loader import load_config
from ..physics.solution_plan import segments
from ..results import read


def _json(file):
    return json.loads(read(file))


def inspect_run(directory: Path):
    folder = Path(directory).resolve(strict=True)
    record = _json(folder / "run-manifest.json")
    if record.get("command") != "simulate" or record.get("run_id") != folder.name:
        raise ValueError("Expected a configured v2 run directory")
    if record["status"] == "passed":
        from ..verification import verified_run
        verified = verified_run(folder)
        case, rows, samples, verdict = verified.case, verified.residuals, verified.samples, verified.g3
    else:
        rows, samples, verdict = [], [], None
        if not (folder / "resolved-case.json").is_file():
            return {"status": record["status"], "accepted": False, "failure": record.get("error"),
                    "failed_stage": record.get("failed_stage"), "reason": "configuration unavailable"}
        case = load_config(folder / "resolved-case.json")
        if (folder / "results/g3.json").is_file():
            verdict = _json(folder / "results/g3.json")
    output = {"run_id": folder.name, "name": case.name, "status": record["status"],
              "case_sha256": case.sha256, "accepted": record["status"] == "passed",
              "failed_stage": record.get("failed_stage"), "failure": record.get("error")}
    texts = []
    for part in segments(case):
        log = folder / part.directory / "fluent.trn"
        if not log.is_file():
            continue
        text = read(log)
        texts.append(text)
        if record["status"] != "passed":
            try:
                previous = rows[-1]["iteration"] if rows and case.control.mode == "transient" else None
                r, m = collect(text, case, _json(folder / "zones.json"), start=part.start, stop=part.stop,
                               previous_iteration=previous)
                rows.extend(r)
                samples.extend(m)
            except (KeyError, OSError, ValueError) as exc:
                output["incomplete_evidence"] = str(exc)
                break
    diagnosis = diagnose(rows, samples, case, transcript="\n".join(texts), verdict=verdict)
    # A short transient history is expected to be statistically inconclusive.
    # Point to the exact failed inner windows even when terminal samples are few.
    if case.control.mode == "transient" and verdict is not None:
        issues = [{"step": r["step"], "residual_max": r["residual_max"], "tail_size": r["tail_size"]}
                  for r in verdict["step_details"] if not r["residuals_passed"]]
        if issues:
            diagnosis["findings"].append({"code": "inner_iteration_limit", "severity": "warning",
                                           "evidence": issues, "message": "至少一个时间步的步内残差未通过。"})
        from .energy_diagnosis import energy_findings, energy_issues
        details = energy_issues(verdict, case.criteria.energy_imbalance)
        if details:
            output["energy_rejection"] = details
            diagnosis["findings"].extend(energy_findings(details))
            diagnosis["summary"]["status"] = "findings"
        output["statistics"] = verdict["statistical_stability"]
        output["physical_time_completed"] = verdict["physical_time_completed"]
    return {**output, **diagnosis}
