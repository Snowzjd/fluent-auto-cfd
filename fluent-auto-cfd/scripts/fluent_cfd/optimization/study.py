"""Replay-only surrogate assessment and finite candidate recommendations. No launch authority."""
from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timezone

from ..batch.parameters import _parameters, _rows, expand_cases
from ..config.loader import parse_document
from ..config.models import CaseConfig
from ..results import digest, document
from .dataset import prepare_dataset
from .surrogate import holdout_metrics


def _split(dataset):
    rows = dataset["samples"]
    return tuple([rows[i] for i in dataset["split"][subset]] for subset in ("train","holdout"))


def _assessment(data):
    train, holdout = _split(data)
    models = {}
    for j, objective in enumerate(data["objectives"]):
        evaluation = holdout_metrics([r["x"] for r in train], [r["y"][j] for r in train],
                                     [r["x"] for r in holdout], [r["y"][j] for r in holdout], data["bounds"])
        prediction = evaluation.pop("predictions")
        models[objective] = {**evaluation, "unit": data["objective_units"][objective],
                             "holdout":[{"row":r["row"], "run_id":r["run_id"], "observed":r["y"][j],
                                         **{k:v[i] for k,v in prediction.items()}} for i,r in enumerate(holdout)]}
    return {"schema":"fluent-auto-cfd/assessment-v1", "models":models, "plan_sha256":data["plan_sha256"],
            "n_excluded":len(data["split"]["excluded"]),
            "limitations":data["limitations"], "approved_for_design":False,
            "scope":"Untuned, grouped holdout. Gaussian intervals are model-based, not experimental coverage."}


def _candidates(batch, data, pool):
    if Path(pool).is_symlink() or not Path(pool).is_file():
        raise ValueError("Candidate pool must be a local file")
    with Path(pool).open("rb") as stream:
        raw = stream.read(1024*1024+1)
    candidate = parse_document(raw, ".json")
    if (candidate.keys() != {"parameters","rows","feasible"} or candidate["parameters"] != data["parameters"]
            or not isinstance(candidate["feasible"],list)):
        raise ValueError("Candidate pool needs the identical ordered SI parameters, rows, and a feasible mask")
    # bool equals 0/1 under ordinary Python dictionary comparison. Validate
    # the actual candidate definitions as strictly as the frozen batch.
    pars = _parameters(candidate["parameters"])
    rows = _rows(pars, candidate["rows"])
    mask = candidate["feasible"]
    if len(mask) != len(rows) or any(type(v) is not bool for v in mask):
        raise ValueError("Require an explicit boolean constraint result for each candidate")
    plan_path = Path(batch)/"batch.json"
    import hashlib
    plan_raw = plan_path.read_bytes()
    if hashlib.sha256(plan_raw).hexdigest() != data["plan_sha256"]:
        raise ValueError("Source plan changed before prediction")
    base = CaseConfig.model_validate(json.loads(plan_raw)["base"])
    cases = expand_cases(base,pars,rows)
    failed = [r["x"] for r in data["samples"] if r["split"] == "excluded"]
    pool_x = [[row[name] for name in data["input_columns"]] for row in rows]
    def flagged(x):
        return any(max(abs(a-b)/(hi-lo) for a,b,(lo,hi) in zip(x,y,data["bounds"])) <= 1e-10
                   for y in failed)
    allowed = [ok and not flagged(x) for ok,x in zip(mask,pool_x)]
    return cases, pool_x, allowed, hashlib.sha256(raw).hexdigest()


def _predict(folder, data, pool, *, budget, directions, reference):
    from .single import recommend_single
    from .multi import recommend_multi
    objectives = data["objectives"]
    if not isinstance(directions,list) or len(directions) != len(objectives):
        raise ValueError("Supply one explicit min/max direction per objective")
    cases, candidate_x, mask, signature = _candidates(folder,data,pool)
    # Refit on all valid observations only after the independent error assessment.
    usable = [r for r in data["samples"] if r["split"] in ("train","holdout")]
    x = [row["x"] for row in usable]
    y = [row["y"] for row in usable]
    if len(objectives) == 1:
        if reference is not None:
            raise ValueError("A hypervolume reference is only meaningful for two objectives")
        result = recommend_single(x,[v[0] for v in y],candidate_x,data["bounds"],feasible=mask,
                                  direction=directions[0],budget=budget)
    else:
        if reference is None:
            raise ValueError("Supply an explicit dominated two-objective reference in SI units")
        result = recommend_multi(x,y,candidate_x,data["bounds"],feasible=mask,
                                 reference=reference,directions=tuple(directions),budget=budget)
        result["observed_pareto_rows"] = [usable[i]["row"] for i in result["pareto_indices"]]
    for row in result["recommendations"]:
        case = cases[row["index"]]
        row["case_sha256"] = case.sha256
        row["inputs"] = dict(zip(data["input_columns"],row["x"]))
        row["predicted_only"] = True
    result.update(schema="fluent-auto-cfd/recommendations-v1", pool_sha256=signature, plan_sha256=data["plan_sha256"],
                  solver_sha256=data["solver_sha256"], mesh_sha256=data["mesh_sha256"], objectives=objectives,
                  objective_units=data["objective_units"], directions=directions, observed_rows=[r["row"] for r in usable],
                  purpose=data["purpose"], limitations=data["limitations"], execution_authorized=False,
                  fit_scope="All accepted observations, after untouched grouped holdout evaluation")
    return result


def study(batch, output, *, objectives, holdout_fraction=.2, separation=.05, seed=0,
          candidates=None, budget=None, directions=None, reference=None):
    folder, dest = Path(batch).resolve(strict=True), Path(output).resolve()
    if dest.is_relative_to(folder) or dest.exists():
        raise ValueError("Choose a fresh study directory outside the source batch")
    if candidates is None and any(v is not None for v in (budget,directions,reference)):
        raise ValueError("Acquisition options require an explicit candidate pool")
    if candidates is not None and (budget is None or directions is None):
        raise ValueError("A recommendation requires an explicit candidate budget and directions")
    dataset = prepare_dataset(folder,objectives=objectives,holdout_fraction=holdout_fraction,
                              separation=separation,seed=seed)
    assessment = _assessment(dataset)
    artifacts = {"dataset.json":dataset,"assessment.json":assessment}
    if candidates is not None:
        artifacts["recommendations.json"] = _predict(folder,dataset,candidates,budget=budget,
                                                      directions=directions,reference=reference)
    from .report import render_study
    html = render_study(dataset, assessment, artifacts.get("recommendations.json"))
    dest.mkdir(parents=True)
    with (dest / "report.html").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(html)
    for name,value in artifacts.items():
        document(dest/name,value)
    manifest = {"schema":"fluent-auto-cfd/study-v1", "plan_sha256":dataset["plan_sha256"],
                "files":{n:digest(dest/n) for n in artifacts}, "report_sha256":digest(dest/"report.html"),"report_revision":3,
                "solver_started":False,"execution_authorized":False,
                "recorded_utc":datetime.now(timezone.utc).isoformat(timespec="seconds")}
    document(dest/"study.json",manifest)
    train, test = _split(dataset)
    return {"report":str(dest/"report.html"), "study":str(dest/"study.json"),"study_sha256":digest(dest/"study.json"),
            "train":len(train),"holdout":len(test),
            "excluded":assessment["n_excluded"],"metrics":{k:{q:v[q] for q in ("unit","rmse","mae","coverage_95")}
                                                           for k,v in assessment["models"].items()},
            "recommendations":len(artifacts.get("recommendations.json",{}).get("recommendations",[])),
            "solver_started":False,"execution_authorized":False}
