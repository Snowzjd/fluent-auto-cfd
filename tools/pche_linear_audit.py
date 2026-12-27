"""Freeze and replay affine and quadratic comparators at the three existing PCHE candidates."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from math import isfinite
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    _skill = _root / "fluent-auto-cfd" if (_root / "fluent-auto-cfd/scripts").is_dir() else _root
    sys.path.insert(0, str(_skill / "scripts"))

import numpy as np

if __package__:
    from .pche_trajectory_validation import _OBJECTIVES, _archive_hash, _read_json, _require, _summary, _table
else:
    from pche_trajectory_validation import _OBJECTIVES, _archive_hash, _read_json, _require, _summary, _table
from fluent_cfd.integrations.gci import _checked_path, _sha
from fluent_cfd.optimization.support import joint_support
from fluent_cfd.optimization.verification import _canonical, _utc


_SCHEMA = "pche-response-surface-forecast/v1"
_REVIEW = "pche-response-surface-candidate-review/v1"
_FORMS = {"linear": ["1", "hot", "cold"], "quadratic": ["1", "hot", "cold", "hot²", "cold²", "hot*cold"]}


def _source(path, expected):
    value, actual = _read_json(path)
    _require(actual == _sha(expected, path.name), f"{path.name} differs from its pinned SHA-256")
    return value


def _exact(left, right, reason):
    _require(_canonical(left) == _canonical(right), reason)


def _source_paths(args):
    return args.study / "study.json", args.study / "dataset.json", args.study / "recommendations.json", args.selection, args.trajectory


def _load(args):
    study_file, dataset_file, recommendation_file, selection_file, trajectory_file = _source_paths(args)
    study = _source(study_file, args.study_sha256)
    selection = _source(selection_file, args.selection_sha256)
    trajectory = _source(trajectory_file, args.trajectory_sha256)
    data = _source(dataset_file, study["files"]["dataset.json"])
    recommendation = _source(recommendation_file, study["files"]["recommendations.json"])
    _require(study["schema"] == "fluent-auto-cfd/study-v1"
             and data["schema"] == "fluent-auto-cfd/dataset-v1"
             and recommendation["schema"] == "fluent-auto-cfd/recommendations-v1"
             and selection["schema"] == "fluent-auto-cfd/pche-operating-points-v1"
             and trajectory["schema"] == "pche-morris-trajectory-validation/v1"
             and study["solver_started"] is False and study["execution_authorized"] is False
             and selection["solver_started"] is False and selection["execution_authorized"] is False
             and trajectory["solver_started"] is False
             and selection["study_sha256"] == args.study_sha256.lower()
             and selection["forecast_utc"] == study["recorded_utc"], "Incompatible or executable source seals")
    _require(study["plan_sha256"] == data["plan_sha256"] == recommendation["plan_sha256"]
             == selection["plan_sha256"] == trajectory["source"]["plan_sha256"]
             and data["mesh_sha256"] == recommendation["mesh_sha256"] == trajectory["source"]["mesh_sha256"]
             and data["solver_sha256"] == recommendation["solver_sha256"] == trajectory["source"]["solver_sha256"]
             and recommendation["pool_sha256"] == selection["pool_sha256"]
             and selection["design_sha256"] == trajectory["source"]["design_file_sha256"],
             "Source batch, design or mesh identities disagree")
    _require(data["objectives"] == recommendation["objectives"] == selection["objectives"] == list(_OBJECTIVES)
             and data["objective_units"] == recommendation["objective_units"] == trajectory["objective_units"] == _OBJECTIVES
             and selection["units"] == list(_OBJECTIVES.values())
             and len(data["samples"]) == 30 and not data["split"]["excluded"], "Expected both objectives on 30 accepted rows")
    _exact(data["input_columns"], trajectory["input_columns"], "Trajectory input columns differ")
    _exact(data["bounds"], trajectory["input_bounds"], "Trajectory input bounds differ")
    samples = {}
    for i, row in enumerate(data["samples"], 1):
        _require(type(row["row"]) is int and row["row"] == i and row["status"] == "passed",
                 "Invalid source row order or status")
        samples[i] = row
    oof = {}
    folds = []
    _require(len(trajectory["folds"]) == 10, "Expected ten sealed trajectories")
    for i, fold in enumerate(trajectory["folds"], 1):
        expected = list(range(3 * i - 2, 3 * i + 1))
        _require(fold["trajectory"] == i and fold["test_rows"] == expected
                 and fold["train_rows"] == [n for n in samples if n not in expected]
                 and [point["row"] for point in fold["points"]] == expected, "Invalid sealed trajectory rows")
        for point in fold["points"]:
            row = samples[point["row"]]
            keys = ("x", "y", "run_id", "case_sha256", "manifest_sha256", "native_files")
            _exact([point[k] for k in keys], [row[k] for k in keys], "Trajectory and Study sample differ")
            _require(point["primary_split"] == row["split"], "Trajectory differs from frozen 24/6 split")
            oof[point["row"]] = point["support"]
        folds.append((fold["train_rows"], fold["test_rows"]))
    train, test = ([i + 1 for i in data["split"][field]] for field in ("train", "holdout"))
    _require(len(train) == 24 and len(test) == 6 and set(train).isdisjoint(test)
             and sorted(train + test) == list(samples)
             and all(samples[n]["split"] == "train" for n in train)
             and all(samples[n]["split"] == "holdout" for n in test), "Expected the original 24/6 split")
    candidates = []
    _require(len(recommendation["recommendations"]) == len(selection["points"]) == 3,
             "Expected the original three selected operating points")
    for rank, (rec, item) in enumerate(zip(recommendation["recommendations"], selection["points"], strict=True), 1):
        medium = item["cases"]["medium"]
        _require(item["rank"] == rank and item["candidate_index"] == rec["index"] and rec["predicted_only"] is True
                 and medium["case_sha256"] == rec["case_sha256"] and medium["mesh_sha256"] == data["mesh_sha256"]
                 and rec["x"] == [item["inputs"][key] for key in data["input_columns"]]
                 and rec["x"] not in [row["x"] for row in samples.values()], "Selection differs or was already sampled")
        for k in ("inputs", "mean", "lower95", "upper95"):
            _exact(rec[k], item[k], f"Selection differs from main recommendation {k}")
        candidates.append({"rank": rank, "candidate_index": rec["index"], "case_sha256": rec["case_sha256"],
                           "inputs": rec["inputs"], "x": rec["x"], "gp_prediction": rec["mean"],
                           "gp_lower95": rec["lower95"], "gp_upper95": rec["upper95"]})
    _require(len({row["case_sha256"] for row in candidates}) == len({row["candidate_index"] for row in candidates}) == 3,
             "The three comparison cases must be distinct")
    source = {"study_sha256": args.study_sha256.lower(), "selection_sha256": args.selection_sha256.lower(),
              "trajectory_sha256": args.trajectory_sha256.lower(),
              "dataset_sha256": study["files"]["dataset.json"], "recommendations_sha256": study["files"]["recommendations.json"],
              **{k: data[k] for k in ("plan_sha256", "mesh_sha256", "solver_sha256")}}
    return data["bounds"], samples, (train, test), folds, oof, candidates, source


def _matrix(inputs, bounds, model):
    raw, limits = np.asarray(inputs, dtype=float), np.asarray(bounds, dtype=float)
    _require(raw.ndim == 2 and raw.shape[1] == 2 and limits.shape == (2, 2)
             and np.isfinite(raw).all() and np.isfinite(limits).all()
             and (limits[:, 1] > limits[:, 0]).all()
             and (raw >= limits[:, 0]).all() and (raw <= limits[:, 1]).all(), "Invalid declared 2D design")
    a, b = ((raw - limits[:, 0]) / (limits[:, 1] - limits[:, 0])).T
    terms = [np.ones_like(a), a, b]
    if model == "quadratic":
        terms.extend((a * a, b * b, a * b))
    return np.column_stack(terms)


def _fit(x, y, q, bounds, model):
    matrix = _matrix(x, bounds, model)
    targets = np.asarray(y, dtype=float)
    _require(targets.shape == (len(matrix), 2) and np.isfinite(targets).all(), "Invalid paired objectives")
    coef, _, rank, singular = np.linalg.lstsq(matrix, targets, rcond=None)
    _require(rank == matrix.shape[1] and np.isfinite(singular).all() and singular[-1] > 0,
             f"{model}: rank-deficient response surface")
    predicted = _matrix(q, bounds, model) @ coef
    _require(np.isfinite(predicted).all(), "Nonfinite response surface prediction")
    return {"rank": int(rank), "condition_number": float(singular[0] / singular[-1]),
            "n_train": len(matrix), "terms": _FORMS[model], "coefficients_by_objective": coef.T.tolist()}, predicted.tolist()


def _error(pred, real):
    return {"prediction": pred, "observed": real, "signed_error": pred - real, "absolute_error": abs(pred - real)}


def _aggregate(points):
    return {model: {name: {
        "overall": _summary([p["models"][model][i] for p in points]),
        "by_hull": {status: _summary([p["models"][model][i] for p in points if p["support"]["hull"] == status])
                    for status in ("inside", "outside", "indeterminate")},
        "by_training_box": {("outside" if val else "inside"): _summary(
            [p["models"][model][i] for p in points if p["support"]["outside_box"] is val]) for val in (False, True)},
    } for i, name in enumerate(_OBJECTIVES)} for model in _FORMS}


def _split_result(rows, train, test, bounds, *, expected_support=None):
    x, y, q = ([rows[n][k] for n in subset] for k, subset in (("x", train), ("y", train), ("x", test)))
    locations = joint_support(x, q, bounds)
    points = [{"row": n, "support": {"hull": loc["hull"], "outside_box": loc["outside_box"]}, "models": {}}
              for n, loc in zip(test, locations, strict=True)]
    if expected_support is not None:
        for point in points:
            original = expected_support[point["row"]]
            _exact(point["support"], {k: original[k] for k in point["support"]}, "Sealed trajectory support differs")
    fits = {}
    for model in _FORMS:
        fits[model], predictions = _fit(x, y, q, bounds, model)
        for point, observed, predicted in zip(points, (rows[n]["y"] for n in test), predictions, strict=True):
            point["models"][model] = [_error(p, o) for p, o in zip(predicted, observed, strict=True)]
    return {"train_rows": train, "test_rows": test, "fits": fits, "metrics": _aggregate(points), "points": points}


def forecast(args, recorded=None):
    bounds, rows, holdout, folds, oof, candidates, source = _load(args)
    fixed = _split_result(rows, *holdout, bounds)
    results = [_split_result(rows, *fold, bounds, expected_support=oof) for fold in folds]
    x, y = ([row[k] for row in rows.values()] for k in ("x", "y"))
    q = [point["x"] for point in candidates]
    fits = {}
    for model in _FORMS:
        fits[model], predictions = _fit(x, y, q, bounds, model)
        for point, prediction in zip(candidates, predictions, strict=True):
            point.setdefault("reference_predictions", {})[model] = prediction
    signature_keys = ("study_sha256", "dataset_sha256", "recommendations_sha256", "selection_sha256", "trajectory_sha256")
    _require(all(_archive_hash(path) == source[key] for path, key in zip(_source_paths(args), signature_keys, strict=True)),
             "Sealed sources changed during response surface audit")
    when = recorded or datetime.now(timezone.utc).isoformat(timespec="microseconds")
    _utc(when, "response surface forecast")
    return {"schema": _SCHEMA, "status": "sealed_response_surface_forecast", "recorded_utc": when,
            "candidate_results_used": False, "solver_started": False, "ranking_changed": False,
            "reference_only": True, "source": source, "objectives": _OBJECTIVES, "bounds": bounds,
            "fixed_24_6": fixed, "trajectory_folds": results,
            "trajectory_summary": _aggregate([pt for fold in results for pt in fold["points"]]),
            "all_30_fits": fits, "candidates": candidates,
            "limitations": "Fixed-design least squares comparators on the same points. No predictive intervals, acquisition, reranking or design approval."}


def _bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _html_forecast(data):
    rows = [[point["rank"], point["candidate_index"], model, *(f"{x:.8g}" for x in values)]
            for point in data["candidates"] for model, values in
            {"GP": point["gp_prediction"], **point["reference_predictions"]}.items()]
    return ("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PCHE 候选对照预测</title>
<style>body{font:16px/1.6 system-ui,sans-serif;margin:2rem auto;max-width:950px;padding:0 1rem}
table{border-collapse:collapse}th,td{padding:.45rem;border:1px solid #ddd}</style>
<h1>PCHE 候选对照预测</h1><p>对应同一组已选候选。线性与二次响应面用原 30 组重拟合。</p>"""
            + f"<p>封存 UTC {escape(data['recorded_utc'])}</p>"
            + _table(("原序", "候选索引", "模型", "热侧壁热 (W)", "双侧静压功率 (µW)"), rows)
            + "<p>对照模型的留出误差和条件数见 JSON。候选排序沿用主研究。</p></html>\n")


def _save(target, data, html, primary):
    _require(not target.exists() and not target.is_symlink(), "Choose a new output directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = _bytes(data)
    with TemporaryDirectory(prefix=".linear-audit-", dir=target.parent) as temporary:
        staging = Path(temporary) / "report"
        staging.mkdir()
        (staging / primary).write_bytes(raw)
        (staging / "report.html").write_bytes(html.encode("utf-8"))
        staging.rename(target)
    return sha256(raw).hexdigest()


def _verified_forecast(args):
    root = _checked_path(args.check, directory=True)
    path = root / "forecast.json"
    pin = _sha(args.forecast_sha256, "response surface forecast")
    stored = _source(path, pin)
    replay = forecast(args, recorded=stored["recorded_utc"])
    _require({p.name for p in root.iterdir()} == {"forecast.json", "report.html"}
             and _checked_path(path).read_bytes() == _bytes(replay)
             and _checked_path(root / "report.html").read_bytes() == _html_forecast(replay).encode("utf-8"),
             "Response surface forecast differs from independent replay")
    return replay


def _timestamp(value):
    _require(isinstance(value, str) and re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,7})?(?:Z|\+00:00)", value), "Invalid candidate UTC")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    seconds = int(stamp.replace(microsecond=0).timestamp())
    fraction = (value[20:].split("+", 1)[0].removesuffix("Z") if value[19] == "." else "")
    return seconds * 10_000_000 + int((fraction + "0000000")[:7])


def review(frozen, forecast_pin, primary_stamp, paths, pins):
    candidates = frozen["candidates"]
    points, runs, process_times = [], set(), set()
    required = list(_OBJECTIVES)
    for point, path, pin in zip(candidates, paths, pins, strict=True):
        result = _source(path, pin)
        own = frozen["source"]
        _require(result["schema"] == "fluent-auto-cfd/candidate-comparison-v1"
                 and result["study_sha256"] == own["study_sha256"] and result["plan_sha256"] == own["plan_sha256"]
                 and result["mesh_sha256"] == own["mesh_sha256"] and result["solver_sha256"] == own["solver_sha256"]
                 and result["case_sha256"] == point["case_sha256"]
                 and result["verified_gates"] == ["G0", "G1", "G2", "G3", "G4"]
                 and result["solver_started"] is False and result["engineering_approval"] is False
                 and result["inputs"] == point["inputs"], f"Candidate {point['rank']} receipt differs from frozen case or G4 scope")
        _require(_timestamp(result["forecast_utc"]) == _timestamp(primary_stamp),
                 "Candidate receipt refers to a different primary forecast timestamp")
        run_id = result["run_id"]
        _require(isinstance(run_id, str) and re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{12}", run_id)
                 and run_id not in runs, "Require three distinct original native cold runs")
        starts = [_timestamp(value) for value in result["native_process_creation_utc"]]
        allocated = _timestamp(result["allocated_utc"])
        run_time = datetime.strptime(run_id[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        _require(allocated == _timestamp(run_time.isoformat()) and allocated > _timestamp(frozen["recorded_utc"])
                 and len(starts) >= 3 and starts[0] >= allocated and starts[0] == _timestamp(result["started_utc"])
                 and all(a < b for a, b in zip(starts, starts[1:])) and not process_times.intersection(starts),
                 "Candidate allocation and independent native processes must follow the reference forecast")
        runs.add(run_id)
        process_times.update(starts)
        _require(result["objectives"].keys() == _OBJECTIVES.keys()
                 and result["native_files"].keys() == {"final.cas.h5", "final.dat.h5"},
                 "Candidate native hash inventory or objective inventory differs")
        outcomes = {}
        for i, key in enumerate(required):
            row = result["objectives"][key]
            exact = row["cfd"]
            _require(row["unit"] == _OBJECTIVES[key] and type(exact) in (int, float)
                     and isfinite(exact) and exact > 0, "Candidate objective is not qualified")
            _exact([row["prediction"], row["lower95"], row["upper95"]],
                   [point["gp_prediction"][i], point["gp_lower95"][i], point["gp_upper95"][i]],
                   "Original GP prediction or interval differs")
            estimates = {"GP": point["gp_prediction"], **point["reference_predictions"]}
            outcomes[key] = {model: _error(values[i], exact) for model, values in estimates.items()}
        points.append({"rank": point["rank"], "candidate_index": point["candidate_index"], "run_id": run_id,
                       "case_sha256": point["case_sha256"], "inputs": point["inputs"],
                       "receipt_sha256": _sha(pin, "candidate check"), "allocated_utc": result["allocated_utc"],
                       "native_process_creation_utc": result["native_process_creation_utc"],
                       "native_files": {key: _sha(value, key) for key, value in result["native_files"].items()},
                       "objectives": outcomes})
    summaries = {model: {name: _summary([point["objectives"][name][model] for point in points])
                          for name in _OBJECTIVES} for model in ("GP", *_FORMS)}
    return {"schema": _REVIEW, "status": "compared", "forecast_sha256": forecast_pin.lower(),
            "forecast_recorded_utc": frozen["recorded_utc"], "source": frozen["source"], "objective_units": _OBJECTIVES,
            "candidate_receipts_reused": True, "solver_started": False, "ranking_changed": False, "reference_only": True,
            "candidates": points, "summary": summaries,
            "limitations": "Three originally selected same-grid CFD points only. Independent candidate-check receipts provide G4 and local chronology evidence. The comparison does not reselect or validate models globally."}


def _html_review(data):
    rows = [[point["rank"], name, data["objective_units"][name], model,
             *(f'{record[key]:.8g}' for key in ("observed", "prediction", "absolute_error"))]
            for point in data["candidates"] for name, values in point["objectives"].items()
            for model, record in values.items()]
    aggregate = [[model, name, data["objective_units"][name], f'{item["rmse"]:.8g}', f'{item["mae"]:.8g}']
                 for model, block in data["summary"].items() for name, item in block.items()]
    return ("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PCHE 候选对照回验</title>
<style>body{font:16px/1.55 system-ui,sans-serif;margin:2rem auto;max-width:950px;padding:0 1rem}
table{border-collapse:collapse}th,td{padding:.45rem;border:1px solid #ddd}</style>
<h1>PCHE 三个同网格候选的对照回验</h1>
<p>三个候选均使用独立 G4 回验。两种响应面在三个原生算例的分配及求解前封存。比较范围限于这三个原候选。</p>"""
            + _table(("原序", "目标", "单位", "模型", "CFD", "预测", "绝对误差"), rows)
            + _table(("模型", "目标", "单位", "RMSE", "MAE"), aggregate) + "</html>\n")


def _arguments(parser):
    for name in ("study", "selection", "trajectory"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)


def _target(args):
    target = args.output.absolute()
    _require(not any(target.resolve() == path.resolve() or target.resolve().is_relative_to(path.parent.resolve())
                     for path in _source_paths(args)), "Output must stay outside the frozen source directories")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    _arguments(parser)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path, help="independently replay the frozen forecast")
    parser.add_argument("--forecast-sha256")
    parser.add_argument("--candidate-check", nargs=3, type=Path)
    parser.add_argument("--candidate-sha256", nargs=3)
    review_mode = parser.add_mutually_exclusive_group()
    review_mode.add_argument("--compare", dest="review", type=Path)
    review_mode.add_argument("--verify-review", type=Path)
    parser.add_argument("--review-sha256")
    args = parser.parse_args(argv)
    try:
        review_target = args.review or args.verify_review
        _require(bool(args.check) == bool(args.forecast_sha256)
                 and bool(review_target) == bool(args.candidate_check) == bool(args.candidate_sha256)
                 and bool(args.verify_review) == bool(args.review_sha256)
                 and (not review_target or args.check), "Supply complete forecast and candidate replay inputs")
        if args.output:
            target = _target(args)
            _require(not target.exists() and not target.is_symlink(), "Choose a new output directory")
            data = forecast(args)
            signature = _save(target, data, _html_forecast(data), "forecast.json")
            answer = {"status": data["status"], "recorded_utc": data["recorded_utc"],
                      "forecast_sha256": signature, "file": str(target / "forecast.json")}
        else:
            data = _verified_forecast(args)
            answer = {"status": "verified", "forecast_sha256": args.forecast_sha256.lower(),
                      "recorded_utc": data["recorded_utc"]}
        if review_target:
            target = review_target.absolute()
            sources = [path.parent for path in _source_paths(args)] + [args.check]
            _require(not any(target.resolve().is_relative_to(path.resolve()) for path in sources)
                     and not any(target.resolve() == path.resolve() for path in args.candidate_check),
                     "Review must write outside the candidate and frozen source directories")
            primary = _source(args.study / "study.json", args.study_sha256)
            checked = review(data, args.forecast_sha256, primary["recorded_utc"], args.candidate_check, args.candidate_sha256)
            html = _html_review(checked)
            filename = "review.json"
            if args.verify_review:
                root = _checked_path(target, directory=True)
                signature = sha256(_bytes(checked)).hexdigest()
                _require(signature == _sha(args.review_sha256, "candidate review")
                         and {path.name for path in root.iterdir()} == {filename, "report.html"}
                         and _checked_path(root / filename).read_bytes() == _bytes(checked)
                         and _checked_path(root / "report.html").read_bytes() == html.encode("utf-8"),
                         "Saved candidate review differs from its external pin or independent replay")
            else:
                signature = _save(target, checked, html, filename)
            answer.update(status="verified" if args.verify_review else checked["status"], review_sha256=signature,
                          file=str(target / filename), html=str(target / "report.html"))
        print(json.dumps({**answer, "solver_started": False}, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

