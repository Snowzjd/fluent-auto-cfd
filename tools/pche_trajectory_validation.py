"""Read-only PCHE sensitivity check with one entire Morris trajectory held out per fold."""

from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import fmean
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    _skill = _root / "fluent-auto-cfd" if (_root / "fluent-auto-cfd/scripts").is_dir() else _root
    sys.path.insert(0, str(_skill / "scripts"))

import numpy as np

from fluent_cfd.batch.compare import INLET_PRESSURE_POWER, INLET_PRESSURE_POWER_UNIT
from fluent_cfd.batch.ledger import Ledger, _DATABASE
from fluent_cfd.batch.parameters import _parameters, expand_cases
from fluent_cfd.batch.runner import _entries
from fluent_cfd.batch.sensitivity import _checked_design, morris_design
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.integrations.gci import _checked_path, _sha
from fluent_cfd.optimization.dataset import prepare_dataset
from fluent_cfd.optimization.support import joint_support
from fluent_cfd.optimization.surrogate import holdout_metrics
from fluent_cfd.optimization.verification import _canonical, _strict_load
from fluent_cfd.physics.nitrogen import validate_nitrogen
from fluent_cfd.results import digest


_OBJECTIVES = {"hot.duty_w": "W", INLET_PRESSURE_POWER: INLET_PRESSURE_POWER_UNIT}
_COLUMNS = ["hot.inlet_velocity_m_s", "cold.inlet_velocity_m_s"]
_PARTS = ("inside", "outside", "indeterminate")
_SCHEMA = "pche-morris-trajectory-validation/v1"
_FILES = {"trajectory-validation.json", "report.html"}
_RUN = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}")
_SCOPE = [
    "Supplementary internal CFD check with entire trajectories held out. Folds share most training points.",
    "Training support is evaluated separately for each fold. Convex-hull and box flags are descriptive.",
    "The GP intervals are pointwise and conditional on the fixed model. Observed hit rates do not calibrate predictive coverage.",
    "This analysis leaves the primary holdout, candidate set, CFD acceptance and solver authorization unchanged.",
]


def _require(test, message):
    if not test:
        raise ValueError(message)


def _archive_hash(path):
    return digest(_checked_path(path))


def _read_json(path, *, max_bytes=8 * 1024 * 1024):
    path = _checked_path(path)
    with path.open("rb") as file:
        raw = file.read(max_bytes + 1)
    _require(len(raw) <= max_bytes, f"Input too large: {path.name}")
    return _strict_load(raw), sha256(raw).hexdigest()


def _closed_batch(ledger_path, plan_hash, entries):
    """Check closed ledger metadata before decoding any native solution archives."""
    with closing(sqlite3.connect(ledger_path.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        identity = connection.execute("SELECT singleton, plan_sha256 FROM identity").fetchall()
        _require([tuple(record) for record in identity] == [(1, plan_hash)], "Batch plan hash differs from its ledger")
        ledger = Ledger(connection)
        events, latest = ledger.events(), {}
        for row in ledger.attempts():
            _require(row["status"] != "running", "A running or unclosed batch cannot be evaluated")
            latest[row["case_id"]] = row
        _require(events and events[-1]["kind"] == "passed" and latest.keys() == {row["id"] for row in entries}
                 and all(row["status"] == "passed" for row in latest.values()),
                 "Require all 30 rows passed and a terminal passed batch event")
    return latest


def _reconstruct(design, plan):
    _require(plan.get("schema") == "fluent-auto-cfd/batch-v1", "Expected a sealed V221 batch plan")
    base = CaseConfig.model_validate(plan["base"])
    validate_nitrogen(base)
    _require(plan["mesh"]["sha256"] == base.mesh.sha256 and plan["solver"]["version"] == "V221",
             "Batch base, mesh or solver mode differs")
    params = _parameters(plan["parameters"])
    _require([parameter.field for parameter in params] == _COLUMNS,
             "Expected the two frozen hot and cold inlet velocity columns in order")
    if design.get("schema") == "fluent-auto-cfd/scn2-design-basis-v1":
        _require(design["base_case_sha256"] == base.sha256 and design["mesh_sha256"] == base.mesh.sha256
                 and design["solver_started"] is False and design["objectives"] == list(_OBJECTIVES)
                 and design["units"] == list(_OBJECTIVES.values()) and design["points"] == 30,
                 "Design basis differs from the sealed case, mesh, objectives or point count")
        morris = morris_design(params, trajectories=design["trajectories"], levels=design["morris_levels"],
                               seed=design["selected_seed"])
        _require(morris["design_sha256"] == design["design_sha256"], "Regenerated seeded Morris digest differs")
        settings = design["holdout"]
    else:
        morris, _ = _checked_design(design)
        settings = {"fraction": .2, "group_separation": .05, "seed": 20261213}
    _require(morris["levels"] == 12 and morris["trajectories"] == 10 and len(morris["points"]) == 30
             and _canonical(morris["parameters"]) == _canonical(plan["parameters"]),
             "Require the frozen 12-level, 10-trajectory Morris design")
    points = [row["parameters"] for row in morris["points"]]
    expected = _entries(expand_cases(base, params, points), points)
    _require(_canonical(plan["cases"]) == _canonical(expected),
             "Batch case identities or actual input row order differ from the frozen trajectories")
    return morris, settings


def _load(batch, design_file):
    batch = _checked_path(batch, directory=True)
    plan_path = batch / "batch.json"
    ledger_path = _checked_path(batch / _DATABASE)
    design, design_hash = _read_json(design_file, max_bytes=1024 * 1024)
    plan, plan_hash = _read_json(plan_path)
    ledger_hash = _archive_hash(ledger_path)
    morris, settings = _reconstruct(design, plan)
    latest = _closed_batch(ledger_path, plan_hash, plan["cases"])
    values = prepare_dataset(batch, objectives=list(_OBJECTIVES), holdout_fraction=settings["fraction"],
                             separation=settings["group_separation"], seed=settings["seed"])
    samples = values["samples"]
    _require(values["schema"] == "fluent-auto-cfd/dataset-v1" and values["plan_sha256"] == plan_hash
             and values["mesh_sha256"] == plan["mesh"]["sha256"] and values["solver_sha256"] == plan["solver"]["sha256"]
             and values["parameters"] == plan["parameters"] and values["input_columns"] == _COLUMNS
             and values["bounds"] == [[item["lower"], item["upper"]] for item in plan["parameters"]]
             and values["objective_units"] == _OBJECTIVES and values["objectives"] == list(_OBJECTIVES)
             and len(samples) == 30 and not values["split"]["excluded"],
             "Accepted dataset differs from the sealed batch and two objectives")
    observations, used = [], set()
    for sample, case, point in zip(samples, plan["cases"], morris["points"], strict=True):
        terminal = latest[case["id"]]["detail"]
        run_id = sample["run_id"]
        _require(type(case["row"]) is int and _canonical([sample[k] for k in ("id", "row", "case_sha256")])
                 == _canonical([case[k] for k in ("id", "row", "case_sha256")])
                 and _canonical(sample["x"]) == _canonical([point["parameters"][name] for name in _COLUMNS])
                 and sample["status"] == "passed" and sample["split"] in ("train", "holdout")
                 and isinstance(run_id, str) and _RUN.fullmatch(run_id) and run_id not in used,
                 "Accepted observations were reordered or lack distinct passed runs")
        manifest_path = batch / "runs" / run_id / "run-manifest.json"
        _require(terminal["run_directory"] == "runs/" + run_id
                 and _sha(terminal["manifest_sha256"], "terminal manifest") == sample["manifest_sha256"]
                 and _archive_hash(manifest_path) == sample["manifest_sha256"]
                 and terminal["native_files"] == sample["native_files"],
                 f"Row {sample['row']} no longer matches its G4 ledger receipt")
        _require(isinstance(sample["y"], list) and len(sample["y"]) == len(_OBJECTIVES)
                 and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in sample["y"]),
                 f"Row {sample['row']} lacks both positive qualified objectives")
        used.add(run_id)
        observations.append({"row": sample["row"], "trajectory": point["trajectory"] + 1, "point": point["point"] + 1,
                             "run_id": run_id, "case_sha256": sample["case_sha256"],
                             "manifest_sha256": sample["manifest_sha256"], "native_files": sample["native_files"],
                             "x": sample["x"], "y": sample["y"], "primary_split": sample["split"]})
    signatures = {"plan_sha256": plan_hash, "ledger_sha256": ledger_hash, "morris_design_sha256": morris["design_sha256"],
                  "design_file_sha256": design_hash, "mesh_sha256": values["mesh_sha256"],
                  "solver_sha256": values["solver_sha256"]}

    def confirm():
        _require(_archive_hash(design_file) == design_hash and _archive_hash(plan_path) == plan_hash
                 and _archive_hash(ledger_path) == ledger_hash
                 and all(_archive_hash(batch / "runs" / row["run_id"] / "run-manifest.json") == row["manifest_sha256"]
                         for row in observations),
                 "Frozen design, plan, ledger or accepted run manifest changed during replay")

    return observations, values, signatures, confirm


def _summary(predictions):
    if not predictions:
        return {"n_test": 0, "mae": None, "rmse": None, "max_abs_error": None,
                "in_interval_count": None, "coverage_95": None}
    errors = [row["absolute_error"] for row in predictions]
    count = len(errors)
    known = all("inside_95" in row for row in predictions)
    hits = sum(row["inside_95"] for row in predictions) if known else None
    return {"n_test": count, "mae": fmean(errors), "rmse": math.hypot(*errors) / math.sqrt(count),
            "max_abs_error": max(errors), "in_interval_count": hits, "coverage_95": hits / count if known else None}


def _predictions(train, test, bounds, column, *, linear):
    train_x, test_x = ([row["x"] for row in subset] for subset in (train, test))
    train_y, test_y = ([row["y"][column] for row in subset] for subset in (train, test))
    checked = holdout_metrics(train_x, train_y, test_x, test_y, bounds)
    estimates = checked["predictions"]
    rows = []
    for i, target in enumerate(test_y):
        mean, lo, hi = (estimates[key][i] for key in ("mean", "lower95", "upper95"))
        error = mean - target
        rows.append({"observed": target, "prediction": mean, "signed_error": error, "absolute_error": abs(error),
                     "lower95": lo, "upper95": hi, "inside_95": lo <= target <= hi})
    if not linear:
        return checked["model"], rows, None
    low, high = np.asarray(bounds).T

    def centered(values):
        scaled = (np.asarray(values) - low) / (high - low)
        return np.column_stack((np.ones(len(scaled)), scaled))

    matrix, query = centered(train_x), centered(test_x)
    coef, _, rank, _ = np.linalg.lstsq(matrix, train_y, rcond=None)
    prediction = query @ coef
    _require(rank == matrix.shape[1] and np.isfinite(prediction).all(), "Linear reference is unresolved")
    for row, value in zip(rows, prediction.tolist(), strict=True):
        error = value - row["observed"]
        row["linear"] = {"observed": row["observed"], "prediction": value, "signed_error": error,
                         "absolute_error": abs(error)}
    return checked["model"], rows, coef.tolist()


def _by_support(points, objective, *, linear):
    data = [point["objectives"][objective] for point in points]
    result = {"overall": _summary(data),
              "by_training_hull": {status: _summary([item for item, pt in zip(data, points, strict=True)
                                                     if pt["support"]["hull"] == status]) for status in _PARTS},
              "by_training_box": {("outside" if outside else "inside"): _summary([
                   item for item, pt in zip(data, points, strict=True) if pt["support"]["outside_box"] is outside])
                   for outside in (False, True)}}
    if linear:
        result["linear_overall"] = _summary([row["linear"] for row in data])
    return result


def validation(observations, metadata, source, *, linear):
    bounds = metadata["bounds"]
    folds = []
    for trajectory in range(1, 11):
        test = [row for row in observations if row["trajectory"] == trajectory]
        train = [row for row in observations if row["trajectory"] != trajectory]
        _require(len(train) == 27 and [row["point"] for row in test] == [1, 2, 3],
                 "Each fold must hold out all and only one ordered three-point trajectory")
        support = joint_support([row["x"] for row in train], [row["x"] for row in test], bounds)
        points = [{**row, "support": {"outside_box": location["outside_box"], "hull": location["hull"],
                                     "normalized_distance": location["distance"],
                                     "nearest_training_row": train[location["nearest_index"]]["row"]},
                   "objectives": {}} for row, location in zip(test, support, strict=True)]
        objectives = {}
        for i, (name, unit) in enumerate(_OBJECTIVES.items()):
            model, checks, coefficients = _predictions(train, test, bounds, i, linear=linear)
            for point, check in zip(points, checks, strict=True):
                point["objectives"][name] = check
            objectives[name] = {"unit": unit, "model": model, **_by_support(points, name, linear=linear)}
            if linear:
                objectives[name]["linear_coefficients"] = coefficients
        folds.append({"trajectory": trajectory, "train_rows": [row["row"] for row in train],
                      "test_rows": [row["row"] for row in test], "n_train": len(train), "n_test": len(test),
                      "objectives": objectives, "points": points})
    all_points = [point for fold in folds for point in fold["points"]]
    _require(sorted(row["row"] for row in all_points) == list(range(1, 31)),
             "Each sealed row must contribute exactly one out-of-fold prediction")
    shared = []
    for fold in folds:
        roles = {point["primary_split"] for point in fold["points"]}
        if roles == {"train", "holdout"}:
            shared.append(fold["trajectory"])
    return {"schema": _SCHEMA, "status": "evaluated", "solver_started": False,
            "primary_assessment_changed": False, "engineering_approval": False, "source": source,
            "method": {"folds": "leave one entire Morris trajectory out", "fold_count": len(folds),
                       "points_per_test_trajectory": 3, "fixed_model": "existing untuned Matérn-5/2 GP",
                       "linear_reference": linear, "n_total": len(all_points),
                       "linear_reference_basis": ["intercept", *_COLUMNS] if linear else None},
            "input_columns": _COLUMNS, "input_bounds": bounds, "objective_units": _OBJECTIVES,
            "primary_split_reference": {"method": "replayed distance-grouped holdout with the frozen design settings",
                                        "distance_threshold": metadata["split"]["separation"],
                                        "group_count": metadata["split"]["group_count"],
                                        "trajectories_spanning_train_and_holdout": shared},
            "out_of_fold": {name: {"unit": unit, **_by_support(all_points, name, linear=linear)}
                            for name, unit in _OBJECTIVES.items()},
            "folds": folds, "limitations": _SCOPE}


def _format(value):
    return "—" if value is None else f"{value:.7g}"


def _table(headers, rows):
    def row(items, tag):
        return "<tr>" + "".join(f"<{tag}>{escape(str(item))}</{tag}>" for item in items) + "</tr>"
    return ("<div class='table'><table><thead>" + row(headers, "th") + "</thead><tbody>"
            + "".join(row(items, "td") for items in rows) + "</tbody></table></div>")


def render(data):
    labels = {"hot.duty_w": "热侧壁热", INLET_PRESSURE_POWER: "双侧静压功率指标"}
    statuses = {"inside": "内（含边界）", "outside": "外", "indeterminate": "未判定"}
    overall, per_fold, per_point = [], [], []

    def metrics(block):
        fraction = block["coverage_95"]
        hits = "—" if fraction is None else f'{block["in_interval_count"]}/{block["n_test"]} ({fraction:.1%})'
        return [block["n_test"], *(_format(block[field]) for field in ("mae", "rmse", "max_abs_error")), hits]

    for name, record in data["out_of_fold"].items():
        label = f"{labels[name]} ({record['unit']})"
        overall.append([label, "全部留一预测", *metrics(record["overall"])])
        for title, field in (("训练凸包", "by_training_hull"), ("训练范围框", "by_training_box")):
            overall += [[label, title + statuses[status], *metrics(values)]
                        for status, values in record[field].items()]
        if "linear_overall" in record:
            overall.append([label, "线性对照", *metrics(record["linear_overall"])])
    for fold in data["folds"]:
        rows = "、".join(map(str, fold["test_rows"]))
        for name, block in fold["objectives"].items():
            per_fold.append([fold["trajectory"], rows, labels[name], block["unit"], *metrics(block["overall"])])
        for point in fold["points"]:
            status = point["support"]
            for name, row in point["objectives"].items():
                per_point.append([fold["trajectory"], point["row"], labels[name], data["objective_units"][name],
                                  statuses[status["hull"]], "外" if status["outside_box"] else "内",
                                  *(_format(row[field]) for field in
                                    ("observed", "prediction", "absolute_error", "lower95", "upper95")),
                                  "是" if row["inside_95"] else "否"])
    stats = ("点数", "MAE", "RMSE", "最大绝对误差", "区间命中")
    split = data["primary_split_reference"]
    shared = "、".join(map(str, split["trajectories_spanning_train_and_holdout"])) or "无"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PCHE Morris 整轨迹验证</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;color:#172936;max-width:1170px;margin:2rem auto;padding:0 1rem}}
.table{{overflow:auto}}table{{border-collapse:collapse;width:100%}}th,td{{white-space:nowrap;padding:.45rem;text-align:left;
border-bottom:1px solid #ced8e1}}th{{background:#e8f1f7}}summary{{cursor:pointer}}code{{overflow-wrap:anywhere}}</style>
<h1>PCHE Morris 整轨迹留一验证</h1>
<p>每折保留同一轨迹的 3 个点，用其余 27 点拟合。30 个工况各产生一次留一预测。
按原距离留出规则复算，距离阈值 {split['distance_threshold']}，共 {split['group_count']} 组。跨训练与留出的轨迹为 {shared}。</p>
<h2>汇总误差</h2>{_table(("目标", "分区／模型", *stats), overall)}
<h2>各折误差</h2>{_table(("留出轨迹", "本折原行号", "目标", "单位", *stats), per_fold)}
<details><summary>查看 30 个点的原生目标与 GP 区间</summary>
{_table(("轨迹", "行号", "目标", "单位", "凸包", "范围框", "CFD", "预测", "绝对差", "下界", "上界", "命中"), per_point)}
</details>
<p>两目标采用现有未调参 Matérn-5/2 GP。训练凸包和范围框各自按本折训练点重算。
95% 区间为固定模型的点态潜在响应区间。各折训练集重叠，区间命中率仅作描述。整轨迹结果提供本批次内部的稳健性检查。</p>
<p>批次计划 SHA-256 <code>{escape(data['source']['plan_sha256'])}</code>。<br>
Morris 设计 SHA-256 <code>{escape(data['source']['morris_design_sha256'])}</code>。</p></html>
"""


def _publish(target, payloads):
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trajectory-", dir=target.parent) as work:
        staging = Path(work) / "results"
        staging.mkdir()
        for name, raw in payloads.items():
            (staging / name).write_bytes(raw)
        staging.rename(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--design", type=Path, required=True, help="PCHE design basis or full frozen Morris design")
    parser.add_argument("--objectives", nargs=2, default=list(_OBJECTIVES))
    parser.add_argument("--linear", action="store_true", help="include training-only affine least-squares reference")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path, help="recompute and verify an existing result directory")
    parser.add_argument("--expected-sha256", help="required external result pin for --check")
    args = parser.parse_args(argv)
    try:
        _require(args.objectives == list(_OBJECTIVES), "Expected hot.duty_w followed by SCN2 inlet pressure power")
        _require((args.check is not None) == (args.expected_sha256 is not None),
                 "Supply --expected-sha256 for --check only")
        target = args.check or args.output.absolute()
        _require(not target.resolve().is_relative_to(args.batch.resolve()) and target.resolve() != args.design.resolve(),
                 "Output must be outside the sealed batch and design file")
        if args.check:
            target = _checked_path(target, directory=True)
            _require({entry.name for entry in target.iterdir()} == _FILES, "Invalid result artifact inventory")
            expected = _sha(args.expected_sha256, "trajectory report")
            _require(_archive_hash(target / "trajectory-validation.json") == expected,
                     "Stored trajectory validation differs from the expected SHA-256")
        else:
            _require(not target.exists() and not target.is_symlink(), "Choose a new output directory")
        observations, data, sources, confirm = _load(args.batch, args.design)
        report = validation(observations, data, sources, linear=args.linear)
        confirm()
        values = {"trajectory-validation.json": (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                                                  + "\n").encode("utf-8"),
                  "report.html": render(report).encode("utf-8")}
        signature = sha256(values["trajectory-validation.json"]).hexdigest()
        if args.check:
            _require(signature == expected and {entry.name for entry in target.iterdir()} == _FILES
                     and all(_checked_path(target / name).read_bytes() == raw for name, raw in values.items()),
                     "Stored trajectory validation differs from independent replay")
        else:
            _publish(target, values)
        print(json.dumps({"status": "verified" if args.check else report["status"],
                          "json": str(target / "trajectory-validation.json"), "sha256": signature,
                          "html": str(target / "report.html"), "folds": 10, "train_per_fold": 27,
                          "test_per_fold": 3, "solver_started": False}, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError, OverflowError, sqlite3.DatabaseError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

