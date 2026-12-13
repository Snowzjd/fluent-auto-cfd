from copy import deepcopy
from math import sqrt

import pytest

from fluent_cfd.optimization.report import render_study


_COL = "hot.inlet_velocity_m_s"
_PRESSURE = "hot.dp_pa"
_DUTY = "hot.duty_w"
_Z95 = 1.959963984540054


def _prediction(mean, deviation):
    return {
        "mean": mean, "std": deviation, "lower95": mean - _Z95 * deviation, "upper95": mean + _Z95 * deviation,
    }


@pytest.fixture
def study():
    rows = []
    for number, group, part, x, y in (
        (1, 0, "train", .10, [2., 3.]),
        (2, 0, "train", .18, [1., 2.]),
        (3, 1, "holdout", .80, [3., 5.]),
        (4, 1, "holdout", .81, [4., 4.]),
        (5, None, "excluded", .50, None),
    ):
        rows.append({
            "id": f"case-{number:04d}-{number:012x}", "row": number, "split": part, "group": group, "y": y, "x": [x],
            "run_id": f"20261212T2010{number:02d}Z-{number:012x}", "case_sha256": f"{number:064x}",
            "manifest_sha256": f"{number + 9:064x}", "status": "failed" if y is None else "passed",
            "sensible_heat_passed": y is not None and number != 2, "failed_stage": "G3" if y is None else None,
            **({"native_files": {"final.cas.h5": "a" * 64, "final.dat.h5": "b" * 64}} if y is not None else {}),
        })
    dataset = {
        "schema": "fluent-auto-cfd/dataset-v1", "units": "SI", "purpose": "regression",
        "plan_sha256": "c" * 64, "mesh_sha256": "d" * 64, "solver_sha256": "e" * 64,
        "samples": rows, "objectives": [_PRESSURE, _DUTY], "objective_units": {_PRESSURE: "Pa", _DUTY: "W"},
        "input_columns": [_COL], "bounds": [[0.01, 1.01]],
        "parameters": [{"field": _COL, "unit": "m/s", "lower": 0.01, "upper": 1.01}],
        "split": {
            "train": [0, 1], "holdout": [2, 3], "excluded": [4], "group_count": 2,
            "separation": .15, "min_cross_distance": .62, "holdout_fraction": .4, "actual_holdout_fraction": .5, "seed": 7,
        },
        "limitations": ["A synthetic fixture only"],
    }
    models = {}
    for j, (key, means, cover) in enumerate(((_PRESSURE, [3.25, 3.5], .5), (_DUTY, [4.75, 4.1], 1.0))):
        predictions = [
            {"row": row["row"], "run_id": row["run_id"], "observed": row["y"][j], **_prediction(mean, .2),
             "outside_training_box": True}
            for row, mean in zip(rows[2:4], means)
        ]
        errors = [abs(row["observed"] - row["mean"]) for row in predictions]
        models[key] = {
            "n_train": 2, "n_test": 2, "unit": dataset["objective_units"][key], "holdout": predictions,
            "mae": sum(errors) / 2, "rmse": sqrt(sum(value**2 for value in errors) / 2),
            "max_abs_error": max(errors), "coverage_95": cover, "n_outside_training_box": 2,
        }
    assessment = {
        "schema": "fluent-auto-cfd/assessment-v1", "plan_sha256": dataset["plan_sha256"],
        "approved_for_design": False, "n_excluded": 1, "models": models,
    }
    candidate = {"index": 0, "case_sha256": "f" * 64, "x": [.55], "inputs": {_COL: .55}, "score": 2.,
                 "predicted_only": True, "outside_training_box": False}
    first, second = _prediction(1.5, .2), _prediction(4., .4)
    candidate.update({key: [first[key], second[key]] for key in first})
    recommendations = {
        "schema": "fluent-auto-cfd/recommendations-v1", "execution_authorized": False,
        **{key: dataset[key] for key in ("plan_sha256", "mesh_sha256", "solver_sha256", "objectives", "objective_units")},
        "observed_rows": [1, 2, 3, 4], "observed_pareto_rows": [2, 1, 3], "pareto_indices": [1, 0, 2],
        "reference": [6., 0.], "directions": ["min", "max"], "hypervolume": 20., "predicted_hypervolume": 22.,
        "method": "greedy-posterior-mean-HVI-2D", "stop_reason": "budget_filled",
        "pool_sha256": "7" * 64, "pool_size": 1, "eligible_count": 1, "observed_feasible_count": 0,
        "infeasible_count": 0, "budget": 1, "recommendations": [candidate],
    }
    return dataset, assessment, recommendations


def test_renders_true_front_and_forecasts_with_clear_units(study):
    original = deepcopy(study)
    html = render_study(*study)
    assert study == original
    assert "真实 CFD Pareto 与超体积" in html and "20 Pa × W" in html and "22 Pa × W" in html
    assert "RMSE" in html and "实际 CFD (Pa)" in html and "留出预测 (Pa)" in html
    assert "95% 模型区间" in html and "没有排名意义" in html
    assert "区间包含 1 / 2" in html and "区间包含 2 / 2" in html
    assert "失败阶段：G3" in html and "显热诊断未通过" in html
    assert study[0]["samples"][0]["case_sha256"] in html and "运行清单 SHA-256" in html
    assert 'href="#sample-3"' in html
    assert '<script' not in html and "http:" not in html and "https:" not in html


def test_supports_no_recommendations_and_one_objective(study):
    dataset, assessment, recommendations = study
    assert "Pareto 前沿与超体积未定义" in render_study(dataset, assessment)
    dataset["objectives"] = [_PRESSURE]
    dataset["objective_units"].pop(_DUTY)
    assessment["models"].pop(_DUTY)
    for row in dataset["samples"]:
        if row["y"] is not None:
            row["y"] = row["y"][:1]
    html = render_study(dataset, assessment)
    assert "未提供候选推荐文件" in html and "双目标观测" not in html
    assert html.count("留出预测 (Pa)") == 1
    recommendations.update(
        objectives=[_PRESSURE], objective_units={_PRESSURE: "Pa"}, directions=["min"], direction="min",
        best=1.0, method="marginal-EI",
    )
    for field in ("reference", "hypervolume", "predicted_hypervolume", "pareto_indices", "observed_pareto_rows"):
        del recommendations[field]
    for field in ("mean", "std", "lower95", "upper95"):
        row = recommendations["recommendations"][0]
        row[field] = row[field][0]
    single = render_study(dataset, assessment, recommendations)
    assert "单目标边际 EI · 最小化热侧静压降" in single and "获取分值 (Pa)" in single
    assert "没有排名意义" in single and "真实 CFD Pareto 与超体积" not in single


def test_accepts_no_eligible_candidates(study):
    dataset, assessment, recommendations = study
    recommendations.update(recommendations=[], eligible_count=0, infeasible_count=1,
                           predicted_hypervolume=20, stop_reason="no_eligible_candidates")
    html = render_study(dataset, assessment, recommendations)
    assert "无入选预测候选" in html and "观测超体积" in html
    assert "没有排名意义" not in html


@pytest.mark.parametrize(("change", "error"), [
    ("cross_group", "crosses train"),
    ("holdout_observed", "observation differs"),
    ("interval", "Inconsistent symmetric"),
    ("rmse", "Inconsistent RMSE"),
    ("wrong_case", "Duplicate sample"),
    ("front", "Pareto"),
    ("hypervolume", "predicted hypervolume"),
    ("candidate_measured", "predicted only"),
    ("nonfinite", "Out of range float values"),
])
def test_inconsistent_or_nonfinite_artifacts_are_rejected(study, change, error):
    dataset, assessment, recommendations = study
    if change == "cross_group":
        dataset["samples"][2]["group"] = 0
    elif change == "holdout_observed":
        assessment["models"][_PRESSURE]["holdout"][0]["observed"] = 3.1
    elif change == "interval":
        assessment["models"][_PRESSURE]["holdout"][0]["lower95"] = 3.2
    elif change == "rmse":
        assessment["models"][_PRESSURE]["rmse"] = .2
    elif change == "wrong_case":
        dataset["samples"][0]["case_sha256"] = dataset["samples"][1]["case_sha256"]
    elif change == "front":
        recommendations["observed_pareto_rows"] = [1, 2, 4]
    elif change == "hypervolume":
        recommendations["predicted_hypervolume"] = 21.
    elif change == "candidate_measured":
        recommendations["recommendations"][0]["predicted_only"] = False
    else:
        assessment["models"][_PRESSURE]["max_abs_error"] = float("inf")
    with pytest.raises(ValueError, match=error):
        render_study(dataset, assessment, recommendations)


def test_private_paths_and_html_in_unrendered_notes_are_not_embedded(study):
    dataset, assessment, recommendations = study
    payload = '<img src="https://invalid.example/remote" onerror="stolen()">'
    dataset["samples"][-1]["failed_stage"] = payload
    dataset["samples"][0]["local_directory"] = r"C:\Users\Analyst\private"
    dataset["limitations"].append(payload)
    html = render_study(dataset, assessment, recommendations)
    assert "invalid.example" not in html and "stolen" not in html and "private" not in html
    assert "失败阶段：未记录" in html
