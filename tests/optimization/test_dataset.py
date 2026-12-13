"""Constructed receipt boundaries and opt-in, read-only native batch replay."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring.reopen import compare as reopen
from fluent_cfd.monitoring.steady import evaluate
from fluent_cfd.optimization import dataset, holdout_metrics
from fluent_cfd.verification import Verified
from test_conservation import base


_INPUT = "hot.outlet_gauge_pressure_pa"
_TARGETS = ["hot.duty_w", "hot.dp_pa"]


def _log(run, warning_at=None):
    lines = ["> /solve/iterate 1000"]
    for i in range(1, 1001):
        if i == warning_at:
            lines.append("Reversed flow on 2 faces (0.5% area) of pressure-outlet 7.")
        lines.append(f"{i} 1 2 3 4 5 0:00:00")
    raw = "\n".join(lines).encode()
    (run.folder / "solve/fluent.trn").write_bytes(raw)
    run.manifest["evidence"]["solve/fluent.trn"] = sha256(raw).hexdigest()


@pytest.fixture
def campaign(base, tmp_path, monkeypatch):
    # Only the I/O boundary is mocked. Use the real G3/G4 arithmetic,
    # engineering comparison and terminal backflow parser on constructed data.
    native, baseline, args = base
    geometry = {"inlet_area_m2": {s: getattr(baseline, s).inlet_area_m2 for s in ("hot", "cold")},
                "wall_area_m2": {"hot": .0005026548, "cold": .0006283185},
                "volumes_m3": {"hot": 1.00531e-6, "cold": 2.45e-6, "solid": 5.59472e-7},
                "port_coordinates_m": {s: {"inlet": 0, "outlet": .02} for s in ("hot", "cold")}}
    plan = json.dumps({"parameters": [{"field": _INPUT, "unit": "Pa", "lower": 0, "upper": 10}]}).encode()
    (tmp_path / "batch.json").write_bytes(plan)
    audit = {"directory": str(tmp_path), "cases": [], "status": "failed",
             "mesh_sha256": baseline.mesh.sha256, "solver_sha256": "a"*64,
             "plan_sha256": sha256(plan).hexdigest()}
    runs = {}
    for i, gauge in enumerate([0, .4, .8, 5., 6., 9., 9.2], 1):
        raw = baseline.model_dump(mode="json")
        raw["hot"]["outlet_gauge_pressure_pa"] = gauge
        case = CaseConfig.model_validate(raw)
        state = "failed" if i == 5 else "passed"
        detail = {}
        entry = {"id": f"case-{i}", "row": i, "parameters": {_INPUT: gauge}, "case_sha256": case.sha256,
                 "status": state, "attempts": [{"status": state, "detail": detail}], "run_directory": None}
        audit["cases"].append(entry)
        if state == "failed":
            detail["failed_stage"] = "G3"
            continue
        path = tmp_path / "runs" / f"20261212T21300{i}Z-{i:012x}"
        (path / "solve").mkdir(parents=True)
        entry["run_directory"] = path.relative_to(tmp_path).as_posix()
        sample = dict(native, hot_p_in=gauge + i, hot_p_out=gauge)
        residuals = [{"iteration": j, **dict.fromkeys(case.criteria.residuals.model_dump(), 1e-10)}
                     for j in range(1, 1001)]
        samples = [dict(sample, iteration=j) for j in range(10, 1001, 10)]
        common = dict(zones=args["zones"], owners=args["owners"], geometry=geometry)
        g3 = evaluate(residuals, samples, case, **common)
        g4 = reopen(samples[-1], samples[-1], case, **common)
        g3["files"] = {"final.cas.h5": "c"*64, "final.dat.h5": str(i)*64}
        manifest = {"run_id": path.name, "status": "passed", "command": "simulate", "mode": "steady",
                    "version": "V221", "outcome": "steady_converged", "iteration": 1000,
                    "passed_gates": ["G0", "G1", "G2", "G3", "G4"], "case_sha256": case.sha256,
                    "mesh_sha256": case.mesh.sha256, "solver_sha256": "a"*64, "metrics": g3["metrics"],
                    "evidence": {}}
        run = Verified(path, manifest, case, {"cell_count": case.mesh.cell_count}, args["zones"],
                       {"geometry": geometry, "owners": args["owners"]}, residuals, samples, g3, g4,
                       [(10*i + step, 1) for step in range(3)])
        _log(run)
        raw_manifest = json.dumps(manifest).encode()
        (path / "run-manifest.json").write_bytes(raw_manifest)
        detail.update(manifest_sha256=sha256(raw_manifest).hexdigest(), native_files=g3["files"])
        runs[path] = run
    monkeypatch.setattr(dataset, "inspect_batch", lambda folder: audit)
    monkeypatch.setattr(dataset, "verified_run", runs.__getitem__)
    return tmp_path, audit, runs


def test_frozen_si_targets_failed_label_and_transitive_group_split(campaign):
    folder, audit, _ = campaign
    data = dataset.prepare_dataset(folder, objectives=_TARGETS)
    assert data == dataset.prepare_dataset(folder, objectives=_TARGETS)
    assert data["plan_sha256"] == audit["plan_sha256"]
    assert data["bounds"] == [[0, 10]] and data["input_columns"] == [_INPUT]
    assert data["objective_units"] == {"hot.duty_w": "W", "hot.dp_pa": "Pa"}
    rows, split = data["samples"], data["split"]
    assert rows[0]["group"] == rows[1]["group"] == rows[2]["group"]
    assert split["group_count"] == 3 and split["excluded"] == [4]
    assert split["holdout"] == [3] and split["train"] == [0, 1, 2, 5, 6]
    assert split["actual_holdout_fraction"] == pytest.approx(1/6)
    assert split["min_cross_distance"] == pytest.approx(.4)
    assert rows[4]["failed_stage"] == "G3" and rows[4]["y"] is None and rows[4]["group"] is None
    assert rows[2]["y"] == pytest.approx([8.8623471, 3.0])
    assert all(r["status"] == "passed" for r in rows if r["split"] != "excluded")
    assert str(folder) not in json.dumps(data, allow_nan=False)
    with pytest.raises(ValueError, match="leakage-free"):
        dataset.prepare_dataset(folder, objectives=_TARGETS, separation=.42)


def test_diagnostic_wall_heat_never_a_sensible_efficiency_target(campaign):
    folder, _, runs = campaign
    balance = next(iter(runs.values())).g3["balance"]
    balance["wall_mismatch_status"]["cold"] = "fail"
    result = dataset.prepare_dataset(folder, objectives=_TARGETS)
    assert result["samples"][0]["sensible_heat_passed"] is False
    assert any("efficiency" in message for message in result["limitations"])
    with pytest.raises(ValueError, match="sensible-heat"):
        dataset.prepare_dataset(folder, objectives=["exchanger.effectiveness"])


def test_four_by_five_grouping_is_seeded_unit_invariant_and_target_blind():
    def partition(seed, scale, offset):
        rows = [{"status": "passed", "x": [scale*(i + 1), 100 + 3*j], "y": [i + j + offset]}
                for i in range(4) for j in range(5)]
        return dataset._split(rows, [[scale, 4*scale], [100, 112]], .2, .05, seed)
    split = partition(0, 1, 0)
    assert split == partition(0, 1000, -500)
    assert split["holdout"] != partition(1, 1, 0)["holdout"]
    assert len(split["train"]) == 16 and len(split["holdout"]) == 4
    assert split["group_count"] == 20 and split["min_cross_distance"] >= .25
    assert sorted(split["train"] + split["holdout"]) == list(range(20))


def test_startup_backflow_is_disclosed_terminal_backflow_rejected(campaign):
    folder, _, runs = campaign
    run = next(iter(runs.values()))
    _log(run, 4)
    data = dataset.prepare_dataset(folder, objectives=["hot.dp_pa"])
    assert data["samples"][0]["outlet_warning_history"] == {"7": "startup_only"}
    _log(run, 997)
    with pytest.raises(ValueError, match="backflow"):
        dataset.prepare_dataset(folder, objectives=_TARGETS)


@pytest.mark.parametrize("edit,match", [
    ("plan", "unbound"), ("receipt", "unbound"), ("log", "unbound"), ("pending", "completed"),
    ("mesh", "mesh differs"), ("g4", "complete steady"), ("inputs", "audited input"),
    ("unknown", "unknown or undefined"), ("gate", "sealed batch"),
])
def test_fail_closed_on_evidence_changes(campaign, edit, match):
    folder, audit, runs = campaign
    path, run = next(iter(runs.items()))
    objectives = _TARGETS
    if edit == "plan":
        (folder / "batch.json").write_bytes(b"{}")
    elif edit == "receipt":
        (path / "run-manifest.json").write_bytes(b"{}")
    elif edit == "log":
        (path / "solve/fluent.trn").write_bytes(b"")
    elif edit == "pending":
        audit["cases"][1]["status"] = "pending"
    elif edit == "mesh":
        runs[path] = replace(run, mesh={"cell_count": 1})
    elif edit == "g4":
        run.g4["passed"] = False
    elif edit == "inputs":
        audit["cases"][0]["parameters"][_INPUT] = 2.
    elif edit == "unknown":
        objectives = ["hot.undefined"]
    elif edit == "gate":
        audit["solver_sha256"] = "b"*64
    with pytest.raises(ValueError, match=match):
        dataset.prepare_dataset(folder, objectives=objectives)


@pytest.mark.parametrize("kwargs", [
    {"objectives": []}, {"objectives": ["a", "a"]}, {"objectives": "hot.dp_pa"},
    {"seed": True}, {"separation": 0}, {"holdout_fraction": 1}, {"holdout_fraction": float("nan")},
])
def test_bad_requests_rejected_before_replay(kwargs, tmp_path):
    with pytest.raises(ValueError):
        dataset.prepare_dataset(tmp_path, **{"objectives": _TARGETS, **kwargs})


def test_retained_regression_batch():
    if not os.getenv("FLUENT_CFD_BATCH"):
        pytest.skip("FLUENT_CFD_BATCH not provided for local replay")
    data = dataset.prepare_dataset(Path(os.environ["FLUENT_CFD_BATCH"]), objectives=_TARGETS)
    rows, split = data["samples"], data["split"]
    assert len(rows) == 20 and not split["excluded"]
    assert split["min_cross_distance"] > split["separation"]
    train, test = ([rows[i] for i in split[name]] for name in ("train", "holdout"))
    assert not {r["group"] for r in train}.intersection(r["group"] for r in test)
    for j in range(2):
        metrics = holdout_metrics([r["x"] for r in train], [r["y"][j] for r in train],
                                  [r["x"] for r in test], [r["y"][j] for r in test], data["bounds"])
        assert metrics["n_train"] + metrics["n_test"] == 20
    json.dumps(data, allow_nan=False)


def test_prior_sensible_uncertainty_excludes_efficiency_even_if_last_step_good(campaign):
    folder, _, runs = campaign
    first = next(iter(runs.values()))
    first.g3["window"][0]["balance"]["advective_status"] = "unresolved"
    assert first.g3["balance"]["advective_status"] == "pass"
    assert not dataset.prepare_dataset(folder,objectives=_TARGETS)["samples"][0]["sensible_heat_passed"]
    with pytest.raises(ValueError,match="sensible-heat"):
        dataset.prepare_dataset(folder,objectives=["exchanger.effectiveness"])
