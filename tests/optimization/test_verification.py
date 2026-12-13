"""Candidate verification uses the frozen forecast and original native process identities."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
pytest.importorskip("numpy")
pytest.importorskip("scipy")

from fluent_cfd.batch import ledger
from fluent_cfd.config.loader import load_config
from fluent_cfd.results import digest, document
from fluent_cfd.optimization import verification as cv


EXAMPLE = Path(__file__).resolve().parents[2] / "examples/double_pipe_cht.yaml"


def _windows_ticks(hour, minute=0, second=0):
    when = datetime(2026, 12, 13, hour, minute, second, tzinfo=timezone.utc)
    # Independent converter. These fixture dates have whole Unix seconds.
    return (int(when.timestamp()) + 11_644_473_600) * 10_000_000


def _stages(hour, pid):
    first = _windows_ticks(hour)
    return [(pid+i, first+(i+1)*10_000_000+1) for i in range(3)]


def test_prediction_kept_separate_from_measurement():
    key = "hot.duty_w"
    data = {"objectives": [key], "objective_units": {key: "W"}}
    pred = {"mean": 5., "lower95": 3.8, "upper95": 5.5}
    result = cv._compare_objectives(data, pred, {key: {"unit": "W", "value": 4.}})[key]
    assert result["prediction"] == 5 and result["cfd"] == 4 and result["relative_error"] == .25
    assert result["in_model_interval"]
    assert cv._compare_objectives(data, pred, {key: {"unit": "W", "value": 0.}})[key]["relative_error"] is None
    for unit, actual in [("W", None), ("W", float("nan")), ("Pa", 4.)]:
        with pytest.raises(ValueError):
            cv._compare_objectives(data, pred, {key: {"unit": unit, "value": actual}})


@pytest.fixture
def case(tmp_path, monkeypatch):
    base = load_config(EXAMPLE)
    folder = tmp_path / "original"
    folder.mkdir()
    document(folder / "batch.json", {"base": base.model_dump(mode="json")})
    plan_hash = digest(folder / "batch.json")
    history = iter(["2026-12-13T15:00:00.000+00:00", "2026-12-13T16:00:00.000+00:00",
                    "2026-12-13T16:01:00.000+00:00", "2026-12-13T17:00:00.000+00:00",
                    "2026-12-13T17:01:00.000+00:00", "2026-12-13T17:01:01.000+00:00"])
    with monkeypatch.context() as scope:
        scope.setattr(ledger, "now", lambda: next(history))
        with ledger.open_ledger(folder, plan_hash, create=True) as store:
            store.event("created", case_count=2)
            for label in ("train", "holdout"):
                attempt = store.start(label, 1)
                store.finish(attempt, "passed", 60.0, {})
            store.event("passed", new_attempts=2)

    out = tmp_path / "forecast"
    out.mkdir()
    archive = tmp_path / "20261213T200000Z-000000000000"
    archive.mkdir()
    pool = tmp_path / "candidates.json"
    parameters = [{"field": "hot.inlet_velocity_m_s", "unit": "m/s", "lower": .02, "upper": .08}]
    document(pool, {"parameters": parameters, "rows": [{"hot.inlet_velocity_m_s": .05}], "feasible": [True]})
    data = {
        "plan_sha256": plan_hash, "mesh_sha256": base.mesh.sha256, "solver_sha256": "0" * 64,
        "objectives": ["hot.dp_pa", "hot.duty_w"], "objective_units": {"hot.dp_pa": "Pa", "hot.duty_w": "W"},
        "parameters": parameters, "samples": [], "limitations": [],
        "split": {"holdout_fraction": .2, "separation": .05, "seed": 0},
    }
    native = {}
    for label, hour, tag in (("train", 16, "1"), ("holdout", 17, "5")):
        prior = folder / "runs" / f"20261213T{hour}0000Z-{tag*12}"
        prior.mkdir(parents=True)
        source = prior / "run-manifest.json"
        document(source, {"run_id": prior.name, "case_sha256": tag * 64})
        data["samples"].append({"split": label, "run_id": prior.name, "case_sha256": tag * 64,
                                "manifest_sha256": digest(source)})
        native[prior] = SimpleNamespace(case=SimpleNamespace(sha256=tag * 64), identities=_stages(hour, hour * 10))
    forecast = {"budget": 1, "directions": ["min", "max"], "reference": [3, 1],
                "pool_sha256": digest(pool), "recommendations": [
                    {"case_sha256": base.sha256, "inputs": {"hot.inlet_velocity_m_s": .05}, "mean": [1.5, 9.],
                     "lower95": [1., 8.], "upper95": [2., 10.]}]}
    for name, obj in (("dataset", data), ("assessment", {}), ("recommendations", forecast)):
        document(out / (name + ".json"), obj)
    files = {path.name: digest(path) for path in out.glob("*.json")}
    document(out / "study.json", {"files": files, "schema": "fluent-auto-cfd/study-v1", "plan_sha256": plan_hash,
                                 "execution_authorized": False, "solver_started": False,
                                 "recorded_utc": "2026-12-13T18:00:00+00:00"})
    balance = {"advective_status": "pass", "wall_mismatch_status": {"hot": "pass", "cold": "pass"}}
    run = SimpleNamespace(case=base, manifest={"solver_sha256": "0"*64, "passed_gates": ["G0", "G1", "G2", "G3", "G4"]},
                          identities=_stages(20, 200),
                          g3={"files": {}, "passed": True, "balance": balance, "window": [{"balance": balance}]},
                          g4={"passed": True, "balance": {**balance, "wall_mismatch_status": {"hot": "pass", "cold": "pass"}}})
    native[archive] = run
    monkeypatch.setattr(cv, "prepare_dataset", lambda *a, **k: data)
    monkeypatch.setattr(cv, "_assessment", lambda *a: {})
    monkeypatch.setattr(cv, "_predict", lambda *a, **k: forecast)
    monkeypatch.setattr(cv, "verified_run", native.__getitem__)
    monkeypatch.setattr(cv, "_outlets", lambda r: None)
    monkeypatch.setattr(cv, "compare_runs", lambda *a: {
        "runs": [{}, {"inputs": {"hot.inlet_velocity_m_s": .05},
                      "metrics": {"hot.dp_pa": {"unit": "Pa", "value": 1.4},
                                  "hot.duty_w": {"unit": "W", "value": 8.7}}}]
    })
    return data, forecast, run, dict(batch=folder, study=out, candidates=pool, reference_case=EXAMPLE,
                                     actual=archive, study_sha256=digest(out / "study.json"))


def test_same_case_independent_observation_only(case):
    _, _, _, args = case
    result = cv.reconcile(**args)
    assert not result["engineering_approval"] and not result["solver_started"] and result["purpose"] == "regression"
    assert result["sensible_heat_passed"] is True
    assert result["objectives"]["hot.duty_w"]["cfd"] == 8.7
    assert result["allocated_utc"] == "2026-12-13T20:00:00+00:00"
    assert result["started_utc"] == "2026-12-13T20:00:01.0000001+00:00"
    assert result["native_process_creation_utc"][-1] == "2026-12-13T20:00:03.0000001+00:00"


def test_reopen_sensible_mismatch_keeps_only_native_wall_and_pressure(case):
    _, _, run, args = case
    run.g4["balance"]["wall_mismatch_status"]["hot"] = "fail"
    result = cv.reconcile(**args)
    assert result["sensible_heat_passed"] is False
    assert set(result["objectives"]) == {"hot.dp_pa", "hot.duty_w"}
    assert not result["engineering_approval"]


@pytest.mark.parametrize("failure", ["manifest", "model", "tamper", "source", "solver", "checkpoint", "early", "duplicate"])
def test_reject_forecast_and_archive_substitution(case, failure, monkeypatch):
    data, forecast, run, args = case
    if failure == "manifest":
        args["study_sha256"] = "0" * 64
    elif failure == "model":
        forecast["recommendations"][0]["mean"][0] += 1
    elif failure == "tamper":
        (args["study"] / "assessment.json").write_text("{} ")
    elif failure == "source":
        args["actual"] = args["batch"]
    elif failure == "solver":
        run.manifest["solver_sha256"] = "1" * 64
    elif failure == "checkpoint":
        run.manifest["resumed_from"] = {"completed": 20}
    elif failure == "early":
        original = cv._restore
        monkeypatch.setattr(cv, "_restore", lambda *a: (*original(*a)[:2], datetime(2027, 1, 1, tzinfo=timezone.utc), True))
    else:
        original = cv._restore
        def duplicate(*a):
            d, r, t, coarse = original(*a)
            d["samples"][0]["case_sha256"] = run.case.sha256
            return d, r, t, coarse
        monkeypatch.setattr(cv, "_restore", duplicate)
    with pytest.raises(ValueError):
        cv.reconcile(**args)


def test_duplicate_fields_rejected():
    with pytest.raises(ValueError):
        cv._strict_load(b'{"x":1,"x":2}')


def _prior(case, partition):
    data, _, _, args = case
    sample = next(row for row in data["samples"] if row["split"] == partition)
    return cv.verified_run(args["batch"] / "runs" / sample["run_id"])


def test_verification_checks_all_holdout_processes(case):
    _, _, run, args = case
    _prior(case, "holdout").identities = run.identities
    with pytest.raises(ValueError, match="Repeated native process identity"):
        cv.reconcile(**args)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda r: setattr(r, "identities", _stages(17, 200)), "after recording the forecast"),
    (lambda r: setattr(r, "identities", _stages(19, 200)), "precedes the candidate run ID allocation"),
    (lambda r: r.identities.reverse(), "increase strictly"),
    (lambda r: r.identities.__setitem__(1, (201, r.identities[0][1])), "increase strictly"),
    (lambda r: r.identities.__setitem__(0, (True, r.identities[0][1])), "positive PID"),
    (lambda r: r.identities.__setitem__(0, (200, 0)), "valid Windows FILETIME"),
    (lambda r: r.identities.__setitem__(0, (200, 2**64)), "valid Windows FILETIME"),
    (lambda r: r.identities.pop(), "setup, solve and reopen"),
])
def test_future_directory_cannot_substitute_for_native_chronology(case, edit, message):
    _, _, run, args = case
    edit(run)
    with pytest.raises(ValueError, match=message):
        cv.reconcile(**args)


@pytest.mark.parametrize("partition", ["train", "holdout"])
def test_all_fitted_and_heldout_processes_must_predate_forecast(case, partition):
    _, _, _, args = case
    prior = _prior(case, partition)
    prior.identities[-1] = (prior.identities[-1][0], _windows_ticks(18) + 1)
    with pytest.raises(ValueError, match="Every training and holdout process must precede"):
        cv.reconcile(**args)


def test_filetime_full_resolution_with_second_precision_forecast():
    issued = datetime(2026, 12, 13, 18, tzinfo=timezone.utc)
    second = _windows_ticks(18, 0, 1)
    run_id = "20261213T180001Z-000000000000"
    identities = [(1, second), (2, second + 1), (3, second + 2)]
    _, observed = cv._candidate_times(run_id, identities, issued, whole_seconds=True)
    assert observed == [second, second + 1, second + 2]
    with pytest.raises(ValueError, match="after recording the forecast"):
        cv._candidate_times("20261213T180000Z-000000000000", identities, issued, whole_seconds=True)
