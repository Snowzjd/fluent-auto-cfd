"""Only independently qualified sensible effectiveness may leave the arithmetic layer."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from fluent_cfd import verification as archive_verification
from fluent_cfd.batch import commands as batch_commands, compare as batch_compare, runner
from fluent_cfd.batch.parameters import Parameter
from fluent_cfd.batch.sensitivity import morris_design
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring import conservation, reopen, steady
from fluent_cfd.post import report
from fluent_cfd.post.definitions import engineering_metrics
from fluent_cfd.results import digest, document
from fluent_cfd.verification import Verified
from test_conservation import base


_INPUT = "hot.outlet_gauge_pressure_pa"
_EFFECTS = ("effectiveness", "cold_port_effectiveness")
_OBJECTIVES = tuple(f"exchanger.{metric}" for metric in _EFFECTS)
_PARAMETERS = [Parameter(field=_INPUT, unit="Pa", lower=0, upper=10)]


def _stage(*, pair="pass", hot="pass", cold="pass"):
    return {"passed": True, "balance": {"advective_status": pair, "wall_mismatch_status": {"hot": hot, "cold": cold}}}


@pytest.mark.parametrize(("g3_state", "g4_state", "qualified"), [
    (("pass", "pass"), ("pass", "pass"), True),
    (("fail", "pass"), ("pass", "pass"), False),  # Terminal G3 cannot hide a failed prior window sample.
    (("pass", "unresolved"), ("pass", "pass"), False),
    (("pass", "pass"), ("pass", "fail"), False),
    (("pass", "pass"), ("unresolved", "pass"), False),
    (("fail", "fail"), ("fail", "fail"), False),
])
def test_public_gate_requires_every_g3_window_sample_and_independent_g4(g3_state, g4_state, qualified):
    g3 = {**_stage(cold=g3_state[-1]), "window": [_stage(cold=state) for state in g3_state]}
    g4 = _stage(pair=g4_state[0], cold=g4_state[1])

    assert conservation.sensible_qualified(g3, g4) is qualified


@pytest.mark.parametrize(("g3", "g4"), [
    ({**_stage(), "window": [_stage()]}, {}),
    (_stage(), _stage()),
    ({**_stage(), "window": []}, _stage()),
    ({**_stage(), "window": [_stage()]}, {**_stage(), "passed": 1}),
    ({**_stage(), "window": [_stage()], "passed": False}, _stage()),
])
def test_public_gate_does_not_promote_incomplete_or_unaccepted_evidence(g3, g4):
    assert conservation.sensible_qualified(g3, g4) is False


@pytest.fixture
def make_run(base):
    native, baseline, original = base
    geometry = {
        "inlet_area_m2": {side: getattr(baseline, side).inlet_area_m2 for side in ("hot", "cold")},
        "wall_area_m2": {"hot": .0005026548, "cold": .0006283185},
        "volumes_m3": {"hot": 1.00531e-6, "cold": 2.45e-6, "solid": 5.59472e-7},
        "port_coordinates_m": {side: {"inlet": 0, "outlet": .02} for side in ("hot", "cold")},
    }
    common = {"geometry": geometry, "zones": original["zones"], "owners": original["owners"]}

    def make(root, index=1, *, gauge=0., g3_crosses=False, g4_crosses=False):
        raw = baseline.model_dump(mode="json")
        raw["hot"]["outlet_gauge_pressure_pa"] = gauge
        raw["criteria"].update(advective_check="diagnostic", wall_duty_mismatch=.00265)
        case = CaseConfig.model_validate(raw)
        normal_outlet = native["cold_t_out"]
        displaced_outlet = round(normal_outlet - .0002, 5)
        row = dict(native, hot_p_in=native["hot_p_in"] + gauge, hot_p_out=gauge,
                   cold_t_out=displaced_outlet if g3_crosses else normal_outlet)
        total = case.control.total
        residuals = [{"iteration": i, **dict.fromkeys(case.criteria.residuals.model_dump(), 1e-10)}
                     for i in range(1, total+1)]
        samples = [dict(row, iteration=i) for i in range(case.control.report_every, total+1, case.control.report_every)]
        g3 = steady.evaluate(residuals, samples, case, **common)
        g3["files"] = {"final.cas.h5": "c" * 64, "final.dat.h5": "d" * 64}
        readback = dict(samples[-1], cold_t_out=displaced_outlet if g4_crosses else normal_outlet)
        g4 = reopen.compare(samples[-1], readback, case, **common)
        assert g3["passed"] and g4["passed"]
        assert (g3["balance"]["wall_mismatch_status"]["cold"] == "fail") is g3_crosses
        assert (g4["balance"]["wall_mismatch_status"]["cold"] == "fail") is g4_crosses
        path = root / f"20261212T22350{index}Z-{index:012x}"
        path.mkdir(parents=True)
        manifest = {"run_id": path.name, "status": "passed", "command": "simulate", "mode": "steady",
                    "version": "V221", "outcome": "steady_converged", "iteration": total,
                    "passed_gates": ["G0", "G1", "G2", "G3", "G4"], "case_sha256": case.sha256,
                    "mesh_sha256": case.mesh.sha256, "solver_sha256": "a" * 64, "metrics": g3["metrics"],
                    "evidence": {}}
        document(path / "run-manifest.json", manifest)
        utc = datetime(2026, 12, 12, 22, 35, index, tzinfo=timezone.utc)
        ticks = (int(utc.timestamp()) + 11_644_473_600) * 10_000_000
        return Verified(path, manifest, case, {"cell_count": case.mesh.cell_count}, original["zones"],
                        {"geometry": geometry, "owners": original["owners"]}, residuals, samples, g3, g4,
                        [(10*index+stage+1, ticks+(stage+1)*10_000_000) for stage in range(3)])

    return make


def _arithmetic(run):
    return engineering_metrics(run.case, run.g3["metrics"], run.setup["geometry"])["exchanger"]


def _assert_withheld(exchanger):
    for metric in _EFFECTS:
        assert exchanger[metric] is None
        reason = exchanger["unavailable"][metric]
        assert isinstance(reason, str) and reason.strip()


def _analysis(output):
    return json.loads((output / "analysis.json").read_bytes())


def _install_synthetic_report(monkeypatch, run):
    monkeypatch.setattr(report, "verified_run", lambda folder: run if folder == run.folder else pytest.fail(str(folder)))
    monkeypatch.setattr(report, "native_reports", lambda run: {"passed": True})
    monkeypatch.setattr(report, "outlet_history", lambda run: ("", {"recent_backflow": False, "complete": True}))
    monkeypatch.setattr(report, "diagnose", lambda *a, **k: {})


@pytest.mark.parametrize(("g3_crosses", "g4_crosses"), [(False, True), (True, False)])
def test_either_gate_crossing_diagnostic_threshold_withholds_metrics_in_report_and_comparison(
    tmp_path, make_run, monkeypatch, g3_crosses, g4_crosses
):
    good = make_run(tmp_path, gauge=0.)
    affected = make_run(tmp_path, 2, gauge=1., g3_crosses=g3_crosses, g4_crosses=g4_crosses)
    assert conservation.sensible_passed(affected.g3) is (not g3_crosses)
    assert conservation.sensible_passed(affected.g4) is (not g4_crosses)
    failed = affected.g4 if g4_crosses else affected.g3
    assert failed["balance"]["wall_mismatch"]["cold"] > affected.case.criteria.wall_duty_mismatch
    assert 0 < affected.g4["errors"]["cold_t_out_k"] < affected.g4["absolute_temperature_tolerance_k"]
    raw = _arithmetic(affected)
    assert all(math.isfinite(raw[name]) and raw[name] > 0 for name in _EFFECTS)

    engine = batch_compare.Comparison(_PARAMETERS)
    engine.add(good)
    engine.add(affected)
    table = engine.result()["runs"]
    for metric in _OBJECTIVES:
        anchor = table[0]["metrics"][metric]
        withheld = table[1]["metrics"][metric]
        assert anchor["value"] > 0 and anchor["unavailable_reason"] is None
        assert withheld["value"] is withheld["delta"] is withheld["relative_delta"] is None
        assert withheld["reference_value"] == anchor["value"]
        assert withheld["relative_status"] == "value_unavailable"
        assert withheld["unavailable_reason"]
        reverse = engine.result(reference=1)["runs"][0]["metrics"][metric]
        assert reverse["value"] == anchor["value"] and reverse["reference_value"] is None
        assert reverse["delta"] is reverse["relative_delta"] is None
        assert reverse["reference_unavailable_reason"] == withheld["unavailable_reason"]
    assert table[1]["metrics"]["hot.duty_w"]["value"] > 0

    _install_synthetic_report(monkeypatch, affected)
    out = tmp_path / "synthetic-report"
    receipt = report.generate(affected.folder, out)
    generated = _analysis(out)
    assert receipt["accepted"] and receipt["steady_metrics_available"]
    assert generated["sensible_heat_qualified"] is False and generated["verified_gates"][-1] == "G4"
    _assert_withheld(generated["engineering"]["exchanger"])
    assert generated["engineering"]["hot"]["duty_w"] > 0
    assert "未签发" in (out / "report.html").read_text(encoding="utf-8")
    assert _arithmetic(affected) == raw  # Raw, mathematical values are never changed by a consumer.


def _campaign(folder, make_run, monkeypatch):
    space = morris_design(_PARAMETERS, trajectories=2, levels=4, seed=20)
    plan = {"parameters": space["parameters"]}
    document(folder / "batch.json", plan)
    document(folder / "design.json", space)
    entries, runs = [], {}
    for i, point in enumerate(space["points"], 1):
        run = make_run(folder / "runs", i, gauge=point["parameters"][_INPUT], g4_crosses=i == 2)
        runs[run.folder] = run
        entries.append({
            "id": f"case-{i}", "row": i, "case_sha256": run.case.sha256, "parameters": point["parameters"],
            "status": "passed", "run_directory": run.folder.relative_to(folder).as_posix(), "elapsed_s": 2.,
            "attempts": [{"status": "passed", "detail": {"manifest_sha256": digest(run.folder/"run-manifest.json"),
                                                         "native_files": run.g3["files"]}}],
        })
    audit = {"directory": str(folder), "status": "passed", "cases": entries,
             "plan_sha256": digest(folder / "batch.json"), "solver_sha256": "a" * 64,
             "mesh_sha256": next(iter(runs.values())).case.mesh.sha256}
    monkeypatch.setattr(runner, "inspect_batch", lambda directory: audit)
    monkeypatch.setattr(archive_verification, "verified_run", runs.__getitem__)
    monkeypatch.setattr(batch_compare, "check_outlets", lambda run: {})
    return runs, audit


@pytest.mark.parametrize("objective", _OBJECTIVES)
def test_morris_cannot_read_withheld_effectiveness_even_in_a_closed_accepted_batch(tmp_path, make_run, monkeypatch, objective):
    _campaign(tmp_path, make_run, monkeypatch)
    out = tmp_path.parent / (tmp_path.name + "-sensitivity")
    args = SimpleNamespace(batch_action="sensitivity", directory=tmp_path, output=out,
                           design=tmp_path/"design.json", metric=objective)
    with pytest.raises(ValueError, match="requested response is not defined for every run"):
        batch_commands.invoke(args)
    assert not out.exists()


def test_dataset_rejects_g4_only_failure_as_effectiveness_target_but_keeps_wall_heat(tmp_path, make_run, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from fluent_cfd.optimization import dataset

    runs, audit = _campaign(tmp_path, make_run, monkeypatch)
    monkeypatch.setattr(dataset, "inspect_batch", lambda directory: audit)
    monkeypatch.setattr(dataset, "verified_run", runs.__getitem__)
    monkeypatch.setattr(dataset, "_outlets", lambda run: {})
    for metric in _OBJECTIVES:
        with pytest.raises(ValueError, match="sensible-heat"):
            dataset.prepare_dataset(tmp_path, objectives=[metric])
    retained = dataset.prepare_dataset(tmp_path, objectives=["hot.duty_w"])
    assert retained["samples"][1]["sensible_heat_passed"] is False
    assert retained["samples"][1]["y"][0] > 0
    assert len(retained["split"]["train"]) + len(retained["split"]["holdout"]) == len(runs)


def test_prediction_reconciliation_uses_g4_before_releasing_effectiveness(tmp_path, make_run, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from fluent_cfd.optimization import verification

    actual = make_run(tmp_path, g4_crosses=True)
    case_path = tmp_path / "prediction-case.json"
    document(case_path, actual.case.model_dump(mode="json"))
    batch = tmp_path / "original-batch"
    batch.mkdir()
    issued = datetime(2026, 12, 12, 21, 30, tzinfo=timezone.utc)
    data = {"solver_sha256": actual.manifest["solver_sha256"], "mesh_sha256": actual.case.mesh.sha256,
            "samples": [], "objectives": ["exchanger.effectiveness"]}
    prediction = {"recommendations": [{"case_sha256": actual.case.sha256}]}
    monkeypatch.setattr(verification, "_restore", lambda *args: (data, prediction, issued, True))
    monkeypatch.setattr(verification, "verified_run", lambda path: actual)
    monkeypatch.setattr(verification, "_outlets", lambda run: {})
    with pytest.raises(ValueError, match="Sensible-heat diagnostics do not qualify"):
        verification.reconcile(batch, tmp_path/"study", tmp_path/"pool.json", case_path, actual.folder,
                               study_sha256="1"*64)


@pytest.mark.parametrize(("archive_key", "qualified"), [("DP", True), ("MC", False)])
def test_retained_reports_release_dp_and_withhold_mc_without_altering_archives(tmp_path, archive_key, qualified):
    name = "FLUENT_CFD_" + archive_key + "_RUN"
    folder = os.getenv(name)
    if not folder:
        pytest.skip(f"Set {name} for read-only native evidence replay")
    folder = Path(folder)
    files = [folder/"run-manifest.json", folder/"results/g3.json", folder/"results/g4.json"]
    source = [digest(path) for path in files]
    run = archive_verification.verified_run(folder)
    assert run.g3["passed"] and run.g4["passed"]
    assert conservation.sensible_qualified(run.g3, run.g4) is qualified
    assert all(math.isfinite(_arithmetic(run)[metric]) for metric in _EFFECTS)
    if not qualified:
        assert all(run.g3["balance"]["wall_mismatch_status"][s] == "fail" for s in ("hot", "cold"))
        assert all(run.g4["balance"]["wall_mismatch_status"][s] == "fail" for s in ("hot", "cold"))
    out = tmp_path / archive_key
    result = report.generate(folder, out)
    published = _analysis(out)
    assert result["accepted"] and result["steady_metrics_available"]
    assert published["sensible_heat_qualified"] is qualified
    assert published["engineering"]["hot"]["duty_w"] > 0
    exchanger = published["engineering"]["exchanger"]
    if qualified:
        for metric in _EFFECTS:
            assert exchanger[metric] == pytest.approx(_arithmetic(run)[metric])
            assert metric not in exchanger["unavailable"]
    else:
        _assert_withheld(exchanger)
    assert [digest(path) for path in files] == source
