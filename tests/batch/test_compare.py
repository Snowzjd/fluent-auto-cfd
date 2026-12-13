"""Constructed steady V221 scalar fixtures with known cross-case differences."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from fluent_cfd.batch.compare import compare_runs
from fluent_cfd.batch.parameters import Parameter
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring.reopen import compare as reopen
from fluent_cfd.monitoring.steady import evaluate
from fluent_cfd.verification import Verified
from test_conservation import base


PRESSURE = "hot.outlet_gauge_pressure_pa"


def _with_case(run, section, key, value):
    raw = run.case.model_dump(mode="json")
    raw[section][key] = value
    case = CaseConfig.model_validate(raw)
    manifest = {**run.manifest, "case_sha256": case.sha256, "mesh_sha256": case.mesh.sha256}
    return replace(run, case=case, manifest=manifest)


@pytest.fixture
def sweep(base):
    native, baseline, args = base
    geometry = {"passed": True, "inlet_area_m2": {s: getattr(baseline, s).inlet_area_m2 for s in ("hot", "cold")},
                "wall_area_m2": {"hot": 0.0005026548, "cold": 0.0006283185},
                "volumes_m3": {"hot": 1.00531e-6, "cold": 2.45e-6, "solid": 5.59472e-7},
                "port_coordinates_m": {s: {"inlet": 0, "outlet": 0.02} for s in ("hot", "cold")}}
    runs = []
    for index, gauge in enumerate((0, 1), start=1):
        raw = baseline.model_dump(mode="json")
        raw["hot"]["outlet_gauge_pressure_pa"] = gauge
        case = CaseConfig.model_validate(raw)
        latest = dict(native, hot_p_in=native["hot_p_in"] * index + gauge, hot_p_out=gauge)
        residuals = [{"iteration": i, **dict.fromkeys(case.criteria.residuals.model_dump(), 1e-10)}
                     for i in range(1, 1001)]
        samples = [dict(latest, iteration=i) for i in range(10, 1001, 10)]
        g3 = evaluate(residuals, samples, case, zones=args["zones"], owners=args["owners"], geometry=geometry)
        g3["files"] = {"final.cas.h5": "c" * 64, "final.dat.h5": "d" * 64}
        g4 = reopen(samples[-1], samples[-1], case, zones=args["zones"], owners=args["owners"], geometry=geometry)
        folder = Path(f"20261212T19300{index}Z-{index:012x}")
        manifest = {"run_id": folder.name, "status": "passed", "command": "simulate", "mode": "steady", "version": "V221",
                    "outcome": "steady_converged", "iteration": 1000, "passed_gates": ["G0", "G1", "G2", "G3", "G4"],
                    "case_sha256": case.sha256, "mesh_sha256": case.mesh.sha256, "solver_sha256": "a" * 64,
                    "metrics": g3["metrics"]}
        runs.append(Verified(folder, manifest, case, {"cell_count": case.mesh.cell_count}, args["zones"],
                             {"geometry": geometry, "owners": args["owners"]}, residuals, samples, g3, g4,
                             [(10 * index + step, 1) for step in range(3)]))
    return runs, [Parameter(field=PRESSURE, unit="Pa", lower=0, upper=5)]


def test_comparison_has_traceable_si_metrics_and_signed_deltas(sweep):
    runs, keys = sweep
    report = compare_runs(runs, keys)
    assert report["reference"]["run_id"] == runs[0].folder.name
    assert report["mesh_sha256"] == runs[0].case.mesh.sha256
    assert report["runs"][1]["case_sha256"] == runs[1].case.sha256
    assert report["runs"][1]["inputs"] == {PRESSURE: 1}
    assert report["runs"][1]["native_files"] == runs[1].g3["files"]
    metrics = report["runs"][1]["metrics"]
    assert metrics["hot.dp_pa"]["delta"] == pytest.approx(1.4820805)
    assert metrics["hot.dp_pa"]["relative_delta"] == pytest.approx(1)
    assert metrics["hot.t_out_k"]["unit"] == "K"
    assert metrics["hot.q_wall_w"]["unit"] == "W"
    assert metrics["hot.q_wall_w"]["value"] < 0
    assert metrics["hot.h_effective_w_m2_k"]["value"] > 0
    assert metrics["hot.nu_effective"]["value"] > 0
    assert metrics["hot.darcy_apparent"]["relative_delta"] == pytest.approx(1)
    assert metrics["balance.mass_error.hot"]["relative_status"] == "zero_reference"
    assert metrics["balance.mass_error.hot"]["relative_delta"] is None
    assert metrics["balance.residual_w.global"]["unit"] == "W"
    assert metrics["balance.energy_error.global"]["unit"] == "1"
    reverse = compare_runs(runs, keys, reference=1)
    assert reverse["runs"][0]["metrics"]["hot.dp_pa"]["relative_delta"] == pytest.approx(-.5)
    json.dumps(report, allow_nan=False)


def test_missing_characteristic_scale_keeps_unavailable_metrics_labeled(sweep):
    runs, keys = sweep
    runs = [_with_case(run, "hot", "hydraulic_diameter_m", None) for run in runs]
    result = compare_runs(runs, keys)["runs"][1]["metrics"]
    for field in ("hot.darcy_apparent", "hot.nu_effective"):
        assert result[field]["value"] is result[field]["delta"] is result[field]["relative_delta"] is None
        assert result[field]["relative_status"] == "reference_unavailable"
        assert result[field]["reference_unavailable_reason"] == "missing_hydraulic_diameter"


@pytest.mark.parametrize(("change", "error"), [
    ("mesh", "mesh differs"), ("mesh_observed", "mesh differs"), ("solver", "solver.*differs"),
    ("measured_area", "measured geometry differs"), ("criteria", "outside declared parameters"),
    ("initial_temperature", "outside declared parameters"), ("backflow", "outside declared parameters"),
    ("failed_g3", "complete steady"), ("failed_g4", "complete steady"),
    ("bad_g4_check", "complete steady"), ("missing_report", "complete steady"),
    ("duplicate_middle_step", "complete steady"), ("transient", "steady SI"),
    ("temperature_dependent", "temperature-dependent"), ("dictionary", "Verified"),
])
def test_heterogeneous_or_incomplete_runs_are_rejected(sweep, change, error):
    runs, keys = sweep
    before, after = runs
    if change == "mesh":
        after = _with_case(after, "mesh", "sha256", "b" * 64)
    elif change == "mesh_observed":
        after = replace(after, mesh={"cell_count": after.case.mesh.cell_count + 1})
    elif change == "solver":
        after = replace(after, manifest={**after.manifest, "solver_sha256": "b" * 64})
    elif change == "measured_area":
        setup = deepcopy(after.setup)
        setup["geometry"]["inlet_area_m2"]["hot"] *= 2
        after = replace(after, setup=setup)
    elif change == "criteria":
        after = _with_case(after, "criteria", "mass_imbalance", .02)
    elif change == "initial_temperature":
        after = _with_case(after, "hot", "initial_temperature_k", 311)
    elif change == "backflow":
        after = _with_case(after, "hot", "backflow_temperature_k", 311)
    elif change == "failed_g3":
        after = replace(after, g3={**after.g3, "passed": False})
    elif change == "failed_g4":
        after = replace(after, g4={**after.g4, "passed": False})
    elif change == "bad_g4_check":
        after = replace(after, g4={**after.g4, "checks": {**after.g4["checks"], "iteration": False}})
    elif change == "missing_report":
        after = replace(after, samples=after.samples[:-1])
    elif change == "duplicate_middle_step":
        rows = list(after.samples)
        rows[10] = rows[11]
        after = replace(after, samples=rows)
    elif change == "transient":
        raw = after.case.model_dump(mode="json")
        raw["control"] = {"mode": "transient", "scheme": "first-order-implicit", "time_step_s": .001,
                          "steps": 100, "inner_iterations": 20}
        after = replace(after, case=CaseConfig.model_validate(raw))
    elif change == "temperature_dependent":
        raw = after.case.model_dump(mode="json")
        raw["materials"]["fluid"]["density_kg_m3"] = {"temperature_k": [290, 320], "values": [999, 996]}
        after = replace(after, case=CaseConfig.model_validate(raw))
    else:
        after = {"manifest": after.manifest}
    with pytest.raises(ValueError, match=error):
        compare_runs([before, after], keys)


def test_comparison_revalidates_parameter_units_and_ranges(sweep):
    runs, keys = sweep
    with pytest.raises(ValueError, match="outside"):
        compare_runs(runs, [Parameter(field=PRESSURE, unit="Pa", lower=0, upper=.75)])
    with pytest.raises(ValueError, match="SI unit"):
        compare_runs(runs, [keys[0].model_copy(update={"unit": "kPa"})])
    with pytest.raises(ValueError, match="Reference index"):
        compare_runs(runs, keys, reference=True)
    with pytest.raises(ValueError, match="distinct run identities"):
        compare_runs([runs[0], runs[0]], keys)


def test_distinct_names_do_not_make_reused_processes_independent(sweep):
    runs, parameters = sweep
    prior = runs[0].identities[-1]
    changed = replace(runs[1],identities=[prior,*runs[1].identities[1:]])
    with pytest.raises(ValueError,match="native process identity"):
        compare_runs([runs[0],changed],parameters)


@pytest.mark.parametrize("side, sign", [("hot", -1), ("cold", 1)])
def test_small_reopen_change_cannot_release_an_undefined_coefficient(sweep, side, sign):
    """Synthetic sign crossing inside the 0.01 K native tolerance, not an observed solver run."""
    runs, keys = sweep
    original = runs[0]
    last = original.samples[-1]
    mid = (last[side+"_t_in"] + last[side+"_t_out"]) / 2
    name = side+"_t_wall"
    samples = [{**row, name: mid + sign*.004} for row in original.samples]
    args = dict(zones=original.zones, owners=original.setup["owners"], geometry=original.setup["geometry"])
    g3 = evaluate(original.residuals, samples, original.case, **args)
    g3["files"] = original.g3["files"]
    g4 = reopen(samples[-1], {**samples[-1], name: mid - sign*.004}, original.case, **args)
    assert g3["passed"] and g4["passed"] and g4["errors"][name+"_k"] < .01
    record = {**original.manifest, "metrics": g3["metrics"]}
    runs[0] = replace(original, samples=samples, g3=g3, g4=g4, manifest=record)
    result = compare_runs(runs, keys)
    for metric in (side+".h_effective_w_m2_k", side+".nu_effective"):
        value = result["runs"][0]["metrics"][metric]
        assert value["value"] is None and value["unavailable_reason"].startswith("reopen_")
        assert result["runs"][1]["metrics"][metric]["relative_status"] == "reference_unavailable"
    assert result["runs"][0]["metrics"][side+".duty_w"]["value"] > 0
    assert result["runs"][0]["metrics"]["exchanger.effectiveness"]["value"] > 0
