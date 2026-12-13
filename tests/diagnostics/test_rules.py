from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.diagnostics.rules import audit_run
from fluent_cfd.monitoring.outlet_history import outlet_history
from fluent_cfd.verification import Verified, verified_run


def _by_code(result):
    return {rule["code"]: rule for rule in result["rules"]}


@pytest.fixture
def steady(tmp_path):
    case = upgrade_v1()
    metrics = {"hot_t_wall_k": 305, "cold_t_wall_k": 304, "hot_t_in_k": 313.15, "hot_t_out_k": 311,
               "cold_t_in_k": 293.15, "cold_t_out_k": 295, "hot_duty_w": 9, "cold_duty_w": 9,
               "hot_m_in_kg_s": .002, "hot_m_out_kg_s": -.002, "cold_m_in_kg_s": .006, "cold_m_out_kg_s": -.006}
    balance = {"passed": True, "mass_error": {"hot": 0, "cold": 0},
               "energy_error": dict.fromkeys(("hot", "cold", "solid", "global"), 1e-6),
               "wall_mismatch": {"hot": .005, "cold": .005}}
    g3 = {"passed": True, "status": "steady_converged", "metrics": metrics, "balance": balance}
    g4 = {"passed": True, "readback": {"pressure_scheme": "Second Order", "momentum_energy_scheme": "Second Order Upwind",
                                       "models": {"Time": "Steady"}}}
    setup = {"geometry": {"inlet_area_m2": {"hot": 5e-5, "cold": 1.2e-4},
                          "port_coordinates_m": {side: {"inlet": 0, "outlet": .02} for side in ("hot", "cold")}}}
    manifest = {"case_sha256": case.sha256, "mesh_sha256": case.mesh.sha256, "evidence": {}}
    return Verified(tmp_path, manifest, case, {}, {}, setup, [], [], g3, g4, [])


def test_rules_expose_applicability_evidence_and_preserve_original_acceptance(steady):
    result = audit_run(steady)
    rules = _by_code(result)
    assert result["accepted"] == {"g3": True, "g4": True, "g3_outcome": "steady_converged"}
    assert result["mode"] == "steady"
    assert rules["wall_temperature_envelope"]["status"] == "clear"
    assert rules["wall_temperature_envelope"]["trigger"]["range_k"] == [293.15, 313.15]
    assert rules["low_order_numerics"]["trigger"]["warmup_iterations"] == 100
    assert rules["low_order_numerics"]["status"] == "clear"
    assert rules["pressure_outlet_backflow_area"]["status"] == "insufficient_evidence"
    assert all({"trigger", "applicability", "basis", "evidence", "suggestion"} <= rule.keys() for rule in rules.values())
    assert steady.g3["passed"] is True and steady.g4["passed"] is True
    json.dumps(result, allow_nan=False)


def test_screens_detect_wrong_wall_temperature_wrong_flow_and_balance(steady):
    metrics = {**steady.g3["metrics"], "hot_t_wall_k": 330, "cold_t_wall_k": float("nan"),
               "hot_m_out_kg_s": .003, "hot_t_out_k": 315, "hot_duty_w": -1}
    balance = {**steady.g3["balance"], "energy_error": {"hot": .05}, "passed": False}
    run = replace(steady, g3={**steady.g3, "metrics": metrics, "balance": balance},
                  g4={**steady.g4, "readback": {"pressure_scheme": "Standard", "momentum_energy_scheme": "First Order Upwind",
                                               "models": {"Time": "Steady"}}})
    result = audit_run(run)
    rules = _by_code(result)
    assert {"wall_temperature_envelope", "net_flow_direction", "steady_heat_direction", "mass_energy_balance",
            "low_order_numerics"} <= set(result["triggered"])
    assert rules["wall_temperature_envelope"]["trigger"]["wall_mean_k"]["cold"] is None
    assert rules["mass_energy_balance"]["severity"] == "error"
    assert "energy.hot" in rules["mass_energy_balance"]["trigger"]["exceeded"]
    json.dumps(result, allow_nan=False)


def test_transient_uses_cumulative_storage_and_does_not_infer_steady_heat_direction(steady):
    raw = steady.case.model_dump(mode="json")
    raw["control"] = {"mode": "transient", "scheme": "first-order-implicit", "steps": 2,
                      "inner_iterations": 20, "time_step_s": .001}
    case = CaseConfig.model_validate(raw)
    cumulative = {domain: {"energy_error": .02 if domain == "solid" else 0,
                           "residual_j": 1e-4, "passed": domain != "solid"}
                  for domain in ("hot", "cold", "solid", "global")}
    g3 = {**steady.g3, "status": "physical_time_completed", "cumulative": cumulative}
    readback = {**steady.g4["readback"], "models": {"Time": "Unsteady, 1st-Order Implicit"}}
    run = replace(steady, case=case, manifest={**steady.manifest, "case_sha256": case.sha256},
                  g3=g3, g4={**steady.g4, "readback": readback})
    rules = _by_code(audit_run(run))
    assert rules["steady_heat_direction"]["status"] == "not_applicable"
    assert rules["short_channel_context"]["status"] == "not_applicable"
    assert rules["low_order_numerics"]["trigger"]["flagged"] == ["first_order_time"]
    assert "cumulative_energy.solid" in rules["mass_energy_balance"]["trigger"]["exceeded"]


def test_backflow_requires_bound_native_hash_and_reports_area_not_mass(steady):
    path = steady.folder / "solve/fluent.trn"
    path.parent.mkdir()
    raw = (b"> /solve/iterate 2\nReversed flow on 10 faces (4.3% area) of pressure-outlet 12.\n"
           b"  1  1.0  1.0  1.0  1.0  1.0  0:00:01  1\n"
           b"  2  1.0  1.0  1.0  1.0  1.0  0:00:00  0\n")
    path.write_bytes(raw)
    run = replace(steady, manifest={**steady.manifest, "evidence": {"solve/fluent.trn": hashlib.sha256(raw).hexdigest()}})
    rule = _by_code(audit_run(run))["pressure_outlet_backflow_area"]
    assert rule["status"] == "triggered" and rule["trigger"]["measurement"] == "% area"
    assert rule["trigger"]["trace"]["outlets"]["12"]["max_area_percent"] == 4.3
    path.write_bytes(raw + b"changed since verification")
    assert _by_code(audit_run(run))["pressure_outlet_backflow_area"]["status"] == "insufficient_evidence"


def test_missing_native_iteration_rows_do_not_clear_backflow(steady):
    path = steady.folder / "solve/fluent.trn"
    path.parent.mkdir()
    raw = b"> /solve/iterate 1000\n"
    path.write_bytes(raw)
    run = replace(steady, g3={**steady.g3, "iteration": 1000},
                  manifest={**steady.manifest, "evidence": {"solve/fluent.trn": hashlib.sha256(raw).hexdigest()}})
    assert _by_code(audit_run(run))["pressure_outlet_backflow_area"]["status"] == "insufficient_evidence"


@pytest.mark.parametrize("suffix,complete", [([2, 3, 4], True), ([1, 2, 3, 4], False), ([2, 4], False)])
def test_steady_segment_coverage_accepts_only_the_checkpoint_boundary_repeat(steady, suffix, complete):
    control = steady.case.control.model_copy(update={"first_order_iterations": 0, "second_order_iterations": 4,
                                                     "report_every": 1, "checkpoint_every": 2})
    case = steady.case.model_copy(update={"control": control})
    registry = {}
    for stage, iterations in (("segment-00000002", [1, 2]), ("solve", suffix)):
        path = steady.folder / stage / "fluent.trn"
        path.parent.mkdir()
        raw = ("> /solve/iterate 2\n" + "".join(f"{i} 1.0 1.0 1.0 1.0 1.0 0:00:00 0\n"
                                                 for i in iterations)).encode()
        path.write_bytes(raw)
        registry[f"{stage}/fluent.trn"] = hashlib.sha256(raw).hexdigest()
    run = replace(steady, case=case, g3={**steady.g3, "iteration": 4},
                  manifest={**steady.manifest, "case_sha256": case.sha256, "evidence": registry})
    _, history = outlet_history(run)
    assert history["complete"] is complete
    assert history["recent_backflow"] is (False if complete else None)
    assert _by_code(audit_run(run))["pressure_outlet_backflow_area"]["status"] == (
        "clear" if complete else "insufficient_evidence")


@pytest.mark.parametrize("variable", ["FLUENT_CFD_DP_RUN", "FLUENT_CFD_MC_RUN"])
def test_real_v221_physics_rule_replay(variable):
    source = os.getenv(variable)
    if not source:
        pytest.skip(f"Set {variable} to an accepted local v2 run")
    run = verified_run(Path(source))
    rules = _by_code(audit_run(run))
    for code in ("wall_temperature_envelope", "net_flow_direction", "mass_energy_balance", "steady_heat_direction"):
        assert rules[code]["status"] == "clear"
    assert rules["pressure_outlet_backflow_area"]["evidence"][-1]["matches_recorded_hash"]
    if variable.endswith("MC_RUN"):
        assert rules["missing_hydraulic_diameter"]["trigger"]["missing"] == ["hot", "cold"]
        short = rules["short_channel_context"]
        assert short["status"] == "triggered"
        assert short["trigger"]["sides"]["hot"]["l_over_sqrt_area"] == pytest.approx(.2)
        assert short["trigger"]["sides"]["hot"]["wall_vs_advective_mismatch"] > .06
    else:
        assert rules["short_channel_context"]["status"] == "clear"


def test_real_resume_replays_checkpoint_owner_and_child_suffix():
    source = os.getenv("FLUENT_CFD_RESUMED_RUN")
    if not source:
        pytest.skip("Set FLUENT_CFD_RESUMED_RUN to an accepted local resumed run")
    run = verified_run(Path(source))
    _, history = outlet_history(run)
    evidence = history["evidence"]
    assert history["complete"] and evidence[0]["first_step"] == 1
    assert evidence[-1]["run_id"] == run.folder.name and evidence[-1]["last_step"] == run.g3["iteration"]
    assert run.manifest["resumed_from"]["run_id"] in {part["run_id"] for part in evidence[:-1]}
    assert all(part["matches_recorded_hash"] for part in evidence)
