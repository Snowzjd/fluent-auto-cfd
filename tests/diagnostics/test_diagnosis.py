"""Constructed Fluent-style histories covering diagnostics, not G3 acceptance."""

import json

import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring.diagnosis import backflow_summary, diagnose


_HEADER = "  iter  continuity  x-velocity  y-velocity  z-velocity      energy     time/iter"


def _line(iteration):
    return f"{iteration:6}  5.0302e-01  4.1337e-02  2.9552e-02  2.9912e-02  3.7464e-06  0:03:41  97"


def _case(*, transient=False):
    data = upgrade_v1().model_dump(mode="json")
    data["control"] = (
        {"mode": "transient", "scheme": "first-order-implicit", "steps": 12, "inner_iterations": 2,
         "time_step_s": 0.001}
        if transient else {"mode": "steady", "first_order_iterations": 0, "second_order_iterations": 12,
                           "report_every": 1}
    )
    data["criteria"].update(residual_window=6, stability_samples=6)
    return CaseConfig.model_validate(data)


def _residual(iteration, *, step=None):
    row = dict.fromkeys(("continuity", "x_velocity", "y_velocity", "z_velocity", "energy"), 1e-9)
    row["iteration"] = iteration
    if step is not None:
        row["step"] = step
    return row


def _sample(iteration, *, step=None):
    row = {"iteration": iteration, "solid_t_bulk": 303.15}
    for side, tin, tout, heat in (("hot", 313.15, 311.0, -10.0), ("cold", 293.15, 295.0, 10.0)):
        row.update({f"{side}_t_in": tin, f"{side}_t_out": tout, f"{side}_p_in": 10.0,
                    f"{side}_p_out": 0.0, f"{side}_m_in": 0.002, f"{side}_m_out": -0.002,
                    f"{side}_q_wall": heat})
    if step is not None:
        row.update(step=step, time_s=0.001 * step, dt_s=0.001)
    return row


def _by_code(result):
    return {finding["code"]: finding for finding in result["findings"]}


def test_backflow_matches_next_residual_and_counts_consecutive_iteration_numbers():
    transcript = ["> /solve/iterate 20", _HEADER]
    for step in range(1, 21):
        if step in (2, 3):
            transcript.append(" Reversed flow on 67 faces (11.2% area) of pressure-outlet 16.")
        if step >= 10:
            transcript.append(f" Reversed flow on {step} faces (2.5% area) of pressure-outlet 14.")
        transcript.append(_line(step))
    out = backflow_summary("\r\n".join(transcript))
    outlet16, outlet14 = out["outlets"]["16"], out["outlets"]["14"]
    assert out["latest_completed_step"] == 20
    assert outlet16["status"] == "startup_only"
    assert outlet16["step_range"] == [2, 3]
    assert outlet16["maximum"]["faces"] == 67
    assert outlet16["recent_ten"]["steps_with_backflow"] == 0
    assert outlet14["status"] == "persistent"
    assert outlet14["last"]["iteration"] == 20
    assert outlet14["recent_ten"]["steps_with_backflow"] == 10
    assert outlet14["recent_ten"]["max_area_percent"] == 2.5


def test_transient_warnings_count_once_per_outer_step_and_keep_interrupted_warnings_unassigned():
    transcript = []
    for step in range(1, 4):
        transcript.extend(["> /solve/dual-time-iterate 1 2", _HEADER,
                           "Reversed flow on 5 faces (0.0% area) of pressure-outlet 14.", _line(2 * step - 1),
                           "Reversed flow on 9 faces (1.0% area) of pressure-outlet 14.", _line(2 * step)])
        if step != 3:
            transcript.append(f"Flow time = {0.001 * step}s, time step = {step}")
    summary = backflow_summary("\n".join(transcript))
    report = summary["outlets"]["14"]
    assert summary["mode"] == "transient" and summary["latest_completed_step"] == 2
    assert summary["latest_iteration"] == 6
    assert report["last"]["iteration"] == 6 and report["last"]["step"] is None
    assert report["time_range_s"] == [0.001, 0.002]
    assert report["recent_ten"]["steps_with_backflow"] == 2
    assert report["unassigned_warning_count"] == 2 and report["status"] == "insufficient_history"


def test_incomplete_and_zero_area_backflow_lines_preserve_evidence():
    text = "\n".join(["> /solve/iterate 2", _HEADER, _line(1),
                      "Reversed flow on 1 face (0.0% area) of pressure-outlet 7.", _line(2),
                      "Reversed flow on 27 faces (30% area) of pressure-outlet 7.",
                      "Reversed flow on 3 faces (0.2% area) of pressure-outlet"])
    summary = backflow_summary(text)
    report = summary["outlets"]["7"]
    assert summary["latest_completed_step"] == 2 and summary["malformed_warning_lines"] == 1
    assert report["recent_ten"]["steps_with_backflow"] == 1
    assert report["max_area_percent"] == 30 and report["last"]["iteration"] is None


def test_short_startup_run_does_not_establish_persistent_backflow():
    transcript = ["> /solve/iterate 10", _HEADER]
    for step in range(1, 11):
        transcript += ["Reversed flow on 67 faces (4.0% area) of pressure-outlet 16.", _line(step)]
    result = backflow_summary("\n".join(transcript))["outlets"]["16"]
    assert result["status"] == "insufficient_history"
    assert result["recent_ten"]["steps_with_backflow"] == 10


def test_full_stable_history_does_not_report_g3_acceptance():
    result = diagnose([_residual(i) for i in range(1, 13)], [_sample(i) for i in range(1, 13)], _case(),
                      verdict={"passed": False})
    assert result["findings"] == []
    assert result["summary"]["status"] == "no_anomaly_observed"
    assert result["summary"]["g3_passed"] is False
    assert "passed" not in result


def test_residual_divergence_and_stagnation_carry_configured_thresholds():
    residuals = [_residual(i) for i in range(1, 13)]
    for index, row in enumerate(residuals[-6:]):
        row["continuity"] = [1e-4, 2e-4, 1e-3, 2e-3, 0.025, 0.04][index]
        row["x_velocity"] = 0.01
    case = _case()
    findings = _by_code(diagnose(residuals, [_sample(i) for i in range(1, 13)], case))
    assert findings["divergence"]["evidence"]["fields"]["continuity"]["limit"] == case.criteria.residuals.continuity
    assert findings["residual_stagnation"]["evidence"]["fields"]["x_velocity"]["min"] == 0.01


def test_steady_drift_and_oscillation_with_low_residuals():
    samples = [_sample(i) for i in range(1, 13)]
    for index, sample in enumerate(samples[-6:]):
        sample["hot_t_out"] += index * 0.03
        sample["cold_t_out"] += (-1) ** index * 0.1
    findings = _by_code(diagnose([_residual(i) for i in range(1, 13)], samples, _case()))
    assert "hot_t_out" in findings["low_residual_drift"]["evidence"]["fields"]
    assert findings["monitor_oscillation"]["evidence"]["fields"]["cold_t_out"]["direction_changes"] >= 3


def test_transient_repeated_inner_spikes_and_periodic_monitors_are_not_divergence():
    residuals, samples = [], []
    for step in range(1, 13):
        raised = _residual(2 * step - 1, step=step)
        raised["continuity"] = 0.1 * step
        residuals.extend([raised, _residual(2 * step, step=step)])
        sample = _sample(2 * step, step=step)
        sample["hot_t_out"] += 0.04 * step
        sample["cold_t_out"] += (-1) ** step * 0.2
        samples.append(sample)
    result = diagnose(residuals, samples, _case(transient=True))
    findings = _by_code(result)
    assert "transient_oscillation" in findings and findings["transient_oscillation"]["severity"] == "info"
    assert not {"divergence", "low_residual_drift", "monitor_drift", "incomplete_steps"} & findings.keys()


def test_transient_clock_and_sample_iteration_mismatch_is_incomplete():
    residuals = [_residual(step, step=step) for step in range(1, 13)]
    samples = [_sample(step, step=step) for step in range(1, 13)]
    samples[9].update(dt_s=0.01, iteration=9)
    findings = _by_code(diagnose(residuals, samples, _case(transient=True)))
    evidence = findings["incomplete_steps"]["evidence"]
    assert evidence["transient_clock_errors"] == evidence["transient_pairing_errors"] == 1


def test_partial_nonphysical_records_and_native_error_cannot_be_construed_as_pass():
    residuals, samples = [_residual(1), _residual(3)], [_sample(1)]
    residuals[1]["energy"] = float("nan")
    samples[0]["hot_t_out"] = -1
    samples[0]["cold_p_out"] = -102000
    text = "Error: Floating point exception\nCalculation interrupted.\n temperature limited to 1.000000e+00"
    result = diagnose(residuals, samples, _case(), transcript=text)
    findings = _by_code(result)
    assert {"nonphysical_residual", "nonphysical_monitor", "incomplete_steps", "native_solver_failure",
            "native_interruption", "native_temperature_clipping", "insufficient_diagnostics"} <= findings.keys()
    assert result["summary"]["status"] == "insufficient_data"
    assert result["summary"]["g3_passed"] is None
    assert findings["incomplete_steps"]["evidence"]["unexpected_residual_indices"] == 1
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("rows", [[], [{"iteration": 1}]])
def test_missing_inputs_remain_unresolved(rows):
    result = diagnose(rows, rows, _case())
    assert result["summary"]["status"] == "insufficient_data"
    assert {"incomplete_steps", "insufficient_diagnostics"} <= _by_code(result).keys()
