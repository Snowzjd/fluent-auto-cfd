"""Compare independently verified steady cases on a common SI and solver basis."""

from __future__ import annotations

from copy import deepcopy
import json
import math
import re

from ..config.models import SIDES
from ..config.physics_rules import validate_v221
from ..monitoring.conservation import _rounding
from ..monitoring.quantities import _number
from ..monitoring.steady import _series
from ..physics.nitrogen import is_nitrogen, validate_nitrogen
from ..post.definitions import released_metrics
from ..post.native_reports import _ZERO
from ..verification import Verified
from ..monitoring.outlet_history import outlet_history
from .parameters import MAX_CASES, Parameter, _parameters, _rows


_SIDE_UNITS = {
    "dp_pa": "Pa", "t_in_k": "K", "t_out_k": "K", "t_wall_k": "K", "t_reference_k": "K",
    "wall_driving_difference_k": "K", "q_wall_w": "W", "q_ports_w": "W", "duty_w": "W", "q_adv_w": "W",
    "m_in_kg_s": "kg/s", "m_out_kg_s": "kg/s", "velocity_m_s": "m/s", "re": "1", "pr": "1",
    "h_effective_w_m2_k": "W/(m^2 K)", "nu_effective": "1", "darcy_apparent": "1",
}
_EXCHANGER_UNITS = {"lmtd_k": "K", "ua_w_k": "W/K", "effectiveness": "1", "cold_port_effectiveness": "1",
                    "wall_imbalance": "1", "advective_imbalance": "1"}
_BALANCE_UNITS = {"mass_error": "1", "energy_error": "1", "residual_w": "W", "wall_mismatch": "1"}

INLET_PRESSURE_POWER = "exchanger.inlet_pressure_power_uw"
INLET_PRESSURE_POWER_UNIT = "uW"
INLET_PRESSURE_POWER_DEFINITION = (
    "SCN2 steady inlet-volume static pressure power in uW = 1e6 * sum(dp_i * m_in_i / rho_5MPa(T_in_i)). "
    "Each m_in/rho agrees with u_in times the native inlet area within the configured mass tolerance. "
    "The rounded inlet mass-flow lower bound must exceed the native near-zero tolerance of 1e-12 kg/s."
)
INLET_PRESSURE_POWER_SCOPE = (
    "SCN2 inlet-volume static pressure power is a screening proxy based on the two static pressure drops. "
    "Electrical pump demand, total-pressure loss, entropy production, and compressible pressure work require separate evaluations."
)


def check_outlets(run):
    _, history = outlet_history(run)
    if not history["complete"] or history["recent_backflow"] is not False or run.case.control.mode != "steady":
        raise ValueError(f"{run.folder.name}: recent outlet backflow or incomplete / unbound backflow evidence")
    return {outlet: row["status"] for outlet, row in history["trace"]["outlets"].items()}


def _assert_steady(run: Verified) -> None:
    if not isinstance(run, Verified):
        raise ValueError("A comparison requires Verified runs from native evidence replay")
    case, record = run.case, run.manifest
    if case.control.mode != "steady" or case.units != "SI":
        raise ValueError("A comparison requires steady SI cases")
    validate_v221(case)
    expected = case.control.total
    balance = run.g3.get("balance", {})
    solver = record.get("solver_sha256")
    passed_checks = all(isinstance(report.get("checks"), dict) and report["checks"]
                        and all(value is True for value in report["checks"].values()) for report in (run.g3, run.g4))
    if (record.get("status") != "passed" or record.get("command") != "simulate"
            or record.get("passed_gates") != ["G0", "G1", "G2", "G3", "G4"]
            or record.get("version") != "V221" or record.get("mode") != "steady"
            or record.get("outcome") != "steady_converged" or record.get("run_id") != run.folder.name
            or run.g3.get("status") != "steady_converged" or run.g3.get("passed") is not True
            or run.g4.get("passed") is not True or balance.get("passed") is not True
            or run.g4.get("balance", {}).get("passed") is not True or expected != run.g3.get("iteration")
            or expected != record.get("iteration") or expected != run.g4.get("sample", {}).get("iteration")
            or record.get("metrics") != run.g3.get("metrics") or not passed_checks
            or not _series(run.residuals, expected, 1)
            or not _series(run.samples, expected // case.control.report_every, case.control.report_every)
            or len(run.identities) < 3 or len(set(run.identities)) != len(run.identities)):
        raise ValueError(f"{run.folder.name}: complete steady V221 G4 acceptance is required")
    if (record.get("case_sha256") != case.sha256 or record.get("mesh_sha256") != case.mesh.sha256
            or not isinstance(solver, str) or not re.fullmatch(r"[0-9a-f]{64}", solver)):
        raise ValueError(f"{run.folder.name}: invalid case, mesh or solver identity")


def _fixed_configuration(run: Verified, parameters: list[Parameter]) -> str:
    config = run.case.model_dump(mode="json")
    for parameter in parameters:
        side, field = parameter.field.split(".")
        del config[side][field]
    return json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _input_row(run: Verified, parameters: list[Parameter]) -> dict:
    result = {}
    for parameter in parameters:
        side, field = parameter.field.split(".")
        result[parameter.field] = getattr(getattr(run.case, side), field)
    return result


def _measured_geometry(run: Verified) -> dict:
    geometry = run.setup["geometry"]
    return {name: geometry[name] for name in ("inlet_area_m2", "wall_area_m2", "volumes_m3", "port_coordinates_m")}


def _inlet_pressure_power_uw(run: Verified) -> float:
    """Use independently replayed native port scalars for qualified SCN2 only."""
    case = run.case
    if not is_nitrogen(case):
        raise ValueError("Inlet pressure power requires the qualified SCN2 source")
    validate_nitrogen(case)
    accepted_geometry = run.setup["geometry"]
    if accepted_geometry.get("passed") is not True:
        raise ValueError("Inlet pressure power requires accepted native inlet areas")

    def from_report(report):
        if report.get("passed") is not True:
            raise ValueError("Inlet pressure power requires accepted G3 and G4")
        metrics = report["metrics"]
        contributions = []
        for side in SIDES:
            boundary = getattr(case, side)
            mass = _number(metrics, f"{side}_m_in_kg_s")
            if mass - _rounding(mass) <= _ZERO["kg/s"]:
                raise ValueError(f"{side}: inlet mass flow is at or below the resolved native flow floor")
            dp = _number(metrics, f"{side}_dp_pa")
            if dp <= 0:
                raise ValueError(f"{side}: inlet pressure power requires a positive static pressure drop")
            temperature = _number(metrics, f"{side}_t_in_k")
            if not math.isclose(temperature, boundary.inlet_temperature_k, rel_tol=0.0, abs_tol=1e-5):
                raise ValueError(f"{side}: inlet temperature differs from the prescribed state")
            density = _number(case.materials.fluid.at(temperature), "density_kg_m3")
            area = _number(accepted_geometry["inlet_area_m2"], side)
            if min(density, area) <= 0:
                raise ValueError(f"{side}: positive inlet density and measured inlet area are required")
            measured_volume = mass / density
            configured_volume = boundary.inlet_velocity_m_s * area
            if (not all(math.isfinite(value) and value > 0 for value in (measured_volume, configured_volume))
                    or not math.isclose(measured_volume, configured_volume, rel_tol=case.criteria.mass_imbalance)):
                raise ValueError(f"{side}: inlet volume flow disagrees with prescribed velocity and measured area")
            power = dp * measured_volume
            if not math.isfinite(power) or power <= 0:
                raise ValueError(f"{side}: invalid inlet-volume static pressure power")
            contributions.append(power)
        try:
            result = 1e6 * math.fsum(contributions)
        except OverflowError as exc:
            raise ValueError("Combined inlet pressure power exceeds the finite numeric range") from exc
        if not math.isfinite(result):
            raise ValueError("Combined inlet pressure power exceeds the finite numeric range")
        return result

    observed = from_report(run.g3)
    from_report(run.g4)
    return observed


def _metrics(run: Verified, engineering: dict) -> dict:
    result = {}
    sections = {side: _SIDE_UNITS for side in SIDES}
    sections["exchanger"] = _EXCHANGER_UNITS
    for block, units in sections.items():
        row = engineering[block]
        for field, unit in units.items():
            result[f"{block}.{field}"] = (row[field], unit, row["unavailable"].get(field))
    for field, unit in _BALANCE_UNITS.items():
        for domain, value in run.g3["balance"][field].items():
            result[f"balance.{field}.{domain}"] = (value, unit, "unresolved_balance" if value is None else None)
    for side in (*SIDES, "solid"):
        result[f"{side}.t_bulk_k"] = (run.g3["metrics"][f"{side}_t_bulk_k"], "K", None)
    return result


def _difference(value, reference) -> dict:
    current, unit, reason = value
    baseline, ref_unit, ref_reason = reference
    if unit != ref_unit:
        raise ValueError("Inconsistent comparison units")
    if any(item is not None and (type(item) not in (int, float) or not math.isfinite(item))
           for item in (current, baseline)):
        raise ValueError("Comparison encountered a nonfinite metric")
    delta = None if current is None or baseline is None else current - baseline
    if delta is not None and not math.isfinite(delta):
        raise ValueError("Comparison difference exceeds the finite numeric range")
    relative = None
    if baseline is None:
        status = "reference_unavailable"
    elif current is None:
        status = "value_unavailable"
    elif baseline == 0:
        status = "zero_reference"
    else:
        relative = delta / abs(baseline)
        status = "available" if math.isfinite(relative) else "relative_overflow"
        if status != "available":
            relative = None
    return {"unit": unit, "value": current, "reference_value": baseline, "delta": delta,
            "relative_delta": relative, "relative_status": status, "unavailable_reason": reason,
            "reference_unavailable_reason": ref_reason}


class Comparison:
    """Consume one complete G4 replay at a time, retaining only scalar evidence."""

    def __init__(self, parameters):
        self.parameters = _parameters(parameters)
        self._common = None
        self._definitions = None
        self._rows = []
        self._ids = set()
        self._native_processes = set()

    def add(self, run: Verified):
        if len(self._rows) >= MAX_CASES:
            raise ValueError(f"A comparison requires 2–{MAX_CASES} runs")
        _assert_steady(run)
        if run.folder.name in self._ids:
            raise ValueError("Comparison runs must have distinct run identities")
        if self._native_processes.intersection(run.identities):
            raise ValueError("Comparison has repeated native process identity")
        common = {"mesh_sha256": run.case.mesh.sha256, "mesh": run.mesh,
                  "solver_sha256": run.manifest["solver_sha256"], "zones": run.zones,
                  "owners": run.setup["owners"], "geometry": _measured_geometry(run),
                  "fixed": _fixed_configuration(run, self.parameters)}
        if self._common is None:
            self._common = deepcopy(common)
        if any(common[key] != self._common[key] for key in ("mesh_sha256", "mesh")):
            raise ValueError(f"{run.folder.name}: mesh differs from the reference")
        if any(common[k] != self._common[k] for k in ("solver_sha256", "zones", "owners", "geometry")):
            raise ValueError(f"{run.folder.name}: solver, ownership, or measured geometry differs from the reference")
        if common["fixed"] != self._common["fixed"]:
            raise ValueError(f"{run.folder.name}: configuration differs outside declared parameters")
        pressure_power = _inlet_pressure_power_uw(run) if is_nitrogen(run.case) else None
        engineering = released_metrics(run)
        if self._definitions is None:
            self._definitions = deepcopy(engineering["definitions"])
        metrics = _metrics(run, engineering)
        limitations = engineering["limitations"]
        if pressure_power is not None:
            self._definitions[INLET_PRESSURE_POWER] = INLET_PRESSURE_POWER_DEFINITION
            metrics[INLET_PRESSURE_POWER] = (pressure_power, INLET_PRESSURE_POWER_UNIT, None)
            limitations = [*limitations, INLET_PRESSURE_POWER_SCOPE]
        row = {"run_id": run.folder.name, "directory": str(run.folder), "case_sha256": run.case.sha256,
               "inputs": _input_row(run, self.parameters), "source": deepcopy(run.manifest.get("source")),
               "iteration": run.g3["iteration"], "native_files": dict(run.g3["files"]),
               "limitations": limitations, "metrics": metrics}
        self._rows.append(row)
        self._ids.add(run.folder.name)
        self._native_processes.update(run.identities)

    def result(self, *, reference=0):
        if len(self._rows) < 2:
            raise ValueError(f"A comparison requires 2–{MAX_CASES} runs")
        if type(reference) is not int or not 0 <= reference < len(self._rows):
            raise ValueError("Reference index is outside the run list")
        inputs = _rows(self.parameters, [r["inputs"] for r in self._rows])
        anchor = self._rows[reference]
        baseline = anchor["metrics"]
        report = []
        for row, params in zip(self._rows, inputs, strict=True):
            values = row["metrics"]
            if values.keys() != baseline.keys():
                raise ValueError(f"{row['run_id']}: inconsistent engineering metric inventory")
            report.append({**row, "inputs": params,
                           "metrics": {name: _difference(value, baseline[name]) for name, value in values.items()}})
        return {"reference": {"index": reference, "run_id": anchor["run_id"], "case_sha256": anchor["case_sha256"]},
                "mesh_sha256": self._common["mesh_sha256"], "solver_sha256": self._common["solver_sha256"],
                "units": "SI", "parameters": [p.model_dump(mode="json") for p in self.parameters],
                "relative_definition": "(value - reference_value) / abs(reference_value)",
                "geometry": deepcopy(self._common["geometry"]), "definitions": deepcopy(self._definitions), "runs": report}


def compare_runs(runs: list[Verified], parameters: list[Parameter], *, reference: int = 0) -> dict:
    """Compare final G3 snapshots after checking their independent G4 confirmations."""
    if not isinstance(runs, list) or not 2 <= len(runs) <= MAX_CASES:
        raise ValueError(f"A comparison requires 2–{MAX_CASES} runs")
    series = Comparison(parameters)
    for run in runs:
        series.add(run)
    return series.result(reference=reference)
