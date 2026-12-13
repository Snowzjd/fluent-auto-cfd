"""Audit the native V221 settings and readback for a configured CHT case."""

from __future__ import annotations

import math
import re

from ..config.models import CaseConfig
from ..setup_audit import (
    _audit_cell,
    _audit_wall,
    _boundaries,
    _check,
    _field,
    _listing_rows,
    _materials,
    _normalize_readback,
    _one,
    _ports,
    _read_settings,
    _row,
    _section,
    _solver_configuration,
)
from .zone_mapping import resolve_zones


def _material_targets(case: CaseConfig) -> dict:
    if not case.physics.energy or case.physics.viscous != "laminar" or case.physics.gravity:
        raise ValueError("V221 CHT readback requires energy, laminar flow and gravity off")
    if case.physics.exterior_heat_flux_w_m2 != 0:
        raise ValueError("V221 CHT readback requires insulated exterior walls")

    targets = {}
    for key, material, kind, name in (
        ("water", case.materials.fluid, "fluid", "water-liquid"),
        ("aluminum", case.materials.solid, "solid", "aluminum"),
    ):
        _check((material.kind, material.fluent_name), (kind, name), f"{key} material")
        targets[key] = {"fluent_name": name, **material.constants()}
    return targets


def _inventory(listing: str) -> dict:
    result = {}
    for name, (zone_id, fields) in _listing_rows(listing).items():
        zone_type, *material, kind = fields
        result[name] = {"id": zone_id, "type": zone_type, "kind": kind,
                        "material": material[0] if material else None}
    return result


def _check_present(body, key, expected, zone, *, constant=False):
    if re.search(rf"^\({re.escape(key)}[ \t]", body, re.MULTILINE):
        _field(body, key, expected, zone, constant=constant)


def _zones(listing: str, summary: str, settings: str, case: CaseConfig, zones: dict) -> dict:
    observed = _inventory(listing)
    cell_names = {name for name, row in observed.items() if row["kind"] == "cell"}
    records, typed_owners = _read_settings(settings, cells=cell_names)
    owners = {name: row[1:] for name, row in typed_owners.items()}
    resolved = resolve_zones(case.zones.model_dump(mode="json"), observed, owners=owners)
    if resolved != zones:
        raise ValueError("Native CHT zone mapping differs from the supplied resolved zones")

    boundary = _boundaries(summary)
    face_names = {name for name, row in observed.items()
                  if row["kind"] == "face" and row["type"] != "interior"}
    if boundary.keys() != face_names or owners.keys() != face_names:
        raise ValueError("Unexpected boundary inventory in summary or in cfd-post-mesh-info")
    if records.keys() - observed.keys():
        raise ValueError("Native settings contain zones absent from the zone listing")

    cell_materials = {}
    for name in sorted(cell_names):
        kind = observed[name]["type"]
        material = case.materials.solid if kind == "solid" else case.materials.fluid
        native_kind, body = records.get(name, (None, ""))
        _check(native_kind, kind, name)
        _check(observed[name]["material"], material.fluent_name, f"{name} listing material")
        _audit_cell(name, kind, material.fluent_name, body)
        _check_present(body, "mrf-motion?", "#f", name)
        cell_materials[name] = material.fluent_name

    for name in sorted(face_names):
        zone_type, owner, *peers = typed_owners[name]
        native_kind, body = records.get(name, (None, ""))
        _check(zone_type, observed[name]["type"], f"{name} ownership type")
        _check(native_kind, zone_type, f"{name} native type")
        expected_material = cell_materials[owner] if zone_type == "wall" else None
        _check(observed[name]["material"], expected_material, f"{name} listing material")
        if zone_type == "wall":
            _audit_wall(name, body, boundary[name], coupled=bool(peers),
                        fluid_side=(owner != resolved["solid"]), heat_flux=case.physics.exterior_heat_flux_w_m2)
            _check_present(body, "planar-conduction?", "#f", name)
            _check_present(body, "q-dot", 0, name, constant=True)
        elif zone_type == "periodic":
            _field(body, "angular?", "#f", name)
        elif zone_type == "pressure-outlet":
            _check_present(body, "p-profile-multiplier", 1, name)
            for key in ("avg-press-spec?", "radial?", "targeted-mf-boundary?", "prevent-reverse-flow?"):
                _check_present(body, key, "#f", name)

    return {"owners": owners, "cell_materials": cell_materials,
            "ports": _ports(records, boundary, resolved, {"hot": case.hot.model_dump(), "cold": case.cold.model_dump()}),
            "insulated_heat_flux_w_m2": case.physics.exterior_heat_flux_w_m2}


def _time_step(text: str, settings: str, summary: str, expected: float) -> float:
    def check(value: str, label: str) -> float:
        try:
            step = float(value)
        except ValueError as exc:
            raise ValueError(f"Invalid {label}: {value!r}") from exc
        if not math.isclose(step, expected, rel_tol=1e-10, abs_tol=0):
            raise ValueError(f"Unexpected {label}: {step!r}, expected {expected!r}")
        return step

    unsteady = _section(summary, "Unsteady Calculation Parameters", "Under-Relaxation Factors")
    display = _one(r"^Time Step Size \[s\] (\S+)$", unsteady, "Time Step Size [s]")
    check(display, "Time Step Size [s]")
    raw = _one(r"^\(physical-time-step (\S+)\)$", settings, "physical-time-step")
    for line in re.findall(r"^CFD_DT(?:[ \t]+.*)?$", text, re.MULTILINE):
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Invalid CFD_DT in Fluent readback: {line!r}")
        check(fields[1], "CFD_DT")
    return check(raw, "physical-time-step")


def audit_cht(text: str, settings: str, case: CaseConfig, zones: dict, *, second_order: bool) -> dict:
    """Check the last V221 inventory and summary against their native settings export.

    The caller supplies a matching transcript and settings export from the same
    solver state. Runtime completion, initialization and convergence are audited
    separately.
    """
    if not isinstance(case, CaseConfig) or not isinstance(zones, dict):
        raise ValueError("Expected a CaseConfig and a resolved zone mapping")
    text, settings, listing, summary = _normalize_readback(text, settings, second_order)
    from .nitrogen import is_nitrogen
    from .nitrogen_audit import audit_tables

    materials = (audit_tables(summary, settings, case) if is_nitrogen(case)
                 else _materials(summary, _material_targets(case)))
    transient = case.control.mode == "transient"
    solver = _solver_configuration(text, summary, settings, pressure_pa=case.physics.operating_pressure_pa,
                                   second_order=second_order, transient=transient, pressure_scheme=case.numerics.pressure)
    if not case.numerics.inlet_pressure_extrapolation or re.search(
            r"^\(pressure/extrapolate-inlet\? ", settings, re.MULTILINE):
        _check(_one(r"^\(pressure/extrapolate-inlet\? (#[tf])\)$", settings, "inlet pressure extrapolation"),
               "#t" if case.numerics.inlet_pressure_extrapolation else "#f", "inlet pressure extrapolation")
    relaxation = _section(summary, "Under-Relaxation Factors", "Linear Solver")
    for label, key, target, default in (
        ("Pressure", "pressure", case.numerics.pressure_relaxation, 0.3),
        ("Momentum", "mom", case.numerics.momentum_relaxation, 0.7),
        ("Energy", "temperature", 1., 1.),
    ):
        _row(relaxation, label, target)
        if target != default or re.search(rf"^\({key}/relax ", settings, re.MULTILINE):
            _check(_one(rf"^\({key}/relax (\S+)\)$", settings, key), target, label)
    time_step = _time_step(text, settings, summary, case.control.time_step_s) if transient else None
    return {"passed": True, "mode": case.control.mode, "time_step_s": time_step, **solver,
            "materials": materials, **_zones(listing, summary, settings, case, zones)}
