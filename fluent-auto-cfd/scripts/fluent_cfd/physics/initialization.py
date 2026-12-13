"""V221 initialization and native geometry and field readback for CHT cases."""

from __future__ import annotations

import math
import re

from ..config.models import CaseConfig, SIDES
from ..mesh_check import _NUMBER, _number, _sections
from .zone_mapping import _name


_INITIALIZE = "/solve/initialize/initialize-flow"
_VOLUME = "/report/volume-integrals"
_SURFACE = "/report/surface-integrals"
_REL_TOL = 2e-6


def _resolved_name(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected a resolved Fluent zone name")
    return _name(value)


def _cell_names(zones: dict) -> dict[str, str]:
    cells = {side: _resolved_name(zones[side]["cell"]) for side in SIDES}
    cells["solid"] = _resolved_name(zones["solid"])
    if len(set(cells.values())) != len(cells):
        raise ValueError("Initialization requires distinct hot, cold and solid domains")
    return cells


def _initial_temperatures(case: CaseConfig) -> dict[str, float]:
    return {"hot": case.hot.initial_temperature_k, "cold": case.cold.initial_temperature_k,
            "solid": case.physics.solid_initial_temperature_k}


def _initial_actions(case: CaseConfig, cells: dict[str, str]) -> list[str]:
    if case.numerics.initial_gauge_pressure_pa != 0 or case.numerics.initial_velocity_m_s != 0:
        raise ValueError("V221 CHT initialization requires zero initial pressure and velocity")
    temperatures = _initial_temperatures(case)
    defaults = "/solve/initialize/set-defaults"
    return [f"{defaults}/{field} 0" for field in ("pressure", "x-velocity", "y-velocity", "z-velocity")] + [
        f"{defaults}/temperature {temperatures['solid']}", _INITIALIZE,
        *(f"/solve/patch {cells[side]} () temperature {temperatures[side]}" for side in SIDES),
    ]


def _report_specs(case: CaseConfig, zones: dict, cells: dict[str, str]):
    all_cells = tuple(cells.values())
    fluids = tuple(cells[side] for side in SIDES)

    def volume(operation, names, quantity, headings):
        suffix = f" {quantity}" if quantity else ""
        return f"{_VOLUME}/{operation} {' '.join(names)} (){suffix} no", headings, names

    reports = {
        "temperature_min": volume("minimum", all_cells, "temperature", ("Min", "Static Temperature [K]")),
        "temperature_max": volume("maximum", all_cells, "temperature", ("Max", "Static Temperature [K]")),
        "speed_max": volume("maximum", fluids, "velocity-magnitude", ("Max", "Velocity Magnitude [m/s]")),
        "pressure_min": volume("minimum", fluids, "pressure", ("Min", "Static Pressure [Pa]")),
        "pressure_max": volume("maximum", fluids, "pressure", ("Max", "Static Pressure [Pa]")),
        "volume": volume("volume", all_cells, None, ("Total Volume [m^3]",)),
    }
    if case.mesh.max_equivolume_skew is not None:
        reports["skew"] = volume("maximum", all_cells, "cell-equivolume-skew", ("Max", "Cell Equivolume Skew"))
    for side in SIDES:
        axis = getattr(case, side).axis[1]
        for role in ("inlet", "wall"):
            zone = _resolved_name(zones[side][role])
            reports[f"{side}.{role}_area"] = (f"{_SURFACE}/area {zone} () no", ("Area [m^2]",), (zone,))
        for role in ("inlet", "outlet"):
            zone = _resolved_name(zones[side][role])
            reports[f"{side}.{role}_coord"] = (f"{_SURFACE}/area-weighted-avg {zone} () {axis}-coordinate no",
                                              ("Area-Weighted Average", f"{axis.upper()}-Coordinate [m]"), (zone,))
    return reports


def initialization_commands(case: CaseConfig, zones: dict) -> list[str]:
    """Build zero-iteration initialization and measurement commands for resolved zones."""
    cells = _cell_names(zones)
    return _initial_actions(case, cells) + [command for command, _, _ in _report_specs(case, zones, cells).values()]


def _native_actions(sections, expected: list[str]) -> int:
    observed = []
    for index, (path, line, _) in enumerate(sections):
        if path in ("/solve/iterate", "/solve/dual-time-iterate"):
            raise ValueError("Expected a zero-iteration initialization transcript")
        if path.startswith("/solve/initialize/") or path == "/solve/patch":
            observed.append((index, line[1:].split()))
    if len(observed) != len(expected):
        raise ValueError("Missing or repeated Fluent initialization commands")
    for (_, actual), command in zip(observed, expected):
        tokens = command.split()
        if command == _INITIALIZE:
            matches = actual == tokens
        else:
            matches = actual[:-1] == tokens[:-1] and _number(actual[-1], command) == float(tokens[-1])
        if not matches:
            raise ValueError(f"Unexpected Fluent initialization command: {' '.join(actual)!r}, expected {command!r}")
    return observed[-1][0]


def _report(sections, command: str, *, after: int) -> str:
    found = [(index, body) for index, (_, line, body) in enumerate(sections)
             if " ".join(line[1:].split()) == command]
    if len(found) != 1 or found[0][0] <= after:
        raise ValueError(f"Missing, repeated or out-of-order Fluent report: {command}")
    return found[0][1]


def _report_rows(body, command, headings, names):
    lines = [re.sub(r"[ \t]+", " ", line.strip(" \t")) for line in body.split("\n") if line.strip(" \t")]
    prefix = len(headings)
    net = command.startswith(f"{_VOLUME}/")
    if net and "Net" in names:
        raise ValueError("A volume report zone named Net is ambiguous with the aggregate row")
    if tuple(lines[:prefix]) != headings:
        raise ValueError(f"Unexpected Fluent report title, aggregation or unit: {command}")
    if (len(lines) != prefix + 1 + len(names) + 2 * net or not re.fullmatch(r"-+ -+", lines[prefix])
            or (net and not re.fullmatch(r"-+ -+", lines[-2]))):
        raise ValueError(f"Unexpected Fluent report row count or separators: {command}")
    rows = {}
    end = len(lines) - 2 if net else len(lines)
    for line in lines[prefix + 1:end]:
        match = re.fullmatch(rf"(\S+) ({_NUMBER})", line)
        if not match or match[1] not in names or match[1] in rows:
            raise ValueError(f"Unexpected, malformed or duplicate Fluent report row {line!r}: {command}")
        rows[match[1]] = _number(match[2], match[1])
    if net:
        match = re.fullmatch(rf"Net ({_NUMBER})", lines[-1])
        if not match:
            raise ValueError(f"Missing or malformed Fluent Net row: {command}")
        rows["Net"] = _number(match[1], "Net")
    return rows


def _field_extrema(reports: dict, cells: dict[str, str], case: CaseConfig) -> dict:
    temperatures = _initial_temperatures(case)
    extremes = {}
    for side, zone in cells.items():
        minimum, maximum = (reports[report][zone] for report in ("temperature_min", "temperature_max"))
        if minimum > maximum or any(
            not math.isclose(value, temperatures[side], rel_tol=5e-8, abs_tol=1e-6)
            for value in (minimum, maximum)
        ):
            raise ValueError(f"Wrong initial temperature extrema for {zone!r}")
        extremes[side] = [minimum, maximum]
    for key, combine in (("temperature_min", min), ("temperature_max", max)):
        if reports[key]["Net"] != combine(reports[key][zone] for zone in cells.values()):
            raise ValueError(f"Fluent Net disagrees with the initial {key} domain extrema")
    values = {}
    for key, combine in (("speed_max", max), ("pressure_min", min), ("pressure_max", max)):
        measured = [reports[key][cells[side]] for side in SIDES]
        if any(not math.isclose(value, 0, abs_tol=1e-12) for value in measured):
            raise ValueError(f"Nonzero initial {key}: {measured}")
        values[key] = combine(measured)
        if reports[key]["Net"] != values[key]:
            raise ValueError(f"Fluent Net disagrees with the initial {key} domain extrema")
    return {"temperatures_k": {side: pair[1] for side, pair in extremes.items()}, "temperature_extrema_k": extremes,
            "speed_max_m_s": values["speed_max"], "gauge_pressure_range_pa": [values["pressure_min"], values["pressure_max"]]}


def _geometry(reports: dict, cells: dict[str, str], case: CaseConfig, zones: dict, mesh: dict) -> dict:
    volumes = {side: reports["volume"][zone] for side, zone in cells.items()}
    total_volume = reports["volume"]["Net"]
    mesh_volume = _number(mesh.get("total_volume_m3"), "checked total mesh volume")
    if (min(volumes.values()) <= 0 or total_volume <= 0 or mesh_volume <= 0
            or not math.isclose(sum(volumes.values()), total_volume, rel_tol=_REL_TOL)
            or not math.isclose(total_volume, mesh_volume, rel_tol=_REL_TOL)):
        raise ValueError("Fluent domain volumes do not sum to the checked total mesh volume")

    inlet_areas, wall_areas, coordinates = {}, {}, {}
    for side in SIDES:
        boundary = getattr(case, side)
        inlet_areas[side] = reports[f"{side}.inlet_area"][zones[side]["inlet"]]
        wall_areas[side] = reports[f"{side}.wall_area"][zones[side]["wall"]]
        if min(inlet_areas[side], wall_areas[side]) <= 0:
            raise ValueError(f"Nonpositive inlet or wall area for {side}")
        if boundary.inlet_area_m2 is not None and not math.isclose(
            inlet_areas[side], boundary.inlet_area_m2, rel_tol=_REL_TOL,
        ):
            raise ValueError(f"Measured inlet area differs from the configured area for {side}")

        sign, axis = boundary.axis
        low, high = mesh["extents_m"][axis]
        if not math.isfinite(low) or not math.isfinite(high) or not high > low:
            raise ValueError(f"Invalid mesh extent along {axis}")
        # Domain extents are printed with seven significant digits. Keep a
        # small absolute tolerance at the origin and account for that rounding.
        tolerance = max(1e-12, 5e-7 * max(abs(low), abs(high)))
        points = {role: reports[f"{side}.{role}_coord"][zones[side][role]] for role in ("inlet", "outlet")}
        if any(point < low - tolerance or point > high + tolerance for point in points.values()):
            raise ValueError(f"{side} port coordinate outside the mesh extent along {axis}")
        delta = points["outlet"] - points["inlet"]
        if (delta if sign == "+" else -delta) <= 0:
            raise ValueError(f"{side} inlet and outlet order contradicts flow direction {boundary.axis}")
        coordinates[side] = points
    return {"volumes_m3": volumes, "total_volume_m3": total_volume, "inlet_area_m2": inlet_areas,
            "wall_area_m2": wall_areas, "port_coordinates_m": coordinates}


def _mesh_quality(sections, reports: dict, cells: dict[str, str], case: CaseConfig) -> dict:
    skew, skew_by_domain, aspect = None, {}, None
    limit = case.mesh.max_equivolume_skew
    if limit is not None:
        skew_by_domain = {side: reports["skew"][zone] for side, zone in cells.items()}
        skew = reports["skew"]["Net"]
        if (not all(0 <= value <= limit for value in (*skew_by_domain.values(), skew))
                or not math.isclose(skew, max(skew_by_domain.values()), rel_tol=_REL_TOL)):
            raise ValueError("Fluent maximum cell equivolume skew disagrees by domain or exceeds the limit")

    aspect_limit = case.mesh.max_aspect_ratio
    if aspect_limit is not None:
        quality = _report(sections, "/mesh/quality", after=-1)
        label = r"Maximum[ \t]+Aspect[ \t]+Ratio"
        rows = re.findall(rf"(?im)^[ \t]*{label}\b[^\n]*$", quality)
        match = None
        if len(rows) == 1:
            match = re.fullmatch(rf"[ \t]*{label}[ \t]*=[ \t]*({_NUMBER})[ \t]+cell[ \t]+"
                                 r"[0-9]+[ \t]+on[ \t]+zone[ \t]+[0-9]+(?:[ \t]+\(ID:.*)?[ \t]*", rows[0])
        if match is None:
            raise ValueError("Missing, malformed or ambiguous maximum aspect ratio")
        aspect = _number(match[1], "maximum aspect ratio")
        if not 1 <= aspect <= aspect_limit:
            raise ValueError("Fluent maximum aspect ratio outside allowed range")
    return {"max_equivolume_skew": skew, "max_equivolume_skew_by_domain": skew_by_domain, "max_aspect_ratio": aspect}


def audit_initialization(text: str, case: CaseConfig, zones: dict, mesh: dict) -> dict:
    """Verify domain and boundary measurements and the initialized fields before solving."""
    cells = _cell_names(zones)
    sections = _sections(text.replace("\r\n", "\n") if isinstance(text, str) else text)
    last_patch = _native_actions(sections, _initial_actions(case, cells))
    specs = _report_specs(case, zones, cells)
    expected = {command for command, _, _ in specs.values()}
    for path, line, _ in sections:
        if path.startswith((f"{_VOLUME}/", f"{_SURFACE}/")) and " ".join(line[1:].split()) not in expected:
            raise ValueError(f"Unexpected Fluent initialization report command: {line}")
    reports = {label: _report_rows(_report(sections, command, after=last_patch), command, headings, names)
               for label, (command, headings, names) in specs.items()}
    return {"passed": True, "iteration": 0,
            **_field_extrema(reports, cells, case), **_geometry(reports, cells, case, zones, mesh),
            **_mesh_quality(sections, reports, cells, case)}
