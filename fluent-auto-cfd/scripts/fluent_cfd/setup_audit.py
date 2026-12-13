"""Read back the fixed V221 DOUBLE-PIPE-CHT setup, never the requested journal."""

from __future__ import annotations

import math
import re

from .physics.case import load_case


def _one(pattern, text, label):
    matches = re.findall(pattern, text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous {label} in Fluent readback")
    return matches[0]


def _check(value, expected, label):
    if isinstance(expected, (float, int)):
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {label}: {value!r}") from exc
        if math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12):
            return value
    elif value == expected:
        return value
    raise ValueError(f"Unexpected {label}: {value!r}, expected {expected!r}")


def _last(text, command):
    prompts = list(re.finditer(r"^>[ \t]*(.*)$", text, re.MULTILINE))
    for index in reversed(range(len(prompts))):
        if prompts[index][1].strip().split()[:1] == [command]:
            end = prompts[index + 1].start() if index + 1 < len(prompts) else len(text)
            return text[prompts[index].end():end]
    raise ValueError(f"Missing {command} output")


def _row(section, key, expected):
    value = _one(rf"^{re.escape(key)} (.+)$", section, key)
    return _check(value, expected, key)


def _section(text, start, end):
    return _one(rf"^{re.escape(start)}\n([\s\S]*?)(?=^{re.escape(end)}$)", text, start)


def _materials(summary, baseline):
    section = _section(summary, "Material Properties", "Cell Zone Conditions")
    properties = {
        "density_kg_m3": "Density kg/m^3 constant",
        "specific_heat_j_kg_k": "Cp (Specific Heat) J/(kg K) constant",
        "thermal_conductivity_w_m_k": "Thermal Conductivity W/(m K) constant",
        "dynamic_viscosity_pa_s": "Viscosity kg/(m s) constant",
    }
    result = {}
    for key, phase in (("water", "fluid"), ("aluminum", "solid")):
        reference = baseline[key]
        name = reference["fluent_name"]
        block = _one(rf"^Material: {re.escape(name)} \({phase}\)\n([\s\S]*?)(?=^Material: |\Z)",
                     section, name)
        result[name] = {field: _row(block, label, reference[field])
                        for field, label in properties.items() if field in reference}
    return result


def _boundaries(summary):
    section = _section(summary, "Boundary Conditions", "Solver Settings")
    # A bare zone name starts each table. Neither the zone-ID table nor another
    # boundary's values may be used as evidence for this one.
    body = _one(r"^Setup Conditions\n([\s\S]*)", section, "boundary setup")
    parts = re.split(r"^([\w:][\w.:-]*)$", body, flags=re.MULTILINE)
    blocks = dict(zip(parts[1::2], parts[2::2]))
    if len(blocks) != len(parts[1::2]):
        raise ValueError("Duplicate boundary setup")
    return blocks


def _read_settings(settings, *, cells=("inner_fluid", "annulus_fluid", "tube_wall")):
    # V221 /file/write-settings writes one top-level BC field per line.
    # The file can contain Scheme expressions. Treat all of it strictly as data.
    records = {}
    for name, kind, body in re.findall(
            r"^\(bc \((\S+) (\S+) mixture\) \(\n([\s\S]*?)^\)\)$", settings, re.MULTILINE):
        if name in records:
            raise ValueError(f"Duplicate settings for {name}")
        records[name] = (kind, body)
    info = _one(r"^\(cfd-post-mesh-info (.+)\)$", settings, "cfd-post-mesh-info")
    block = re.fullmatch(r"\(\(\d+[ \t]+\d+[ \t]+((?:\([^()]*\)[ \t]*)+)\)\)", info)
    if not block:
        raise ValueError("Malformed cfd-post-mesh-info")
    entries = [item.split() for item in re.findall(r"\(([^()]*)\)", block[1])]
    if set(entries[0]) != set(cells) or len(entries[0]) != len(cells):
        raise ValueError("Wrong cell domains in cfd-post-mesh-info")
    owners = {row[0]: row[1:] for row in entries[1:] if len(row) in (3, 4)}
    if len(owners) != len(entries) - 1:
        raise ValueError("Duplicate or malformed boundary in cfd-post-mesh-info")
    return records, owners


def _field(body, key, expected, zone, *, constant=False):
    label = f"{zone}.{key}"
    expression = _one(rf"^\({re.escape(key)} (.*)\)$", body, label)
    # Reject active profiles or expressions even if a fallback constant matches.
    pattern = r'\(constant \. (\S+?)\)(?: \(profile "" ""\))?' if constant else r"\. (\S+)"
    match = re.fullmatch(pattern, expression)
    if not match:
        raise ValueError(f"Unexpected setting for {label}: {expression!r}")
    return _check(match[1], expected, label)


def _listing_rows(listing):
    rows, ids = {}, set()
    for line in listing.splitlines():
        fields = line.split()
        if not fields or not fields[0].isdigit():
            continue
        zone_id = int(fields[0])
        if len(fields) not in (4, 5) or fields[1] in rows or zone_id in ids:
            raise ValueError(f"Invalid or duplicate zone listing row: {line}")
        ids.add(zone_id)
        rows[fields[1]] = (zone_id, fields[2:])
    return rows


def _audit_cell(name, kind, material, body):
    _field(body, "material", material, name)
    _field(body, "sources?", "#f", name)
    if kind == "fluid":
        _field(body, "porous?", "#f", name)


def _audit_wall(name, body, summary, *, coupled, fluid_side, heat_flux):
    _row(summary, "Thermal BC Type", "Coupled" if coupled else "Heat Flux")
    _field(body, "thermal-bc", 3 if coupled else 1, name)
    _field(body, "d", 0, name)
    if not coupled:
        _field(body, "q", heat_flux, name, constant=True)
    if fluid_side:
        _row(summary, "Wall Motion", "Stationary Wall")
        _row(summary, "Shear Boundary Condition", "No Slip")


def _display_row(section, key, expected):
    # V221's printed boundary summary is %.8g. The independently exported
    # constant from state.set must still match the full unrounded request.
    raw = _one(rf"^{re.escape(key)} (.+)$", section, key)
    try:
        displayed = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {key}: {raw!r}") from exc
    if not math.isfinite(displayed) or displayed not in (expected, float(format(expected, ".8g"))):
        raise ValueError(f"Unexpected {key}: {displayed!r}, expected {expected!r} at native display precision")
    return displayed


def _ports(records, boundary, zones, targets):
    ports = {}
    for side in ("hot", "cold"):
        inlet, outlet = zones[side]["inlet"], zones[side]["outlet"]
        target = targets[side]
        _display_row(boundary[inlet], "Velocity Magnitude [m/s]", target["inlet_velocity_m_s"])
        _display_row(boundary[inlet], "Temperature [K]", target["inlet_temperature_k"])
        _display_row(boundary[outlet], "Backflow Total Temperature [K]", target["backflow_temperature_k"])
        # V221: magnitude normal to boundary, normal backflow direction.
        _field(records[inlet][1], "velocity-spec", 2, inlet)
        _field(records[outlet][1], "direction-spec", 1, outlet)
        ports[side] = {
            label: _field(records[name][1], key, target[label], name, constant=True)
            for name, key, label in (
                (inlet, "vmag", "inlet_velocity_m_s"), (inlet, "t", "inlet_temperature_k"),
                (outlet, "p", "outlet_gauge_pressure_pa"), (outlet, "t0", "backflow_temperature_k"))
        }
    return ports


def _zones(listing, summary, settings, case):
    zones = case["zones"]
    water, metal = (case["materials"][key]["fluent_name"] for key in ("water", "aluminum"))
    cells = {zones["solid"]: ("solid", metal)}
    faces = {zones["exterior"]: ["wall", zones["cold"]["cell"]],
             zones["ends"]: ["wall", zones["solid"]]}
    for side in ("hot", "cold"):
        names = zones[side]
        cell = names["cell"]
        cells[cell] = ("fluid", water)
        faces[names["inlet"]] = ["velocity-inlet", cell]
        faces[names["outlet"]] = ["pressure-outlet", cell]
        faces[names["wall"]] = ["wall", cell, zones["solid"]]
        faces[names["shadow"]] = ["wall", zones["solid"], cell]

    records, owners = _read_settings(settings)
    if owners != faces:
        raise ValueError("Incorrect boundary ownership or wall/shadow pairing in cfd-post-mesh-info")
    boundary = _boundaries(summary)
    if boundary.keys() != faces.keys():
        raise ValueError("Unexpected boundary inventory in summary")
    listing_rows = {name: row for name, (_, row) in _listing_rows(listing).items()}
    interiors = {"interior-" + cell for cell in cells}
    if listing_rows.keys() - interiors != (cells.keys() | faces.keys()):
        raise ValueError("Incorrect DOUBLE-PIPE zone listing")
    for name in interiors & listing_rows.keys():
        _check(listing_rows[name], ["interior", "face"], name)
    for name, (kind, material) in cells.items():
        _check(listing_rows[name], [kind, material, "cell"], name)
        native_kind, body = records.get(name, (None, ""))
        _check(native_kind, kind, name)
        _audit_cell(name, kind, material, body)

    for name, (kind, owner, *peer) in faces.items():
        native_kind, body = records.get(name, (None, ""))
        _check(native_kind, kind, name)
        if kind != "wall":
            _check(listing_rows[name], [kind, "face"], name)
            continue
        _check(listing_rows[name], [kind, cells[owner][1], "face"], name)
        _audit_wall(name, body, boundary[name], coupled=bool(peer), fluid_side=(owner != zones["solid"]),
                    heat_flux=case["solver"]["insulated_heat_flux_w_m2"])

    ports = _ports(records, boundary, zones, case)
    return {"cell_materials": {name: mat for name, (_, mat) in cells.items()},
            "boundary_owners": owners, "ports": ports, "insulated_heat_flux_w_m2": 0.0}


def _normalize_readback(text, settings, second_order):
    if not isinstance(text, str) or not isinstance(settings, str) or type(second_order) is not bool:
        raise ValueError("Expected transcript, settings text and a boolean scheme selector")
    text = text.replace("\r\n", "\n")
    settings = settings.replace("\r\n", "\n")
    listing = _last(text, "/define/boundary-conditions/list-zones")
    summary = "\n".join(" ".join(line.split()) for line in _last(text, "/report/summary").splitlines())
    return text, settings, listing, summary


def _solver_configuration(text, summary, settings, *, pressure_pa, second_order, transient=False,
                          pressure_scheme="second-order"):
    pressure_code, pressure_name = {"second-order": (12, "Second Order"), "standard": (10, "Standard")}[pressure_scheme]
    version = "3d, dp, pbns, lam"
    description = "3d, double precision, pressure-based, laminar"
    if transient:
        version += ", transient"
        description += ", transient"
    _row(summary, "Version:", f"{version} ({description})")
    _row(summary, "Release:", "22.1.0")
    models = _section(summary, "Models", "Material Properties")
    time_model = "Unsteady, 1st-Order Implicit" if transient else "Steady"
    checks = {"Space": "3D", "Time": time_model, "Viscous": "Laminar", "Heat Transfer": "Enabled",
              "Radiation": "None", "Multiphase": "Disabled", "Species": "Disabled"}
    for key, expected in checks.items():
        _row(models, key, expected)
    equations = _section(summary, "Equations", "Numerics")
    _row(equations, "Flow", "yes")
    _row(equations, "Energy", "yes")
    _row(_section(summary, "Pressure-Velocity Coupling", "Discretization Scheme"),
         "Type", "SIMPLE")
    schemes = _section(summary, "Discretization Scheme", "Solution Limits")
    order = "Second Order Upwind" if second_order else "First Order Upwind"
    _row(schemes, "Pressure", pressure_name)
    for field in ("Momentum", "Energy"):
        _row(schemes, field, order)
    # The .set writer omits default values (including second-order upwind).
    # Explicit non-default overrides must agree with the native summary.
    version = _one(r"^\(fluent-case-version-in-bc-file (\S+)\)$", settings, "settings version")
    _check(version, "221", "settings version")
    for key, expected in (("mom/scheme", int(second_order)), ("temperature/scheme", int(second_order)),
                          ("pressure/scheme", pressure_code), ("flow/scheme", 20)):
        if (key == "pressure/scheme" and pressure_code == 10) or re.search(rf"^\({key} ", settings, re.MULTILINE):
            _check(_one(rf"^\({key} (.+)\)$", settings, key), expected, key)
    op = _row(text, "CFD_OP", pressure_pa)
    _row(text, "CFD_GRAV", "#f")
    return {"release": "22.1.0", "models": checks,
            "operating_pressure_pa": op, "gravity": False, "coupling": "SIMPLE",
            "pressure_scheme": pressure_name, "momentum_energy_scheme": order}


def audit_setup(text: str, *, second_order: bool = False, settings: str) -> dict:
    """Check the last V221 setup reports and their matching native .set export.

    The caller checks runtime errors, process status and output provenance.
    This is a setup audit only, not initialization or convergence evidence.
    """
    text, settings, listing, summary = _normalize_readback(text, settings, second_order)
    case = load_case()
    return {"passed": True,
            **_solver_configuration(text, summary, settings,
                                    pressure_pa=case["solver"]["operating_pressure_pa"],
                                    second_order=second_order),
            "materials": _materials(summary, case["materials"]),
            **_zones(listing, summary, settings, case)}
