"""Trace terminal engineering values to verified native Fluent report rows."""

from __future__ import annotations

from hashlib import sha256
import json
from math import copysign, isfinite, ulp
from pathlib import Path
import re

from ..config.models import SIDES, TransientControl
from ..monitor import _COMMAND, _sections
from ..monitoring import collector
from ..physics.solution_plan import segments
from ..physics.nitrogen import is_nitrogen
from ..verification import Verified, verified_run


_RELATIVE = 0.001
_TEMPERATURE_K = 0.01
_ZERO = {"kg/s": 1e-12, "W": 1e-10, "Pa": 1e-10}
_CORE = tuple(
    f"{side}_{field}"
    for side in SIDES
    for field in ("m_in", "m_out", "e_in", "e_out", "q_wall", "q_shadow",
                  "p_in", "p_out", "t_in", "t_out", "t_wall", "t_bulk")
) + ("solid_t_bulk",)
_SOLVE_COMMANDS = (collector._ITERATE, collector._DUAL_ITERATE)


def _bound_bytes(path, expected):
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError(f"Missing accepted evidence SHA-256 for {path.name}")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked evidence file {path}")
    data = path.read_bytes()
    if not data or sha256(data).hexdigest() != expected:
        raise ValueError(f"Evidence SHA-256 mismatch for {path}")
    return data


def _transcript(run, name):
    path = run.folder / name
    if not path.resolve().is_relative_to(run.folder.resolve()):
        raise ValueError(f"Native evidence path leaves the verified run: {name}")
    raw = _bound_bytes(path, run.manifest["evidence"].get(name))
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n")


def _field_specs(zones, control=None, *, nitrogen=False):
    mass = (collector._MASS, "Mass Flow Rate", "kg/s", None)
    heat = (collector._HEAT, "Total Heat Transfer Rate", "W", None)
    pressure = (collector._SURFACE + "area-weighted-avg", "Static Pressure", "Pa", "Area-Weighted Average")
    temp_port = (collector._SURFACE + "mass-weighted-avg", "Static Temperature", "K", "Mass-Weighted Average")
    temp_wall = (collector._SURFACE + "area-weighted-avg", "Wall Temperature", "K", "Area-Weighted Average")
    temp_volume = (collector._VOLUME + "volume-avg", "Static Temperature", "K", "Volume-Weighted Average")
    fields = {"solid_t_bulk": (*temp_volume, zones["solid"])}
    for side in SIDES:
        z = zones[side]
        fields.update({
            f"{side}_q_wall": (*heat, z["wall"]),
            f"{side}_q_shadow": (*heat, z["shadow"]),
            f"{side}_t_wall": (*temp_wall, z["wall"]),
            f"{side}_t_bulk": (*temp_volume, z["cell"]),
        })
        for role, name in (("inlet", "in"), ("outlet", "out")):
            for prefix, spec in (("m", mass), ("e", heat), ("p", pressure), ("t", temp_port)):
                fields[f"{side}_{prefix}_{name}"] = (*spec, z[role])
    if nitrogen:
        for side in SIDES:
            z = zones[side]
            for role, end in (("inlet","in"),("outlet","out")):
                fields[f"{side}_h_{end}"] = (
                    collector._SURFACE + "flow-rate", "Enthalpy", "W", "Flow Rate", z[role])
            for op, tag, title in (("minimum","min","Min"),("maximum","max","Max")):
                for key, title2, unit in (("t","Static Temperature","K"),("p","Static Pressure","Pa")):
                    fields[f"{side}_{key}_{tag}"] = (collector._VOLUME+op,title2,unit,title,z["cell"])
    fields.update({f"insulated:{name}": (*heat, name) for name in zones["insulated"]})
    for name in zones["periodic"]:
        fields[f"periodic:{name}"] = (*heat, name)
        fields[f"periodic_mass:{name}"] = (*mass, name)
    from ..monitoring.thermometry import dual_readback
    if dual_readback(control):
        for domain in (*SIDES, "solid"):
            cell = zones[domain]["cell"] if domain != "solid" else zones["solid"]
            fields["bulk_c_" + domain] = (collector._VOLUME + "volume-avg", "Static Temperature", "C",
                                           "Volume-Weighted Average", cell)
    return fields


def _report_locations(text):
    """Locate command blocks without interpreting numerical report values."""
    matches = list(_COMMAND.finditer(text))
    last = max((i for i, match in enumerate(matches) if match[1].lower() in _SOLVE_COMMANDS), default=-1)
    locations = {}
    for index, match in enumerate(matches):
        command = match[1].lower()
        if index <= last or not command.startswith(collector._REPORT_PREFIXES):
            continue
        ending = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        start = text.count("\n", 0, match.end()) + 1
        locations.setdefault(command, []).append((start, (match[2] or "").split(), text[match.end():ending]))
    return locations


def _native_row(phase, name, locations, spec, value):
    command, heading, unit, average, zone = spec
    candidates = locations.get(command, [])
    if command.startswith(collector._SURFACE):
        candidates = [item for item in candidates if item[1] and item[1][0] == zone]
    if command in (collector._VOLUME+"minimum",collector._VOLUME+"maximum"):
        quantity = "temperature" if unit=="K" else "pressure"
        candidates = [item for item in candidates if item[1][-3:]==["()",quantity,"no"]]
    if command.startswith(collector._VOLUME) and len(candidates) == 2:
        if (not collector._has_header(candidates[0][2], "Static Temperature", "[C]")
                or not collector._has_header(candidates[1][2], "Static Temperature", "[K]")):
            raise ValueError("Unexpected pair of bulk temperature reports")
        candidates = [candidates[0 if unit == "C" else 1]]
    if len(candidates) != 1:
        raise ValueError(f"Missing or ambiguous native report location for {name}")
    command_line, _, text = candidates[0]
    lines = list(enumerate(text.splitlines(), command_line))
    printed_unit = "(J/kg)(kg/s)" if command == collector._SURFACE+"flow-rate" else unit
    expected = f"{heading} [{printed_unit}]"
    headers = [(index, line.strip()) for index, line in lines if " ".join(line.split()) == expected]
    if len(headers) != 1:
        raise ValueError(f"Missing or ambiguous native unit heading for {name}")
    heading_line, heading_text = headers[0]
    rows = []
    for index, line in lines:
        tokens = line.split()
        if len(tokens) == 2 and tokens[0] == zone:
            rows.append((index, tokens[1]))
    if value is None:
        if rows:
            raise ValueError(f"Unavailable native value has a report row for {name}")
        value_line, token = None, None
    else:
        if len(rows) != 1 or float(rows[0][1]) != value:
            raise ValueError(f"Native report location disagrees with verified value for {name}")
        value_line, token = rows[0]
    record = {
        "source": phase, "command": command, "command_line": command_line,
        "zone": zone, "header": heading_text, "header_line": heading_line,
        "line": value_line, "unit": unit, "raw_value": token, "value": value,
    }
    if average is not None:
        titles = [(index, line.strip()) for index, line in lines if " ".join(line.split()) == average]
        if len(titles) != 1:
            raise ValueError(f"Missing or ambiguous native averaging heading for {name}")
        record["averaging_line"], record["averaging_header"] = titles[0]
    return record


def _snapshot(text, path, sample, specs):
    locations = _report_locations(text)
    fields = {name: _native_row(path, name, locations, spec, sample[name]) for name, spec in specs.items()}
    for side in SIDES:
        inlet, outlet = f"{side}_p_in", f"{side}_p_out"
        drop = fields[inlet]["value"] - fields[outlet]["value"]
        if not isfinite(drop):
            raise ValueError(f"Nonfinite native pressure drop for {side}")
        fields[f"{side}_dp_pa"] = {
            "source": path, "unit": "Pa", "value": drop, "formula": "p_in - p_out",
            "inputs": [inlet, outlet], "zones": [fields[k]["zone"] for k in (inlet, outlet)],
            "lines": [fields[k]["line"] for k in (inlet, outlet)],
        }
    return {
        "source": path, "state": {k: sample[k] for k in ("iteration", "step", "time_s", "dt_s") if k in sample},
        "fields": fields,
    }


def _error(expected, observed, unit):
    check = {"expected": expected, "observed": observed, "unit": unit}
    if expected is None or observed is None:
        return {**check, "passed": expected is observed, "mode": "availability", "absolute_error": None,
                "relative_error": None, "tolerance": None}
    difference = abs(observed - expected)
    if not isfinite(difference):
        return {**check, "passed": False, "mode": "nonfinite difference", "absolute_error": None,
                "relative_error": None, "tolerance": None}
    rounding = max(ulp(expected), ulp(observed))
    if unit in ("K", "C"):
        mode, tolerance, relative = "absolute temperature", _TEMPERATURE_K, None
        passed = difference <= tolerance + rounding
    elif abs(expected) <= _ZERO[unit]:
        mode, tolerance, relative = "absolute near zero", _ZERO[unit], None
        passed = difference <= tolerance
    else:
        mode, tolerance = "relative", _RELATIVE
        relative = difference / abs(expected)
        passed = (
            isfinite(relative) and difference <= tolerance * abs(expected) + rounding
            and copysign(1.0, expected) == copysign(1.0, observed)
        )
        if not isfinite(relative):
            relative = None
    return {**check, "passed": passed, "mode": mode, "absolute_error": difference,
            "relative_error": relative, "tolerance": tolerance}


def native_reports(run: Verified) -> dict:
    """Reparse the last complete solve and independent G4 native report groups."""
    case = run.case
    terminal = segments(case)[-1]
    solve_path, reopen_path = f"{terminal.directory}/fluent.trn", "reopen/fluent.trn"
    solve, reopen = (_transcript(run, name) for name in (solve_path, reopen_path))
    previous = None
    if isinstance(case.control, TransientControl) and terminal.start:
        previous = next((row["iteration"] for row in reversed(run.residuals) if row.get("step") == terminal.start), None)
    volumes = run.setup.get("geometry", {}).get("volumes_m3")
    _, samples = collector.collect(
        solve, case, run.zones, start=terminal.start, stop=terminal.stop, previous_iteration=previous, volumes_m3=volumes,
    )
    original = samples[-1]
    observed = collector.reopened(reopen, case, run.zones, expected=terminal.stop, volumes_m3=volumes)
    if original != run.samples[-1] or observed != run.g4["sample"]:
        raise ValueError("Native terminal reports disagree with the verified G3 or G4 state")
    specs = _field_specs(run.zones, case.control, nitrogen=is_nitrogen(case))
    solve_report = _snapshot(solve, solve_path, original, specs)
    reopen_report = _snapshot(reopen, reopen_path, observed, specs)
    errors = {
        name: _error(field["value"], reopen_report["fields"][name]["value"], field["unit"])
        for name, field in solve_report["fields"].items()
    }
    return {
        "passed": all(row["passed"] for row in errors.values()), "run_id": run.folder.name,
        "case_sha256": case.sha256, "mesh_sha256": case.mesh.sha256,
        "solve": solve_report, "reopen": reopen_report, "g4_comparison": errors,
        "relative_tolerance": _RELATIVE, "absolute_temperature_tolerance_k": _TEMPERATURE_K,
        "near_zero_absolute_tolerances": _ZERO.copy(),
    }


def _reference_value(record, name, unit):
    if not isinstance(record, dict) or record.get("unit") != unit:
        raise ValueError(f"Incorrect or missing reference unit for {name}; expected {unit}")
    value = record.get("value")
    if type(value) not in (int, float):
        raise ValueError(f"Invalid reference value for {name}")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"Invalid reference value for {name}") from exc
    if not isfinite(value) or (unit == "K" and value <= 0):
        raise ValueError(f"Invalid reference value for {name}")
    if (name.endswith("_m_in") and value <= 0) or (name.endswith("_m_out") and value >= 0):
        raise ValueError(f"Reference mass flow has zero or wrong sign for {name}")
    return value


def _check_independent_native(run, path, text, sample):
    start = re.search(r"(?m)^[ \t]*Transcript Start Time:[^\n]*", text)
    if start is not None and any(
        start[0].strip() in _transcript(run, name)
        for name in ("solve/fluent.trn", "reopen/fluent.trn")
    ):
        raise ValueError("Reference stream has the verified run's native transcript start identity")
    if not any(
        all(sample[name] == current[name] for name in _CORE)
        for current in (run.samples[-1], run.g4["sample"])
    ):
        return
    # Identical raw values can be legitimate for an independent deterministic
    # solve. Require separate verified process provenance to distinguish this
    # from a copied excerpt with insignificant text edits.
    folder = path.resolve().parent.parent
    if path.name != "fluent.trn" or path.parent.name not in ("solve", "reopen") or not (
        folder / "run-manifest.json"
    ).is_file():
        raise ValueError("Identical native reference rows require a separate verified run")
    independent = verified_run(folder)
    if independent.case.sha256 != run.case.sha256 or set(independent.identities).intersection(run.identities):
        raise ValueError("Identical native reference rows lack independent same-case run provenance")


def _worksheet_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate field in manual reference worksheet")
        result[key] = value
    return result


def _finite_worksheet_number(token):
    value = float(token)
    if not isfinite(value):
        raise ValueError("Nonfinite number in manual reference worksheet")
    return value


def _reference_values(run, reference):
    if not isinstance(reference, dict) or reference.get("case_sha256") != run.case.sha256 or (
        reference.get("mesh_sha256") != run.case.mesh.sha256
    ):
        raise ValueError("Reference mesh_sha256 and case_sha256 must match the verified run")
    method = reference.get("method")
    evidence = reference.get("evidence")
    if method not in ("manual-extraction", "native-report") or not isinstance(evidence, dict):
        raise ValueError("Reference requires a documented independent extraction method and evidence")
    filename, expected, description = (evidence.get(key) for key in ("path", "sha256", "description"))
    if not isinstance(filename, (str, Path)) or not isinstance(description, str) or not description.strip():
        raise ValueError("Reference requires an evidence path and independent extraction description")
    path = Path(filename)
    if path.resolve().is_relative_to(run.folder.resolve()) or expected in run.manifest["evidence"].values():
        raise ValueError("Reference reuses evidence from the verified run under review")
    content = _bound_bytes(path, expected)
    if method == "manual-extraction":
        try:
            worksheet = json.loads(
                content.decode("utf-8"), object_pairs_hook=_worksheet_pairs,
                parse_constant=_finite_worksheet_number, parse_float=_finite_worksheet_number,
            )
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("Manual reference evidence must be a UTF-8 JSON worksheet") from exc
        if not isinstance(worksheet, dict) or any(
            worksheet.get(key) != reference.get(key) for key in ("case_sha256", "mesh_sha256")
        ):
            raise ValueError("Manual reference worksheet has different case or mesh identities")
        values = worksheet.get("values")
    else:
        text = content.decode("utf-8", errors="replace").replace("\r\n", "\n")
        sections = _sections(text)
        last = max((i for i, (command, _, _) in enumerate(sections) if command in _SOLVE_COMMANDS), default=-1)
        sample = collector._reports(sections[last + 1:], run.zones, run.case.control,
                                    volumes_m3=run.setup.get("geometry", {}).get("volumes_m3"),
                                    nitrogen=is_nitrogen(run.case))
        _check_independent_native(run, path, text, sample)
        specs = _field_specs(run.zones, run.case.control, nitrogen=is_nitrogen(run.case))
        values = {name: {"value": sample[name], "unit": spec[2]} for name, spec in specs.items()
                  if sample[name] is not None}
    required = set(_CORE)
    if is_nitrogen(run.case):
        required.update(f"{side}_{suffix}" for side in SIDES for suffix in
                        ("h_in","h_out","p_min","p_max","t_min","t_max"))
    if not isinstance(values, dict) or required - values.keys():
        raise ValueError("Reference lacks required port, interface, wall or volume report fields")
    if "values" in reference and reference["values"] != values:
        raise ValueError("Supplied reference values differ from the independent evidence")
    return values


def check_reference(run: Verified, reference: dict) -> dict:
    """Compare a hash-bound external native report or manual JSON worksheet."""
    values = _reference_values(run, reference)
    verified = native_reports(run)
    observed = verified["solve"]["fields"]
    unknown = values.keys() - observed.keys()
    if unknown:
        raise ValueError(f"Unknown reference fields: {sorted(unknown)}")
    checks = {}
    for name, row in values.items():
        unit = observed[name]["unit"]
        expected = _reference_value(row, name, unit)
        checks[name] = _error(expected, observed[name]["value"], unit)
    for side in SIDES:
        inlet, outlet = checks[f"{side}_p_in"]["expected"], checks[f"{side}_p_out"]["expected"]
        name = f"{side}_dp_pa"
        pressure_drop = inlet - outlet
        if not isfinite(pressure_drop):
            raise ValueError(f"Nonfinite reference pressure drop for {side}")
        if name in checks and not _error(pressure_drop, checks[name]["expected"], "Pa")["passed"]:
            raise ValueError(f"Reference pressure drop disagrees with its inlet and outlet for {side}")
        checks[name] = _error(pressure_drop, observed[name]["value"], "Pa")
    return {
        "passed": verified["passed"] and all(row["passed"] for row in checks.values()),
        "case_sha256": verified["case_sha256"], "mesh_sha256": verified["mesh_sha256"],
        "run_id": verified["run_id"], "method": reference["method"],
        "evidence": {**reference["evidence"], "path": str(reference["evidence"]["path"])},
        "relative_tolerance": _RELATIVE, "absolute_temperature_tolerance_k": _TEMPERATURE_K,
        "comparison": checks,
    }
