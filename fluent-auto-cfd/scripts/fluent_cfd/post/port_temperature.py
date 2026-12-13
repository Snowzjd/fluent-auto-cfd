"""Surface statistics for four V221 CHT ports. Never change a source verdict."""
from __future__ import annotations

import json
from math import isfinite, sqrt
from pathlib import Path
import re

from ..config.models import SIDES
from ..mesh_check import _number
from ..monitoring.conservation import _rounding
from ..physics.zone_mapping import _name
from ..results import digest, hashes, read_bound
from . import cell_reference as ref
from .field_reader import _verified_files
from .port_flux import _NITROGEN_SCHEMA, _require_nitrogen_ports, _specs, _worker, port_balance

_SCHEMA = "fluent-auto-cfd/port-temperature-v1"
_ROLES = ("inlet", "outlet")
_OVERLAP = ("zone", "zone_id", "face_count", "face_ids", "mass_inward_kg_s",
            "t_abs_k", "t_forward_k", "t_reverse_k", "reverse_mass_fraction", "reverse_faces")
# 8 significant printed digits plus a small absolute floor for double-precision reductions.
# The native Standard Deviation counts each mesh face once, without area weighting.
_SPECS = (
    ("area_m2", "area", "", "Area [m^2]", "m^2", 1e-18),
    ("temperature_area_k", "area-weighted-avg", "Area-Weighted Average", "Static Temperature [K]", "K", 1e-9),
    ("t_abs_k", "mass-weighted-avg", "Mass-Weighted Average", "Static Temperature [K]", "K", 1e-9),
    ("temperature_facet_std_k", "standard-deviation", "Standard Deviation", "Static Temperature [K]", "K", 1e-9),
    ("uniformity_area", "uniformity-index-area-weighted", "Uniformity Index Area-Wt.", "Static Temperature", "1", 1e-12),
)


def _nitrogen_rows(original, mesh, zones):
    """Reuse the original face reduction without evaluating the water enthalpy law."""
    _require_nitrogen_ports(original)
    rows = {}
    for side in SIDES:
        for role in _ROLES:
            port = original[side][role]
            name = zones[side][role]
            expected = mesh["zones"][name]
            n = port["face_count"]
            if (port["zone"] != name or port["zone_id"] != expected["id"] or n != expected["count"]
                    or type(n) is not int or n < 1 or name in rows):
                raise ValueError("Inconsistent nitrogen port census")
            row = {k: port[k] for k in (*_OVERLAP, "area_m2", "temperature_area_k", "temperature_area_std_k",
                                         "temperature_area_mad_k", "uniformity_area", "temperature_min_k",
                                         "temperature_max_k", "temperature_facet_std_k", "temperature_forward_std_k",
                                         "reverse_area_fraction", "t_signed_k")}
            row["temperature_facet_sample_std_k"] = (
                row["temperature_facet_std_k"] * sqrt(n / (n-1)) if n > 1 else None)
            rows[name] = row
    return rows


def port_temperature(directory: Path) -> dict:
    """Reconstruct native polygon areas and independently bind signed port diagnostics."""
    folder = Path(directory).absolute()
    original = port_balance(folder)
    pinned = original["evidence_sha256"]
    def source(name):
        return json.loads(read_bound(folder / name, pinned[name]))
    mesh = source("mesh-audit.json")["mesh"]
    zones = source("zones.json")
    files = original["native_files"]
    _verified_files(folder / "results", files)
    nitrogen = original["schema"] == _NITROGEN_SCHEMA
    if nitrogen:
        rows = _nitrogen_rows(original, mesh, zones)
    else:
        owners = source("solve/readback.json")["owners"]
        rows = _worker(folder / "results", files, _specs(mesh, zones, owners), temperature=True)
    _verified_files(folder / "results", files)
    if hashes(folder, *pinned) != pinned:
        raise ValueError("Source archive changed during port-temperature analysis")
    result = {key: original[key] for key in (
        "run_id", "source_status", "diagnostic_only", "verdict_changed", "iteration", "case_sha256",
        "mesh_sha256", "solver_sha256", "native_files", "evidence_sha256", "backend_sha256", "failed_checks",
    )}
    result.update(schema=_SCHEMA, cell_count=mesh["cell_count"])
    if nitrogen:
        result.update(fluid="scn2", port_audit_schema=original["schema"],
                      operating_pressure_pa=original["operating_pressure_pa"],
                      table_interval_k=original["table_interval_k"], qualified=original["qualified"],
                      checks=original["checks"])
    for side in SIDES:
        result[side] = {}
        for role in _ROLES:
            row, check = rows[zones[side][role]], original[side][role]
            if any(row[k] != check[k] for k in _OVERLAP):
                raise ValueError(f"Port identity, temperature or directional flux changed: {side}/{role}")
            result[side][role] = {**row, "native": check["native"]}
    result["definitions"] = [
        "Native CFF polygon areas and SV_T in K. Area dispersion is a population standard deviation.",
        "V221 Standard Deviation uses equal face weights with divisor N. Its N-1 counterpart is separate.",
        "Area uniformity = 1 - sum(A*abs(T-T_area))/(2*abs(T_area)*sum(A)). It depends on absolute temperature.",
        "T_abs weights by absolute mass flow. Forward flow enters at an inlet and leaves at an outlet.",
        "Reverse area includes all faces in its denominator. Reverse mass uses total absolute mass flow.",
        "Final saved steady fields only. No performance threshold is inferred from these statistics.",
    ]
    json.dumps(result, allow_nan=False)
    return result


def _request(folder, data=None):
    data = port_temperature(folder) if data is None else data
    base = ref._identity(folder, data, schema=_SCHEMA)
    plans, seen = [], set()
    for side in SIDES:
        for role in _ROLES:
            port = data[side][role]
            zone = _name(port["zone"])
            if zone.casefold() in seen | {"net"}:
                raise ValueError("Duplicate or reserved port zone name")
            seen.add(zone.casefold())
            for key, action, caption, heading, unit, floor in _SPECS:
                field = "" if action == "area" else " temperature"
                plans.append({
                    "side": side, "role": role, "zone": zone, "metric": key,
                    "offline": _number(port[key], key), "caption": caption, "heading": heading,
                    "unit": unit, "floor": floor,
                    "command": f"/report/surface-integrals/{action} {zone} (){field} no",
                })
    return {**base, "port_temperature": True, "reports": plans,
            "tolerance": "Half of last printed digit at 8 significant digits times 1.00001, or absolute floor."}


def _parse(text, request):
    text = text.replace("\r\n", "\n")
    hits = list(ref._PROMPT.finditer(text))
    plans = request["reports"]
    if (len(plans) != 20 or len(hits) != len(plans)+2
            or re.search(r"(?m)^\s*iter\s+continuity\b", text)
            or not re.fullmatch(re.escape(ref._READ) + r'(?:[ \t]*Fast-loading "[^"\n]+")?[ \t]*', hits[0][1])
            or not re.fullmatch(r"/exit(?:[ \t]+Transcript Stop Time:.*)?[ \t]*", hits[-1][1])):
        raise ValueError("Unexpected native port session bounds, iterations or command count")
    result = []
    for hit, following, spec in zip(hits[1:-1], hits[2:], plans, strict=True):
        if not hit[0].startswith("> ") or " ".join(hit[1].split()) != spec["command"]:
            raise ValueError("Unexpected or reordered native port command")
        body = text[hit.end():following.start()]
        first = 1 + text.count("\n", 0, hit.end())
        lines = [(n, " ".join(line.split())) for n, line in enumerate(body.splitlines(), first) if line.strip()]
        headers = [value for value in (spec["caption"], spec["heading"]) if value]
        if (len(lines) != len(headers)+2 or [s for _, s in lines[:-2]] != headers
                or not ref._SEPARATOR.fullmatch(lines[-2][1])):
            raise ValueError("Unexpected native port table, row count or units")
        row = ref._ROW.fullmatch(lines[-1][1])
        if not row or row[1] != spec["zone"]:
            raise ValueError("Unexpected native port identity")
        native = _number(row[2], spec["metric"])
        if (native < 0 or (spec["metric"] == "uniformity_area" and native > 1)
                or (native == 0 and spec["metric"] not in ("uniformity_area", "temperature_facet_std_k"))):
            raise ValueError("Invalid native port reading")
        error = abs(native - spec["offline"])
        limit = max(spec["floor"], _rounding(native) * 1.00001)
        if not isfinite(error):
            raise ValueError("Nonfinite native port error")
        result.append({**spec, "native": native, "native_line": lines[-1][0], "raw": row[2],
                       "absolute_error": error, "limit": limit, "passed": error <= limit})
    return result


def compare_temperature(directory, output, *, exe=None):
    """Only this explicit entry point may start V221, using private read-only copies."""
    return ref._compare_reference(directory, output, _request, _parse, exe=exe)


def replay_temperature(directory, comparison):
    """Rebuild statistics and compare the saved reads without a Solver."""
    return ref._replay_reference(directory, comparison, _request, _parse)


def temperature_report(directory, comparison=None):
    """Return the bound offline inputs for a reproducible HTML and JSON report."""
    folder = Path(directory).absolute()
    data = port_temperature(folder)
    if comparison is None:
        return data, None
    out = Path(comparison).resolve(strict=True)
    identity = digest(out / "comparison.json")
    def request_for(source):
        if source != folder:
            raise ValueError("Changed port-temperature source")
        return _request(source, data)
    ref._replay_reference(folder, out, request_for, _parse)
    return data, json.loads(read_bound(out / "comparison.json", identity))


def cancellation_examples(data, comparison):
    """Demonstrate possible subtractive cancellation without reversing any strict mismatch.

    Only use exactly isothermal CFF faces. A sequential, uncentered sum of
    squares is an illustrative calculation, not an assertion about Solver source code.
    """
    from math import sqrt
    examples = []
    for row in comparison["comparisons"]:
        if row["passed"] or row["metric"] != "temperature_facet_std_k":
            continue
        port = data[row["side"]][row["role"]]
        t, count = port["temperature_min_k"], port["face_count"]
        if (t != port["temperature_max_k"] or row["offline"] != 0
                or type(count) is not int or not 1 <= count <= 1_000_000):
            continue
        total = square = 0.
        for _ in range(count):
            total += t
            square += t*t
        naive = sqrt(max(0., square/count-(total/count)**2))
        examples.append({"side": row["side"], "role": row["role"], "face_count": count,
                         "constant_k": t, "centered_std_k": 0., "uncentered_std_k": naive,
                         "native_k": row["native"], "matches_native_print": (
                             abs(naive - row["native"]) <= _rounding(row["native"])*1.00001)})
    return examples
