"""Parse only bounded solve and native report sections emitted by our journals."""

from __future__ import annotations

import math
import re
from pathlib import Path

from ..results import read
from .storage import read_json

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?"
_HEADER = re.compile(r"^\s*iter\s+(.+?)\s+time/iter\s*$", re.IGNORECASE)
_ERROR = re.compile(
    r"(?im)^\s*(?:Error(?: at [^:\n]+)?:|Fatal Error|Invalid command|"
    r"negative volume|License checkout failed|ERROR:|Invalid selection|Error Object:|"
    r"unbound variable|Invalid argument|Error at Node|Error at host)"
    r"[^\n]*|Please answer y\[es\]"
)
_NUMERICAL = re.compile(
    r"(?im)(?:Divergence detected|Floating point exception|"
    r"temperature limited to|AMG solver divergence|solution diverged)[^\n]*"
)
_WARN = re.compile(r"(?im)^\s*warning:\s*(.+)$")
_CLOCK = re.compile(rf"(?m)^CFDW_(START|END|SAVED) ({_NUMBER}) (\d+) ({_NUMBER})\s*$")
_BEGIN = re.compile(r"(?m)^CFDW_BEGIN (\d+) (\d+) (\d+)\s*$")
_FLUX = re.compile(r"(?m)^CFDW_FLUX\s*$")


class NumericalError(ValueError):
    """A bounded rollback may be attempted for this category alone."""


class ReopenFluxError(ValueError):
    """All reports parsed successfully, but external mass terms exceeded their limits."""

    def __init__(self, report, exceeded):
        super().__init__("Independent reopen boundary flux differs: " + ", ".join(exceeded))
        self.report = report
        self.exceeded = exceeded


def _num(value):
    if not re.fullmatch(_NUMBER, value):
        raise ValueError(f"Invalid native numeric token {value[:32]}")
    x = float(value.replace("D", "E").replace("d", "e"))
    if not math.isfinite(x):
        raise NumericalError("Nonfinite native scalar")
    return x


def _close(x, y, *, rel=1e-9, absolute=1e-15):
    return math.isclose(x, y, rel_tol=rel, abs_tol=absolute)


def session(folder: Path, version: str, info: dict, *, experimental: bool):
    receipt = read_json(folder / "execution.json")
    if receipt["returncode"] != 0 or receipt.get("error") or receipt.get("cleanup_verified") is not True:
        raise ValueError("Unverified solver exit or cleanup")
    text = read(folder / "fluent.trn")
    console = read(folder / "console.log")
    cortex = re.findall(r"(?m)^Cortex Process ID:[ \t]*(\d+)[ \t]*$", text)
    build = re.findall(r"Build Id:\s*(\d+)\b", text)
    if (
        len(cortex) != 1
        or receipt["root_identity"] not in receipt["observed_processes"]
        or int(cortex[0]) not in {i["pid"] for i in receipt["observed_processes"]}
        or not re.search(r"(?im)^> /exit\b", text)
        or "Transcript Stop Time:" not in text
        or not build
        or not re.search(r"Welcome to (?:ANSYS )?Fluent", console, re.IGNORECASE)
    ):
        raise ValueError("Missing Fluent startup, Cortex, build or normal exit evidence")
    if not experimental and (
        version != "V221" or build[0] != "10213" or "Welcome to ANSYS Fluent 2022 R1" not in console
    ):
        raise ValueError("Unexpected Fluent version or build")
    if info["udf"]:
        library = info["udf"]["library"]
        if not re.search(r"Opening library [^\n]*\b" + re.escape(library) + r'".*Done\.', text):
            raise ValueError("The declared UDF library did not load")
    if m := _NUMERICAL.search(text):
        raise NumericalError(m[0].strip()[:200])
    if m := _ERROR.search(text):
        raise ValueError("Fluent rejected a command: " + m[0].strip()[:200])
    warnings = []
    for w in _WARN.findall(text):
        warning = w.strip()
        if re.fullmatch(
            r"reading \d+ partition grid onto \d+ compute node machine\.", warning, re.IGNORECASE
        ):
            warnings.append("repartition")
        elif warning == "Display of periodic shadow zones (beta feature) cannot be disabled.":
            warnings.append("periodic-shadow-display")
        elif (
            warning == "property-info: unknown property: dual-electric-conductivity"
            and info["phases"]
            and not info["blocked"]
        ):
            # V221 can emit this while reading an unenergized dormant property.
            # Active electrical models are refused; the full material hash is checked.
            warnings.append("unused-dual-electric-conductivity")
        else:
            raise ValueError("Fluent warning requires review: " + warning[:200])
    if re.search(r"(?im)^\s*Reversed flow on \d+ faces? of", text):
        warnings.append("reversed-flow")
    return text, {
        "version": version,
        "build": int(build[0]),
        "cleanup_verified": True,
        "warnings": sorted(set(warnings)),
    }


def grid(text):
    def value(pattern):
        m = re.findall(pattern + rf"\s*({_NUMBER})", text, re.MULTILINE | re.IGNORECASE)
        if len(m) != 1 or _num(m[0]) <= 0:
            raise ValueError(f"Missing, duplicate or invalid mesh quantity: {pattern}")
        return _num(m[0])

    if "/mesh/check" not in text or re.search(r"(?im)^\s*(?:failed|negative volume)\b", text):
        raise ValueError("Unsuccessful native mesh check")
    return {
        "min_volume": value(r"^\s*minimum volume \(.+?\):"),
        "min_face_measure": value(r"^\s*minimum face area \(.+?\):"),
        "min_orthogonal_quality": value(r"^\s*minimum orthogonal quality\s*="),
        "max_aspect_ratio": value(r"^\s*maximum aspect ratio\s*="),
    }


def residuals(text, *, after=-1):
    labels = []
    rows = []
    for line in text.splitlines():
        if m := _HEADER.fullmatch(line):
            labels = m[1].lower().split()
            if (
                len(labels) > 128
                or len(labels) != len(set(labels))
                or any(not re.fullmatch(r"[a-z0-9][a-z0-9_./:-]{0,74}", k) for k in labels)
            ):
                raise ValueError("Ambiguous residual header")
            continue
        if not labels or not re.match(r"^\s*\d+\s+", line):
            continue
        parts = line.split()
        if len(parts) < len(labels) + 1 or not re.search(r"\b\d+:\d+:\d+\b", line):
            continue
        if any(v.lower() in ("nan", "-nan", "inf", "-inf") for v in parts):
            raise NumericalError("Nonfinite residual")
        iteration = int(parts[0])
        values = [_num(v) for v in parts[1 : 1 + len(labels)]]
        if min(values) < 0 or max(values) > 1e12:
            raise NumericalError("Unbounded or negative residual")
        if iteration > after:
            if rows and iteration != rows[-1]["iteration"] + 1:
                raise ValueError("Residual reporting must provide one row per iteration")
            rows.append({"iteration": iteration, "residuals": dict(zip(labels, values))})
    return rows


def _fluxes(text, label, unit):
    pattern = rf"(?m)^[ \t]*{label}[ \t]+[\[(]{re.escape(unit)}[\])][ \t]*$"
    values = []
    matches = list(re.finditer(pattern, text))
    for m in matches:
        group = {}
        for line in text[m.end() :].splitlines():
            if not line.strip() or re.fullmatch(r"[- \t]+", line):
                continue
            parts = line.split()
            if len(parts) != 2 or parts[0] in group:
                raise ValueError("Invalid or duplicate boundary flux")
            group[parts[0]] = _num(parts[1])
            if parts[0] == "Net":
                break
        if "Net" not in group:
            raise ValueError("Missing native Net flux")
        values.append(group)
    return values


def _surface(text, label, unit):
    matched = re.findall(
        rf"(?m)^[ \t]*{label}\s+[\[(]{unit}[\])]\s*\n[- \t]+\n"
        rf"[ \t]*([^ \t\n]+)[ \t]+({_NUMBER})[ \t]*$",
        text,
    )
    values = {name: _num(value) for name, value in matched}
    if len(values) != len(matched):
        raise ValueError("Duplicate surface report")
    return values


def _eulerian_ports(text, info, masses, ports):
    """Keep phase identity and omit undefined zero-flow temperatures."""
    result = {}
    for index, key in enumerate(("mixture", "liquid", "vapor")):
        phase = "mixture" if not index else info["phases"][key]
        label = "Mass-Weighted Average" if index else "Area-Weighted Average"
        field = "Static Temperature" if index else "Static Pressure"
        heading = re.escape(phase) + r"[ \t]*\n[ \t]*" + label + r"[ \t]*\n[ \t]*" + field
        rows = _surface(text, heading, "K" if index else "Pa")
        if set(rows) != set(ports):
            raise ValueError(f"Missing or unexpected {key} surface report")
        if index:
            rows = {z: value for z, value in rows.items() if abs(masses[index][z]) > 1e-15}
            if any(value <= 0 for value in rows.values()):
                raise ValueError("Nonpositive temperature at a flowing phase port")
        result[key + "_temperature_k" if index else "pressure_pa"] = rows
    return result


def flux(text, info):
    masses = _fluxes(text, "Mass Flow Rate", "kg/s")
    mp = info["phases"]
    if len(masses) != (3 if mp else 1):
        raise ValueError("Missing or duplicated phase mass reports")
    from .caseio import open_ports

    ports = open_ports(info)
    allowed = {z["name"] for z in info["zones"]} | {"Net"}
    if any(set(g) - allowed or set(ports) - set(g) for g in masses):
        raise ValueError("Mass report and original Case zones disagree")
    external = {z["name"] for z in info["zones"] if z["kind"] not in ("interior", "fluid", "solid")}
    for group in masses:
        boundary = [v for k, v in group.items() if k in external]
        if abs(math.fsum(boundary) - group["Net"]) > 1e-6 * max(math.fsum(map(abs, boundary)), 1e-18):
            raise ValueError("Inconsistent mass Net and signed external boundaries")
    net = masses[0]["Net"]
    scale = 0.5 * sum(abs(masses[0][z]) for z in ports)
    result = {
        "mass_kg_s": masses[0],
        "mass_scale_kg_s": scale,
        "net_fraction": abs(net) / scale if scale > 0 else None,
    }
    if mp:
        headings = re.findall(r"(?m)^[ \t]*([^ \t\n]+)[ \t]*\n[ \t]*Mass Flow Rate[ \t]+[\[(]kg/s", text)
        if headings != ["mixture", mp["liquid"], mp["vapor"]]:
            raise ValueError("Phase mass report order or domain identity differs from Case")
        result.update(liquid_kg_s=masses[1], vapor_kg_s=masses[2])
        heat = _fluxes(text, "Total Heat Transfer Rate", "W")
        if len(heat) != 1 or set(ports) - set(heat[0]):
            raise ValueError("Missing mixture heat report")
        result["heat_w"] = heat[0]
        for z in ports:
            total = masses[0][z]
            a, b = masses[1][z], masses[2][z]
            if abs(total - a - b) > 1e-6 * max(abs(total), abs(a), abs(b), 1e-14):
                raise ValueError("Boundary phase mass flows do not sum to mixture")
        if ports and mp.get("mechanism") == "eulerian-boiling":
            result.update(_eulerian_ports(text, info, masses, ports[:12]))
        return result
    if info["energy"]:
        heat = _fluxes(text, "Total Heat Transfer Rate", "W")
        if len(heat) != 1 or set(ports) - set(heat[0]):
            raise ValueError("Missing native heat report")
        result["heat_w"] = heat[0]
    if ports:
        reports = [("pressure_pa", "Static Pressure", "Pa")]
        if info["energy"]:
            reports.append(("temperature_k", "Static Temperature", "K"))
        for key, label, unit in reports:
            values = _surface(text, label, unit)
            if set(values) != set(ports[:12]):
                raise ValueError(f"Missing {key} reports")
            result[key] = values
    return result


def _read_clock(match):
    return {"time_s": _num(match[2]), "step": int(match[3]), "dt": _num(match[4])}


def same_clock(first, second):
    return first["step"] == second["step"] and _close(first["time_s"], second["time_s"])


def parse(text, info, req, plan, control, initial, final, *, count, paused=False):
    from .model import target_ratio

    begins = list(_BEGIN.finditer(text))
    clocks = list(_CLOCK.finditer(text))
    reports = list(_FLUX.finditer(text))
    if (
        not begins
        or len(reports) != len(begins)
        or [m[1] for m in clocks] != ["START"] + ["END"] * len(begins) + ["SAVED"]
    ):
        raise ValueError("Incomplete solver markers")
    first = _read_clock(clocks[0])
    saved = _read_clock(clocks[-1])
    if not same_clock(first, initial) or not same_clock(saved, final):
        raise ValueError("Native clock disagrees with Data file")
    transient = plan["mode"] == "transient"
    dt = plan["dt"] / control.subdivisions if transient else 0.0
    prev = initial["iteration"]
    records = []
    rows = []
    done = 0
    issued = 0
    for i, (begin, report, end) in enumerate(zip(begins, reports, clocks[1:-1], strict=True)):
        offset, n, sub = map(int, begin.groups())
        # /solve/iterate can stop before n when the Case's own convergence
        # criteria are met. Journal offsets count commands issued, while the
        # progress receipt counts only observed iterations saved to Data.
        if (
            issued >= count
            or (offset, n, sub) != (issued, min(plan["every"], count - issued), i % control.subdivisions + 1)
            or not clocks[i].end() <= begin.start() < report.start() < end.start()
        ):
            raise ValueError("Unexpected step order")
        section = text[begin.end() : report.start()]
        inner = residuals(section, after=prev)
        if not inner or inner[0]["iteration"] != prev + 1:
            raise ValueError("Missing solve residuals")
        prev = inner[-1]["iteration"]
        converged = bool(re.search(rf"(?m)^!\s*{prev}\s+solution is converged", section))
        if len(inner) > (control.inner if transient else n) or (
            len(inner) < (control.inner if transient else n) and not converged
        ):
            raise ValueError("Incomplete iteration history without a convergence marker")
        last = inner[-1]
        if info["energy"] and not any(k.startswith("energy") for k in last["residuals"]):
            raise ValueError("Missing energy residual")
        clock = _read_clock(end)
        if transient:
            if (
                clock["step"] != first["step"] + i + 1
                or not _close(clock["dt"], dt)
                or not _close(clock["time_s"], first["time_s"] + (i + 1) * dt)
            ):
                raise ValueError("Physical time target or advancement mismatch")
        elif not same_clock(first, clock):
            raise ValueError("Unexpected steady physical time advancement")
        if sub == control.subdivisions:
            issued += n
            done += n if transient else len(inner)
        cfl = re.findall(rf"(?im)^\s*Global Courant Number [^\n]*?:\s*({_NUMBER})", section)
        records.append(
            {
                **clock,
                **last,
                "inner_iterations": len(inner),
                "native_converged": converged,
                "residual_max_ratio": target_ratio(req, last["residuals"]),
                "courant_max": max(map(_num, cfl)) if cfl else None,
                **flux(text[report.end() : end.start()], info),
            }
        )
        rows.extend({**row, "time_s": clock["time_s"], "step": clock["step"]} for row in inner)
    if not same_clock(saved, records[-1]) or prev != final["iteration"]:
        raise ValueError("Saved Data does not match the final iteration")
    if (issued != count and not paused) or len(begins) % control.subdivisions:
        raise ValueError("Solver stopped before the requested checkpoint")
    return {
        "completed": done,
        "rows": rows,
        "records": records,
        "native_early_stop": done < issued and not paused,
    }


def parse_reopen(text, info, final, record):
    clocks = list(_CLOCK.finditer(text))
    reports = list(_FLUX.finditer(text))
    if [m[1] for m in clocks] != ["START", "END", "SAVED"] or len(reports) != 1:
        raise ValueError("Incomplete reopen markers")
    if not all(same_clock(_read_clock(c), final) for c in clocks):
        raise ValueError("Independent reopen advanced time")
    result = flux(text[reports[0].end() : clocks[1].start()], info)
    interior = {z["name"] for z in info["zones"] if z["kind"] == "interior"}
    external_scale = sum(abs(v) for k, v in record["mass_kg_s"].items() if k not in interior | {"Net"})
    changes = {}
    exceeded = {}
    for key, fields in result.items():
        if not isinstance(fields, dict):
            continue
        if set(fields) != set(record[key]):
            raise ValueError(f"Independent reopen report differs: {key}")
        if info["phases"] and key.endswith("_kg_s"):
            # Reconstructed interior fluxes are not boundary flow. Test all
            # signed external rows and the Net against the same total mixture
            # throughput. A near-zero outlet cannot be its own error scale.
            deltas = {name: abs(value - record[key][name]) for name, value in fields.items()}
            limit = max(1e-12, 2e-6 * external_scale)
            bad = [k for k, v in deltas.items() if k not in interior and v > limit]
            if bad:
                exceeded[key] = sorted(bad)
            changes[key] = {
                "absolute_deltas_kg_s": deltas,
                "mixture_scale_kg_s": external_scale,
                "external_tolerance_kg_s": limit,
                "diagnostic_only_interiors": sorted(interior & deltas.keys()),
            }
        elif any(not _close(v, record[key][k], rel=2e-6, absolute=1e-10) for k, v in fields.items()):
            raise ValueError(f"Independent reopen report differs: {key}")
    if changes:
        result["reconstructed_fluxes"] = changes
    if exceeded:
        raise ReopenFluxError(result, exceeded)
    return result
