"""Deterministic, closed V221 journals for a protected existing case."""

from __future__ import annotations

import re

from . import pseudo
from .caseio import open_ports
from .model import Control

_HEADER = ["/file/set-batch-options no yes no", "/file/start-transcript fluent.trn"]
_MESH = ["/mesh/check-verbosity 2", "/mesh/check", "/mesh/quality", "/define/boundary-conditions/list-zones"]
_ALLOWED_INPUT = re.compile(r"^\.\./(?:input/source\.cas(?:\.h5)?|part-[0-9]{4}/final\.cas\.h5)$")
_CLOCK = "(rpgetvar 'flow-time) (rpgetvar 'time-step) (rpgetvar 'physical-time-step)"


CLOCK_FORMAT = "scheme-readable"


def _clock(label):
    # Fluent V221 displays only eight significant digits with ~a. Scheme's
    # readable representation retains sub-step precision at large times.
    return f'(format #t "CFDW_{label} ~s ~a ~s~%" {_CLOCK})'


def legacy_clock_text(text):
    """Recreate the old clock markers only when replaying a pre-marker archive."""
    for label in ("START", "END", "SAVED"):
        marker = _clock(label)
        text = text.replace(marker, marker.replace("~s ~a ~s", "~a ~a ~a"))
    return text


def _read(info, path, data):
    if not _ALLOWED_INPUT.fullmatch(path):
        raise ValueError("Unsafe internal restart path")
    lines = [*_HEADER]
    if info["udf"]:
        lines.append("/define/user-defined/use-built-in-compiler? yes")
        # V221 changes directory to the Case location during UDF auto-compilation.
        path = "restart.cas.h5" if path.endswith(".h5") else "restart.cas"
    lines.append(f'/file/read-case{"-data" if data else ""} "{path}"')
    return lines


def _reports(info):
    phase = info["phases"]
    if phase:
        ids = [1, phase["liquid_id"], phase["vapor_id"]]
        if any(type(i) is not int or i < 1 or i > 256 for i in ids) or len(set(ids)) != 3:
            raise ValueError("Invalid phase IDs")
        names = ["mixture", phase["liquid"], phase["vapor"]]
        if len(set(names)) != 3 or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:-]{0,75}", n) for n in names):
            raise ValueError("Invalid phase names")
        result = [f"/report/fluxes/mass-flow {n} yes no" for n in names] + [
            "/report/fluxes/heat-transfer mixture yes no"
        ]
        if phase.get("mechanism") == "eulerian-boiling":
            for zone in open_ports(info)[:12]:
                if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.:-]{0,75}", zone):
                    raise ValueError("Unusable surface name")
                result.append(f"/report/surface-integrals/area-weighted-avg {zone} () mixture pressure no")
                result.extend(
                    f"/report/surface-integrals/mass-weighted-avg {zone} () {name} temperature no"
                    for name in names[1:]
                )
        return result
    result = ["/report/fluxes/mass-flow yes no"]
    if info["energy"]:
        result.append("/report/fluxes/heat-transfer yes no")
    for name in open_ports(info)[:12]:
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.:-]{0,75}", name):
            raise ValueError("Unusable surface name")
        result.append(f"/report/surface-integrals/area-weighted-avg {name} () pressure no")
        if info["energy"]:
            result.append(f"/report/surface-integrals/mass-weighted-avg {name} () temperature no")
    return result


def _validate(lines):
    for line in lines:
        if "\n" in line or "\r" in line or not line.isascii():
            raise ValueError("Journal lines must be self-contained ASCII")
        if (
            any(
                x in line
                for x in (
                    "!",
                    "/define/boundary-conditions/",
                    "/mesh/",
                    "/define/materials",
                    "/define/operating-conditions",
                )
            )
            and line not in _MESH
        ):
            raise ValueError("Protected model command")
    return "\n".join([*lines, "/exit yes", ""])


def solve(info, plan, control: Control, *, source: str, count: int) -> str:
    first = source.startswith("../input/")
    transient = plan["mode"] == "transient"
    if info["blocked"]:
        raise ValueError("Unsupported Case")
    if type(count) is not int or not 1 <= count <= plan["checkpoint"]:
        raise ValueError("Invalid segment count")
    if not transient and control.subdivisions != 1:
        raise ValueError("Steady segments cannot use time subdivisions")
    lines = _read(info, source, not first or plan["initialize"] is None)
    if first:
        if info["format"] == "legacy":
            lines.append("/file/write-case baseline.cas.h5")
        lines.extend(_MESH)
        if plan["convert"]:
            lines.append("/define/models/unsteady-1st-order? yes")
    pseudo.validate(info, plan, control)
    if control.pseudo_scale is not None:
        option = plan["pseudo_time"]["length_option"]
        lines.append(
            f"/solve/set/pseudo-time-method/global-time-step-settings yes {option} {control.pseudo_scale:.16g}"
        )
    if control.pressure is not None:
        lines.append(f"/solve/set/under-relaxation/pressure {control.pressure:.15g}")
    if control.momentum is not None:
        lines.append(f"/solve/set/under-relaxation/mom {control.momentum:.15g}")
    if transient:
        lines.append(f"/solve/set/time-step {plan['dt'] / control.subdivisions:.16g}")
    if first and plan["initialize"]:
        lines.append(
            "/solve/initialize/hyb-initialization"
            if plan["initialize"] == "hybrid"
            else "/solve/initialize/initialize-flow"
        )
    if first:
        lines.extend(["/report/summary no", "/file/write-case-data initial.cas.h5"])
    lines.extend(
        [
            _clock("START"),
            "(define (cfdw-report)",
            '  (format #t "CFDW_FLUX~%")',
            *[f'  (ti-menu-load-string "{cmd}")' for cmd in _reports(info)],
            "  " + _clock("END") + ")",
        ]
    )
    # Each command has trusted numeric inputs. The pause boundary is a complete
    # nominal interval so an adapted restart always retains the intended horizon.
    for offset in range(0, count, plan["every"]):
        n = min(plan["every"], count - offset)
        lines.append("(begin" if offset == 0 else '(if (not (file-exists? "pause.req")) (begin')
        for sub in range(control.subdivisions):
            lines.append(f'  (format #t "CFDW_BEGIN {offset} {n} {sub + 1}~%")')
            step = f"/solve/dual-time-iterate 1 {control.inner}" if transient else f"/solve/iterate {n}"
            lines.append(f'  (ti-menu-load-string "{step}")')
            lines.append("  (cfdw-report)")
        lines.append(")" if offset == 0 else "))")
    lines.extend(["/file/write-case-data final.cas.h5", _clock("SAVED")])
    return _validate(lines)


def reopen(info, source: str) -> str:
    lines = _read(info, source, True)
    lines.extend(
        [
            _clock("START"),
            '(format #t "CFDW_FLUX~%")',
            *_reports(info),
            _clock("END"),
            "/file/write-case-data readback.cas.h5",
            _clock("SAVED"),
        ]
    )
    return _validate(lines)
