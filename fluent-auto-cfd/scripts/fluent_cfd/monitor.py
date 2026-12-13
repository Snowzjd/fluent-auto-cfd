"""Parse V221 double-pipe residuals and signed native engineering reports."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
import math
import re


_COMMAND = re.compile(r"(?m)^>[ \t]*(/[^\s]+)(?:[ \t]+([^\r\n]*))?[ \t]*$")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_PORTS = {
    "inner_fluid_inlet": ("hot", "in"), "inner_fluid_outlet": ("hot", "out"),
    "annulus_fluid_inlet": ("cold", "in"), "annulus_fluid_outlet": ("cold", "out"),
}
_WALLS = (
    "inner_tube_interface", "inner_tube_interface-shadow",
    "outer_tube_interface", "outer_tube_interface-shadow",
    "walls_annulus_fluid", "exterior:tube_wall",
)
_FLUX_ZONES = (*_PORTS, *_WALLS)


def _sections(text):
    if not isinstance(text, str) or not text:
        raise ValueError("missing Fluent transcript")
    matches = list(_COMMAND.finditer(text))
    return [(m.group(1).lower(), (m.group(2) or "").strip(),
             text[m.end():matches[i + 1].start() if i + 1 < len(matches) else len(text)])
            for i, m in enumerate(matches)]


def _value(text, name):
    # Match the whole token so NaN, Inf and corrupt values cannot be ignored.
    matches = re.findall(rf"(?m)^[ \t]*{re.escape(name)}[ \t]+(\S+)[ \t]*$", text)
    if len(matches) != 1:
        raise ValueError(f"missing or duplicate native report for {name}")
    if not re.fullmatch(_NUMBER, matches[0]):
        raise ValueError(f"invalid native value for {name}")
    value = float(matches[0])
    if not math.isfinite(value):
        raise ValueError(f"nonfinite native value for {name}")
    return value


def _flux_value(body, name, quantity):
    matches = re.findall(rf"(?m)^[ \t]*{re.escape(name)}(?=[ \t]|$)([^\r\n]*)$", body)
    if len(matches) != 1:
        raise ValueError(f"Missing or duplicate native {quantity} report row for {name}")
    token = matches[0].strip(" \t")
    if not re.fullmatch(_NUMBER, token):
        raise ValueError(f"Invalid native {quantity} value for {name}")
    try:
        value = Decimal(token)
    except InvalidOperation as error:
        raise ValueError(f"Invalid native {quantity} value for {name}") from error
    rate = float(value)
    if not math.isfinite(rate) or (not rate and not value.is_zero()):
        raise ValueError(f"Native {quantity} value for {name} is outside the floating-point range")
    return value


def _check_flux_net(body, rates, quantity):
    net = _flux_value(body, "Net", quantity)
    terms = [rate for rate in (*rates, net.copy_negate()) if not rate.is_zero()]
    if not terms:
        return
    # V221 uses eight significant digits. Include the Net row's own half-unit.
    half_units = [Decimal((0, (5,), rate.adjusted() - 8)) for rate in terms]
    highest = max(rate.adjusted() for rate in terms)
    lowest = min(rate.as_tuple().exponent for rate in (*terms, *half_units))
    with localcontext() as context:
        context.prec = highest - lowest + 1 + len(str(len(terms)))
        if abs(sum(terms)) > sum(half_units):
            raise ValueError(f"Native {quantity} Net disagrees with the signed sum of boundary rows")


def _boundary_fluxes(body, zones, quantity, *, walls=()):
    rates = {zone: _flux_value(body, zone, quantity) for zone in zones}
    for wall in walls:
        if not rates[wall].is_zero():
            raise ValueError(f"Native {quantity} for wall {wall} must be zero")
    _check_flux_net(body, rates.values(), quantity)
    return {zone: float(rate) for zone, rate in rates.items()}


def _has_header(body, name, unit):
    """Require one complete native quantity/unit heading on its own line."""
    words = r"[ \t]+".join(map(re.escape, name.split()))
    pattern = rf"^[ \t]*{words}[ \t]+{re.escape(unit)}[ \t]*$"
    return len(re.findall(pattern, body, re.MULTILINE)) == 1


def _report_sample(reports, iteration):
    mass = [(args, body) for cmd, args, body in reports if cmd == "/report/fluxes/mass-flow"]
    heat = [(args, body) for cmd, args, body in reports if cmd == "/report/fluxes/heat-transfer"]
    if len(mass) != 1 or len(heat) != 1 or mass[0][0] != "yes no" or heat[0][0] != "yes no":
        raise ValueError(f"iteration {iteration}: expected one mass and one heat report")
    mass, heat = mass[0][1], heat[0][1]
    if not _has_header(mass, "Mass Flow Rate", "[kg/s]") or not _has_header(heat, "Total Heat Transfer Rate", "[W]"):
        raise ValueError(f"iteration {iteration}: unexpected flux report heading")
    mass_rates = _boundary_fluxes(mass, _FLUX_ZONES, "mass flux", walls=_WALLS)
    heat_rates = _boundary_fluxes(heat, _FLUX_ZONES, "heat flux")
    row = {"iteration": iteration}
    for name, (side, direction) in _PORTS.items():
        row[f"{side}_m_{direction}"] = mass_rates[name]
        row[f"{side}_e_{direction}"] = heat_rates[name]
    for side, name in (("hot", "inner_tube_interface"), ("cold", "outer_tube_interface")):
        row[f"{side}_q_wall"] = heat_rates[name]
        row[f"{side}_q_shadow"] = heat_rates[name + "-shadow"]
    row["q_exterior"] = heat_rates["walls_annulus_fluid"]
    row["q_ends"] = heat_rates["exterior:tube_wall"]
    found = {}
    for cmd, args, body in reports:
        if not cmd.startswith("/report/surface-integrals/"):
            continue
        match = re.fullmatch(r"(\S+)\s+\(\)\s+(temperature|pressure)\s+no", args)
        if not match or match.group(1) not in _PORTS:
            raise ValueError(f"iteration {iteration}: unexpected surface report")
        name, field = match.groups()
        expected_cmd = ("/report/surface-integrals/mass-weighted-avg" if field == "temperature"
                        else "/report/surface-integrals/area-weighted-avg")
        heading = ("Mass-Weighted Average" if field == "temperature" else "Area-Weighted Average")
        quantity = "Static Temperature" if field == "temperature" else "Static Pressure"
        unit = "[K]" if field == "temperature" else "[Pa]"
        if cmd != expected_cmd or heading not in body or not _has_header(body, quantity, unit):
            raise ValueError(f"iteration {iteration}: wrong surface report for {name} {field}")
        side, direction = _PORTS[name]
        key = f"{side}_{'t' if field == 'temperature' else 'p'}_{direction}"
        if key in found:
            raise ValueError(f"iteration {iteration}: duplicate surface report {key}")
        found[key] = _value(body, name)
    wanted = {f"{side}_{field}_{direction}" for side in ("hot", "cold")
              for field in ("t", "p") for direction in ("in", "out")}
    if set(found) != wanted:
        raise ValueError(f"iteration {iteration}: missing surface reports {sorted(wanted - set(found))}")
    row.update(found)
    return row


def _iterations(body):
    if not re.search(r"(?m)^[ \t]*iter[ \t]+continuity[ \t]+x-velocity[ \t]+y-velocity[ \t]+z-velocity[ \t]+energy\b", body):
        raise ValueError("missing scaled residual header")
    rows = []
    for line in body.splitlines():
        if not re.match(r"^[ \t]*\d+[ \t]+", line):
            continue
        fields = line.split()
        if len(fields) < 7 or not re.fullmatch(r"\d+", fields[0]):
            raise ValueError("malformed residual row")
        if not re.fullmatch(r"\d+:\d\d:\d\d", fields[6]):
            raise ValueError("malformed residual iteration timing")
        if any(not re.fullmatch(_NUMBER, value) for value in fields[1:6]):
            raise ValueError("invalid residual value")
        values = [float(value) for value in fields[1:6]]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("nonfinite or negative residual")
        rows.append(dict(zip(("iteration", "continuity", "x_velocity", "y_velocity", "z_velocity", "energy"),
                             (int(fields[0]), *values))))
    if not rows:
        raise ValueError("missing residual rows")
    return rows


def _validate_bounds(expected, warmup=None):
    if type(expected) is not int or expected <= 0 or expected % 10:
        raise ValueError("expected must be a positive multiple of 10")
    if warmup is not None and (type(warmup) is not int or warmup <= 0 or warmup % 10 or warmup >= expected):
        raise ValueError("warmup must be a positive multiple of 10 below expected")


def parse_solve(text: str, *, expected: int = 1000, warmup: int = 100) -> tuple[list[dict], list[dict]]:
    """Verify all ten-step iterations, scheme transition and report samples."""
    _validate_bounds(expected, warmup)
    sections = _sections(text)
    blocks = [(i, body) for i, (cmd, args, body) in enumerate(sections)
              if cmd == "/solve/iterate" and args == "10"]
    all_iterates = [(cmd, args) for cmd, args, _ in sections if cmd == "/solve/iterate"]
    if len(blocks) != expected // 10 or len(all_iterates) != len(blocks):
        raise ValueError("unexpected iterate command count or step size")
    for name in ("mom", "temperature"):
        positions = [(i, args) for i, (cmd, args, _) in enumerate(sections)
                     if cmd == f"/solve/set/discretization-scheme/{name}"]
        if len(positions) != 1 or positions[0][1] != "1":
            raise ValueError(f"missing or duplicate second-order {name} command")
        position = positions[0][0]
        if not blocks[warmup // 10 - 1][0] < position < blocks[warmup // 10][0]:
            raise ValueError(f"second-order {name} command outside warmup transition")
    residuals, monitors = [], []
    for block_number, (index, body) in enumerate(blocks):
        previous = block_number * 10
        rows = _iterations(body)
        if block_number and rows[0]["iteration"] == previous:
            if rows[0] != residuals[-1]:
                raise ValueError(f"iteration {previous}: repeated residual differs")
            rows = rows[1:]
        if [row["iteration"] for row in rows] != list(range(previous + 1, previous + 11)):
            raise ValueError(f"incomplete or discontinuous iterations after {previous}")
        residuals.extend(rows)
        end = blocks[block_number + 1][0] if block_number + 1 < len(blocks) else len(sections)
        monitors.append(_report_sample(sections[index + 1:end], previous + 10))
    return residuals, monitors


def parse_reopen(text: str, *, expected: int = 1000) -> dict:
    """Read one report group from a final Case/Data reopen without iterating."""
    _validate_bounds(expected)
    sections = _sections(text)
    if any(cmd == "/solve/iterate" or cmd.endswith("/dual-time-iterate") for cmd, _, _ in sections):
        raise ValueError("reopen transcript contains solver iteration")
    saved = re.findall(r"(?m)^CFD_SAVED[ \t]+([^\r\n]+)", text)
    if len(saved) != 1:
        raise ValueError("missing or ambiguous CFD_SAVED evidence")
    entries = re.findall(r"\([ \t]*(\d+)[ \t]+\(unsteady\?[ \t]*\.[ \t]*#f\).*?"
                         r"\(data-file[ \t]*\.[ \t]*(\"[^\"]+\"|[^\s()]+)\)", saved[0])
    final = [(int(step), path.strip('"').replace('\\', '/').split('/')[-1]) for step, path in entries]
    final_entries = [(step, path) for step, path in final if path.lower() == "final.dat.h5"]
    if len(final_entries) != 1 or final_entries[0][0] != expected:
        raise ValueError("CFD_SAVED does not bind expected iteration to final.dat.h5")
    if not any(cmd == "/file/read-case-data" for cmd, _, _ in sections):
        raise ValueError("reopen lacks native case/data read")
    if not re.search(r'(?im)^[ \t]*Reading[ \t]+(?:from[ \t]+[^"\r\n]*)?"[^"\r\n]*final\.dat\.h5"', text):
        raise ValueError("reopen lacks native final data read evidence")
    return _report_sample(sections, expected)
