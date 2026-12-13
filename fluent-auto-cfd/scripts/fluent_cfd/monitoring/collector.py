"""Collect signed native SI reports and continuous residuals from Fluent."""

from __future__ import annotations

from math import isclose, isfinite
import re

from ..config.models import CaseConfig, SIDES, SteadyControl, TransientControl
from ..physics.nitrogen import is_nitrogen
from ..monitor import _NUMBER, _boundary_fluxes, _has_header, _iterations, _sections, _value


_ITERATE = "/solve/iterate"
_DUAL_ITERATE = "/solve/dual-time-iterate"
_MASS = "/report/fluxes/mass-flow"
_HEAT = "/report/fluxes/heat-transfer"
_SURFACE = "/report/surface-integrals/"
_VOLUME = "/report/volume-integrals/"
_SCHEMES = ("/solve/set/discretization-scheme/mom", "/solve/set/discretization-scheme/temperature")
_REPORT_PREFIXES = ("/report/fluxes/", _SURFACE, _VOLUME)


def _averages(body, title, quantity, unit):
    if not _has_header(body, *title.rsplit(" ", 1)) or not _has_header(body, quantity, unit):
        raise ValueError(f"Expected {title} {quantity} {unit} report")


def _optional_flux(body, zone):
    present = re.search(rf"(?m)^[ \t]*{re.escape(zone)}(?=[ \t]|$)", body)
    return _value(body, zone) if present else None


def _paired_table(body, unit, volume_cells, volumes_m3):
    """Parse the complete three-domain V221 volume report, including its Net row."""
    from .conservation import _rounding
    from math import fsum
    rows = [" ".join(line.split()) for line in body.splitlines() if line.strip()]
    if (len(rows) != 8 or rows[:2] != ["Volume-Weighted Average", f"Static Temperature [{unit}]"]
            or any(not re.fullmatch(r"-{3,} -{3,}", rows[i]) for i in (2, 6))
            or "Net" in volume_cells or len(volume_cells) != 3):
        raise ValueError(f"Invalid native [{unit}] volume-average table")
    values = {}
    for i in (3, 4, 5, 7):
        tokens = rows[i].split()
        expected = {"Net"} if i == 7 else volume_cells
        if len(tokens) != 2 or tokens[0] not in expected or tokens[0] in values:
            raise ValueError(f"Invalid or duplicate volume-average row: {rows[i]}")
        values[tokens[0]] = _finite_number(tokens[1], tokens[0])
    net = values["Net"]
    if not min(values[z] for z in volume_cells) <= net <= max(values[z] for z in volume_cells):
        raise ValueError("Native volume-average Net is outside the domain range")
    if volumes_m3 is not None:
        terms, bounds = [], []
        for zone, field in volume_cells.items():
            domain = field.removesuffix("_t_bulk")
            volume = volumes_m3.get(domain)
            if type(volume) not in (float, int) or not isfinite(volume) or volume <= 0:
                raise ValueError(f"Missing audited volume for {domain}")
            difference = values[zone] - net
            dv = _rounding(volume)
            terms.append(volume * difference)
            bounds.append(dv * abs(difference) + (volume + dv) * (_rounding(values[zone]) + _rounding(net)))
        if abs(fsum(terms)) > fsum(bounds):
            raise ValueError(f"Inconsistent native [{unit}] volume-weighted Net temperature")
    return values


def _nitrogen_extras(sections, zones):
    """Parse bound V221 extrema and adjacent-cell enthalpy; retain every native sign."""
    from ..adapters.v221_nitrogen import additional_reports

    keys = [tuple(line.split()) for line in additional_reports(zones)]
    subset = {key[0] for key in keys}
    selected = [((cmd,*args.split()),body) for cmd,args,body in sections if cmd in subset]
    if [k for k,_ in selected] != keys:
        raise ValueError("Missing, duplicated or reordered SCN2 report group")
    result = {}
    cells = {zones[side]["cell"]:side for side in SIDES}
    for key,body in selected:
        if key[0] == _SURFACE+"flow-rate":
            if (not _has_header(body,"Flow","Rate") or not _has_header(body,"Enthalpy","[(J/kg)(kg/s)]")
                    or len([s for s in body.splitlines() if s.strip()]) != 4):
                raise ValueError("Wrong SCN2 adjacent-cell enthalpy flow heading or unit")
            for side in SIDES:
                for role,direction in (("inlet","in"),("outlet","out")):
                    if key[1] == zones[side][role]:
                        result[f"{side}_h_{direction}"] = _value(body,key[1])
        else:
            low = key[0].endswith("/minimum")
            field,label,unit = (("t","Static Temperature","[K]") if key[-2]=="temperature"
                                else ("p","Static Pressure","[Pa]"))
            title,suffix,operation = ("Min","min",min) if low else ("Max","max",max)
            printed = [" ".join(line.split()) for line in body.splitlines() if line.strip()]
            if (len(printed)!=7 or printed[0]!=title or printed[1]!=label+" "+unit
                    or not all(re.fullmatch(r"-+ -+",printed[i]) for i in (2,5))
                    or {s.split()[0] for s in printed[3:5]}!=cells.keys()
                    or not printed[-1].startswith("Net ")):
                raise ValueError(f"Invalid SCN2 {title} {field} table")
            values = {z:_value(body,z) for z in cells}
            if _value(body,"Net") != operation(values.values()):
                raise ValueError("SCN2 native extrema do not match their aggregate")
            for z,side in cells.items():
                result[f"{side}_{field}_{suffix}"] = values[z]
    if len(result)!=12:
        raise ValueError("Incomplete SCN2 volume and port reports")
    return result, [row for row in sections if row[0] not in subset]


def _reports(sections, zones, control=None, *, volumes_m3=None, nitrogen=False):
    extras = {}
    if nitrogen:
        extras,sections = _nitrogen_extras(sections,zones)
    mass_heading = ("Mass Flow Rate", "[kg/s]")
    heat_heading = ("Total Heat Transfer Rate", "[W]")
    volume_cells = {zones[side]["cell"]: f"{side}_t_bulk" for side in SIDES}
    volume_cells[zones["solid"]] = "solid_t_bulk"
    requests = {(_MASS, ("yes", "no")), (_HEAT, ("yes", "no"))}
    volume_request = (_VOLUME + "volume-avg", (*volume_cells, "()", "temperature", "no"))
    requests.add(volume_request)
    from .thermometry import dual_readback, paired_temperature
    units = [i for i, (cmd, _, _) in enumerate(sections) if cmd == "/define/units"]
    celsius = None
    if dual_readback(control):
        if len(units) != 2 or units[1] != units[0]+2 or units[0]+3 >= len(sections):
            raise ValueError("Expected adjacent Celsius and restored Kelvin reports")
        pos = units[0]
        block = sections[pos:pos+4]
        if ([(cmd, tuple(args.split())) for cmd,args,_ in block] != [
                ("/define/units",("temperature","c")),volume_request,
                ("/define/units",("temperature","k")),volume_request]
                or any(block[i][2].strip() for i in (0,2))):
            raise ValueError("Temperature display units were not restored in the same native block")
        celsius = block[1][2]
        celsius = _paired_table(celsius, "C", volume_cells, volumes_m3)
        kelvin = _paired_table(block[3][2], "K", volume_cells, volumes_m3)
        paired_temperature(kelvin["Net"], celsius["Net"])
        sections = sections[:pos] + sections[pos+3:]
    elif units:
        raise ValueError("Unexpected change of display units")
    surfaces = {}
    flux_fields = {}
    for side in SIDES:
        for role, direction in (("inlet", "in"), ("outlet", "out")):
            zone = zones[side][role]
            flux_fields[zone] = (f"{side}_m_{direction}", f"{side}_e_{direction}")
            surfaces[_SURFACE + "mass-weighted-avg", (zone, "()", "temperature", "no")] = (
                f"{side}_t_{direction}", "Mass-Weighted Average", "Static Temperature", "[K]",
            )
            surfaces[_SURFACE + "area-weighted-avg", (zone, "()", "pressure", "no")] = (
                f"{side}_p_{direction}", "Area-Weighted Average", "Static Pressure", "[Pa]",
            )
        wall = zones[side]["wall"]
        flux_fields[wall] = (None, f"{side}_q_wall")
        flux_fields[zones[side]["shadow"]] = (None, f"{side}_q_shadow")
        surfaces[_SURFACE + "area-weighted-avg", (wall, "()", "wall-temperature", "no")] = (
            f"{side}_t_wall", "Area-Weighted Average", "Wall Temperature", "[K]",
        )
    for wall in zones["insulated"]:
        flux_fields[wall] = (None, f"insulated:{wall}")
    if "Net" in flux_fields or "Net" in zones["periodic"]:
        raise ValueError("Boundary zone Net is ambiguous with the native flux total")
    requests.update(surfaces)

    reports = {}
    for command, args, body in sections:
        if not command.startswith(_REPORT_PREFIXES):
            continue
        key = (command, tuple(args.split()))
        if key not in requests or key in reports:
            raise ValueError(f"Unexpected or duplicate native report: {command} {args}")
        reports[key] = body
    if requests - reports.keys():
        raise ValueError(f"Missing native reports: {sorted(requests - reports.keys())}")

    mass = reports[_MASS, ("yes", "no")]
    heat = reports[_HEAT, ("yes", "no")]
    if not _has_header(mass, *mass_heading) or not _has_header(heat, *heat_heading):
        raise ValueError("Unexpected native mass or heat flux heading or unit")
    walls = [zone for zone, (mass_field, _) in flux_fields.items() if mass_field is None]
    mass_rates = _boundary_fluxes(mass, flux_fields, "mass flux", walls=walls)
    heat_rates = _boundary_fluxes(heat, flux_fields, "heat flux")
    result = dict(extras)
    for zone, (mass_field, heat_field) in flux_fields.items():
        if mass_field is not None:
            result[mass_field] = mass_rates[zone]
        result[heat_field] = heat_rates[zone]
    for zone in zones["periodic"]:
        result[f"periodic:{zone}"] = _optional_flux(heat, zone)
        result[f"periodic_mass:{zone}"] = _optional_flux(mass, zone)
    for key, (field, title, quantity, unit) in surfaces.items():
        body = reports[key]
        _averages(body, title, quantity, unit)
        result[field] = _value(body, key[1][0])
    volume = reports[volume_request]
    _averages(volume, "Volume-Weighted Average", "Static Temperature", "[K]")
    for zone, field in volume_cells.items():
        result[field] = _value(volume, zone)
        if celsius is not None:
            reading = celsius[zone]
            paired_temperature(result[field],reading)
            result["bulk_c_" + field.removesuffix("_t_bulk")] = reading
    return result


def _record(text, label):
    matches = re.findall(rf"(?m)^[ \t]*{re.escape(label)}\b[ \t]*([^\r\n]*)$", text)
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous {label} evidence")
    return matches[0].strip()


def _transcript(text):
    if not isinstance(text, str):
        raise ValueError("Missing Fluent transcript")
    return text.replace("\r\n", "\n")


def _finite_number(text, label):
    if re.fullmatch(_NUMBER, text):
        value = float(text)
        if isfinite(value):
            return value
    raise ValueError(f"Invalid numeric evidence for {label}: {text!r}")


def _time_evidence(text, control, step, *, native_body=None):
    if _record(text, "CFD_TSTEP") != str(step):
        raise ValueError(f"Unexpected CFD_TSTEP for time step {step}")
    time_s = _finite_number(_record(text, "CFD_TIME"), "CFD_TIME")
    dt_s = _finite_number(_record(text, "CFD_DT"), "CFD_DT")
    if not isclose(time_s, step * control.time_step_s, rel_tol=1e-9):
        raise ValueError(f"Unexpected CFD_TIME for time step {step}")
    if not isclose(dt_s, control.time_step_s, rel_tol=1e-9):
        raise ValueError(f"Unexpected CFD_DT for time step {step}")
    if native_body is not None:
        line = _record(native_body, "Flow time")
        match = re.fullmatch(rf"=[ \t]*({_NUMBER})s,[ \t]*time step[ \t]*=[ \t]*([0-9]+)", line)
        if (
            match is None
            or match[2] != str(step)
            or not isclose(_finite_number(match[1], "native flow time"), time_s, rel_tol=5e-6)
        ):
            raise ValueError(f"Unexpected native flow time or time step at step {step}")
    return {"step": step, "time_s": time_s, "dt_s": dt_s}


def _limits(control, start, stop):
    maximum = control.total if isinstance(control, SteadyControl) else control.steps
    stop = maximum if stop is None else stop
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= maximum:
        raise ValueError("Invalid solve transcript start or stop")
    if start % control.report_every or stop % control.report_every:
        raise ValueError("Solve transcript bounds must align to reports")
    return stop


def _check_schemes(sections, blocks, control, start, stop):
    warmup = control.first_order_iterations
    expected_switch = warmup > 0 and start <= warmup < stop
    commands = [(index, cmd, args) for index, (cmd, args, _) in enumerate(sections) if cmd in _SCHEMES]
    if not expected_switch:
        if commands:
            raise ValueError("Unexpected discretization scheme transition")
        return
    before = (warmup - start) // control.report_every
    earliest = blocks[before - 1] if before else -1
    latest = blocks[before]
    if (
        sorted((cmd, args) for _, cmd, args in commands) != sorted((cmd, "1") for cmd in _SCHEMES)
        or any(not earliest < index < latest for index, _, _ in commands)
    ):
        raise ValueError("Missing, invalid or mistimed second-order discretization switch")


def _residual_rows(body, previous, earlier, *, minimum, maximum):
    rows = _iterations(body)
    if previous > 0 and rows[0]["iteration"] == previous:
        if earlier is not None and rows[0] != earlier:
            raise ValueError(f"Iteration {previous}: repeated residual differs")
        rows = rows[1:]
    if not minimum <= len(rows) <= maximum or any(
        row["iteration"] != index for index, row in enumerate(rows, previous + 1)
    ):
        raise ValueError(f"Incomplete or discontinuous residual iterations after {previous}")
    return rows


def collect(
    text: str,
    case: CaseConfig,
    zones: dict,
    *,
    start: int = 0,
    stop: int | None = None,
    previous_iteration: int | None = None,
    volumes_m3: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """Read one solve segment. A resumed transient needs its prior global residual index."""
    control = case.control
    transient = isinstance(control, TransientControl)
    stop = _limits(control, start, stop)
    if transient and start:
        if type(previous_iteration) is not int or not start <= previous_iteration <= start * control.inner_iterations:
            raise ValueError("Resumed transient requires the preceding global residual iteration")
    elif previous_iteration is not None:
        raise ValueError("previous_iteration applies only to resumed transient segments")

    sections = _sections(_transcript(text))
    blocks = [index for index, (cmd, _, _) in enumerate(sections) if cmd in (_ITERATE, _DUAL_ITERATE)]
    stride = control.report_every
    if len(blocks) != (stop - start) // stride:
        raise ValueError("Unexpected solver iterate command count")
    if not transient:
        _check_schemes(sections, blocks, control, start, stop)

    command = (_DUAL_ITERATE, ("1", str(control.inner_iterations))) if transient else (_ITERATE, (str(stride),))
    residuals, samples = [], []
    previous = previous_iteration if previous_iteration is not None else start
    earlier = None
    for step, index, end in zip(range(start + stride, stop + 1, stride), blocks, (*blocks[1:], len(sections))):
        cmd, args, body = sections[index]
        if (cmd, tuple(args.split())) != command:
            raise ValueError(f"Unexpected solver iterate command at step {step}: {cmd} {args}")
        rows = _residual_rows(
            body, previous, earlier,
            minimum=1 if transient else stride,
            maximum=control.inner_iterations if transient else stride,
        )
        earlier = rows[-1].copy()
        previous = earlier["iteration"]
        sample = {"iteration": previous}
        if transient:
            sample.update(_time_evidence(body, control, step, native_body=body))
            for row in rows:
                row["step"] = step
        sample.update(_reports(sections[index + 1:end], zones, control, volumes_m3=volumes_m3,
                               nitrogen=is_nitrogen(case)))
        residuals.extend(rows)
        samples.append(sample)
    return residuals, samples


def _read_final_data(sections):
    reads = [(i, body) for i, (cmd, _, body) in enumerate(sections) if cmd == "/file/read-case-data"]
    if len(reads) != 1:
        raise ValueError("Reopen must contain one native case/data read")
    index, body = reads[0]
    paths = re.findall(r'(?im)^[ \t]*Reading[ \t]+(?:from[ \t]+[^"\r\n]*)?"([^"\r\n]+)"', body)
    final_paths = [path for path in paths if path.replace("\\", "/").rsplit("/", 1)[-1].lower() == "final.dat.h5"]
    if len(final_paths) != 1:
        raise ValueError("Reopen lacks native final.dat.h5 read evidence")
    if any(cmd.startswith(_REPORT_PREFIXES) for cmd, _, _ in sections[:index]):
        raise ValueError("Reopen reports appear before the native case/data read")
    return index


def _saved_iteration(text):
    saved = _record(text, "CFD_SAVED")
    token = r'"[^"\r\n]*"|[^\s()"]+'
    entry = rf"\([A-Za-z0-9?-]+[ \t]+\.[ \t]+(?:{token})\)"
    entries = re.findall(rf"\(([0-9]+)((?:[ \t]+{entry})+)\)", saved)
    matches = []
    for step, fields in entries:
        paths = re.findall(rf"\(data-file[ \t]+\.[ \t]+({token})\)", fields)
        if any(path.strip('"').replace("\\", "/").rsplit("/", 1)[-1].lower() == "final.dat.h5" for path in paths):
            mode = re.findall(r"\(unsteady\?[ \t]+\.[ \t]+(#[tf])\)", fields)
            if len(paths) != 1 or mode != ["#f"]:
                raise ValueError("Ambiguous or unsteady CFD_SAVED evidence for final.dat.h5")
            matches.append(int(step))
    if len(matches) != 1:
        raise ValueError("CFD_SAVED does not bind a unique iteration to final.dat.h5")
    return matches[0]


def reopened(text: str, case: CaseConfig, zones: dict, *, expected: int | None = None,
             volumes_m3: dict | None = None) -> dict:
    """Read a final case/data report without performing any solver iterations."""
    control = case.control
    expected = _limits(control, 0, expected)
    sections = _sections(_transcript(text))
    if any(cmd in (_ITERATE, _DUAL_ITERATE) for cmd, _, _ in sections):
        raise ValueError("Reopen transcript contains solver iterations")
    index = _read_final_data(sections)
    read_evidence = "\n".join(body for _, _, body in sections[index:])
    if isinstance(control, SteadyControl):
        if _saved_iteration(read_evidence) != expected:
            raise ValueError("CFD_SAVED does not match the expected iteration")
        metadata = {"iteration": expected}
    else:
        metadata = _time_evidence(read_evidence, control, expected)
    return {**metadata, **_reports(sections[index + 1:], zones, control, volumes_m3=volumes_m3,
                                  nitrogen=is_nitrogen(case))}
