"""V221 independent slice only. The original solution verdict is immutable."""
from __future__ import annotations

from math import isfinite
from pathlib import Path
import re

from . import cell_reference as ref
from ..physics.zone_mapping import _name

_LIMITS = {"m^2": (0.,.001), "K": (.01,0.), "Pa": (1.e-10,.001)}
_SPECS = (
    ("area_m2","area","","Area","m^2"),
    ("temperature_area_k","area-weighted-avg"," temperature","Static Temperature","K"),
    ("pressure_area_pa","area-weighted-avg"," pressure","Static Pressure","Pa"),
)


def _request(folder, audit, info):
    axis = info["axis"]
    if axis not in ("x","y","z"):
        raise ValueError("Invalid map axis")
    plans = []
    for index, plane in enumerate(info["planes"],1):
        at = plane["position_m"]
        if type(at) not in (int,float) or not isfinite(at) or float(format(at,".13g")) != at:
            raise ValueError("Use the same finite cut location in the native and offline paths")
        for role in ("hot","cold","solid"):
            if role not in plane["domains"]:
                continue
            cell = _name(audit["domains"][role]["zone"])
            name = f"cfd-cut-{role}-{index:03d}"
            summary = plane["domains"][role]
            spec = {"domain":role, "section":index, "name":name, "cell":cell, "position_m":at}
            plans.append({**spec,"action":"cut",
                           "command":f"/surface/iso-surface {axis}-coordinate {name} () {cell} () {at:.13g} ()"})
            for key, operation, arg, title, unit in _SPECS:
                if role=="solid" and unit=="Pa":
                    continue
                value = summary[key]
                if type(value) not in (int,float) or not isfinite(value) or (unit!="Pa" and value<=0):
                    raise ValueError("Nonphysical section reduction")
                plans.append({**spec, "action":"read", "metric":key, "offline":value, "unit":unit,
                              "heading":f"{title} [{unit}]",
                              "command":f"/report/surface-integrals/{operation} {name} (){arg} no"})
    if not plans:
        raise ValueError("No planar geometry to reference")
    return {**ref._identity(folder, audit), "map_axis":axis, "reports":plans,
            "tolerances":{unit:{"absolute":a,"relative":r} for unit,(a,r) in _LIMITS.items()}}


def _parse(text, request):
    """Verify exact isosurface, location, role, units, every reported row and command ordering."""
    text = text.replace("\r\n","\n")
    hits = list(ref._PROMPT.finditer(text))
    plans = request["reports"]
    if (len(hits)!=len(plans)+2 or re.search(r"(?m)^\s*iter\s+continuity\b", text)
            or not re.fullmatch(re.escape(ref._READ) + r'(?:[ \t]*Fast-loading "[^"\n]+")?[ \t]*',hits[0][1])
            or not re.fullmatch(r"/exit(?:[ \t]+Transcript Stop Time:.*)?[ \t]*",hits[-1][1])):
        raise ValueError("Unexpected read-only map session bounds or command count")
    result = []
    for hit, following, spec in zip(hits[1:-1], hits[2:], plans, strict=True):
        body = text[hit.end():following.start()]
        if not hit[0].startswith("> "):
            raise ValueError("Unexpected section prompt")
        if spec["action"]=="cut":
            echo = hit[1]+body
            ranges = re.findall(r"range \[([^\]\n]+)\]", echo)
            cleaned = re.sub(r"range \[[^\]\n]+\]", " ", echo)
            if len(ranges)!=1 or " ".join(cleaned.split())!=spec["command"]:
                raise ValueError("Native iso-surface command or section location mismatch")
            parts = [float(s.strip()) for s in ranges[0].split(",")]
            if not (len(parts)==2 and all(map(isfinite,parts)) and parts[0]<=spec["position_m"]<=parts[1]):
                raise ValueError("Section not in printed native range")
            continue
        if " ".join(hit[1].split())!=spec["command"]:
            raise ValueError("Wrong or repeated section reduction command")
        lines = [" ".join(l.split()) for l in body.splitlines() if l.strip()]
        headers = ([] if spec["metric"]=="area_m2" else ["Area-Weighted Average"]) + [spec["heading"]]
        if (len(lines)!=len(headers)+2 or lines[:-2]!=headers or not ref._SEPARATOR.fullmatch(lines[-2])):
            raise ValueError("Unexpected section table, row count or units")
        row = ref._ROW.fullmatch(lines[-1])
        if not row or row[1]!=spec["name"]:
            raise ValueError("Mismatched section identity")
        native = float(row[2])
        if not isfinite(native) or (spec["unit"]!="Pa" and native<=0):
            raise ValueError("Invalid section reading")
        absolute, relative = _LIMITS[spec["unit"]]
        measured = spec["offline"]
        limit = max(absolute,relative*abs(native))
        delta = abs(native-measured)
        if not isfinite(delta):
            raise ValueError("Invalid reduction error")
        result.append({**spec, "native":native, "absolute_error":delta, "limit":limit,
                       "passed":delta<=limit, "command_line":1+text.count("\n",0,hit.start())})
    if not result:
        raise ValueError("No reference readings")
    return result


def native_reference(directory, location, audit, data, *, replay, exe=None):
    """Reuse the read-only two-file staging and evidence replay of cell-reference."""
    folder = Path(directory).absolute()
    def requested(source):
        if source != folder:
            raise ValueError("Changed source")
        return _request(folder,audit,data)
    if replay:
        if exe is not None:
            raise ValueError("Do not provide a launcher during offline replay")
        return ref._replay_reference(folder,location,requested,_parse)
    return ref._compare_reference(folder,location,requested,_parse,exe=exe)
