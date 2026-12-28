"""Write one offline native-polygon inspector per cut; no raster resampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import cloud, section
from .face_view import _encode

_MAX_BYTES = 128 * 1024**2


def _field(values):
    if not np.isfinite(values).any() or np.isinf(values).any():
        raise ValueError("Expected a finite field subset for the section viewer")
    low, high = int(np.nanargmin(values)), int(np.nanargmax(values))
    return {
        "min": float(values[low]),
        "max": float(values[high]),
        "low": low,
        "high": high,
        "masked": int(np.count_nonzero(np.isnan(values))),
        "values": _encode(values),
    }


def _scale(entry, cmap, limits, ref=None):
    lo, hi = entry["min"], entry["max"]
    if ref is not None:
        lo, hi = min(lo, ref["min"]), max(hi, ref["max"])
    scale = cloud._scale(np.array([lo, hi]), cmap, limits)
    return {"limits": list(scale["limits"]), "flat": bool(scale["flat"]), "palette": cmap}


def _fields(keys, details, comparing, limits):
    result = []
    for i, key in enumerate(keys):
        name, _, cmap = section.label(key)
        fixed = limits if i == 0 else None
        raw = _field(details[("current_" if comparing else "") + key])
        item = {"key": key, "name": name, "unit": section.unit(key), "current": raw}
        ref = None
        if comparing:
            ref = item["reference"] = _field(details["reference_" + key])
            delta = item["delta"] = _field(details["delta_" + key])
            largest = max(abs(delta["min"]), abs(delta["max"]))
            bounds = fixed or ([-largest, largest] if largest else None)
            item["difference"] = _scale(delta, "coolwarm", bounds)
            fixed = None
        if key == "vof" and not fixed:
            fixed = [0.0, 1.0]
        item["original"] = _scale(raw, cmap, fixed, ref)
        result.append(item)
    return result


def _palettes(entries):
    from matplotlib import colormaps

    names = {item["original"]["palette"] for item in entries}
    if "coolwarm" in names or "delta" in entries[0]:
        names.discard("coolwarm")
        names.update(("RdBu_r", "viridis"))
    t = np.linspace(0, 1, 256)
    return {name: _encode(colormaps[name](t, bytes=True)[:, :3], "u1") for name in sorted(names)}


def write(path, cut, zones, areas, centers, details, options, domain, clock, reference):
    polygons = cut["polygons"]
    n = len(polygons)
    sizes = np.fromiter(map(len, polygons), dtype=np.int64, count=n)
    offsets = np.r_[0, np.cumsum(sizes)]
    # A viewer is optional. Check before concatenating or encoding the
    # vertices, including room for all enabled field arrays.
    estimate = (8 * len(details) + 44) * n + 16 * int(offsets[-1]) + 4
    if estimate > _MAX_BYTES:
        raise ValueError(
            "Interactive section exceeds 128 MiB of arrays. Select fewer zones/fields or omit --viewer"
        )
    pts = np.concatenate(polygons)
    if pts.shape != (offsets[-1], 2) or not np.isfinite(pts).all() or np.any(sizes < 3):
        raise ValueError("Invalid native section polygons")
    raw = options["fields"].copy()
    if options["streamlines"] and "speed" not in raw:
        raw.append("speed")
    entries = _fields(raw, details, reference is not None, options["range"])
    data = {
        "axes": ["XYZ"[i] for i in cut["plane_axes"]],
        "fixed": "XYZ"[cut["axis"]] if "axis" in cut else None,
        "position": cut.get("position_m"),
        "bounds": [*map(float, pts.min(axis=0)), *map(float, pts.max(axis=0))],
        "clock": clock,
        "reference": reference["clock"] if reference else None,
        "domain": domain,
        "zones": {str(z.id): z.name for z in zones},
        "count": n,
        "ids": _encode(cut["cell_indices"] + 1),
        "zoneIds": _encode(cut["zone_ids"]),
        "offset": _encode(offsets, "<u4"),
        "points": _encode(pts),
        "centers": _encode(centers),
        "areas": _encode(areas),
        "fields": entries,
        "palettes": _palettes(entries),
    }
    encoded = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = Path(__file__).with_name("section_view.html").read_text("utf8")
    if template.count("%%SECTION%%") != 1:
        raise ValueError("Incomplete offline section viewer template")
    path.write_text(template.replace("%%SECTION%%", encoded), encoding="utf8", newline="\n")
