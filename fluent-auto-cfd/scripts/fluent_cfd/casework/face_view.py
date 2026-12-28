"""Generate an offline point inspector using the exact stored face values and map palette."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from .face_plots import label


def _encode(data, dtype="<f8"):
    raw = np.ascontiguousarray(data, dtype=dtype)
    return base64.b64encode(raw).decode("ascii")


def write(path, zone, data, scales, domain, clock, source):
    fields = []
    for record in zone["fields"]:
        key = record["field"]
        scale = scales[key]
        palette = scale["cmap"]
        paint = palette(scale["colors"], bytes=True)[:, :3]
        fields.append(
            {
                "key": key,
                "name": label(key)[0],
                "unit": record["unit"],
                "values": _encode(data[key]),
                "colors": _encode(paint, "u1"),
                "range": list(scale["limits"]),
                "flat": scale["flat"],
                "palette": _encode(palette(np.linspace(0, 1, 256), bytes=True)[:, :3], "u1"),
                "min_id": record["min_face_id"],
                "max_id": record["max_face_id"],
            }
        )
    obj = {
        "name": zone["name"],
        "id": zone["id"],
        "kind": zone["kind"],
        "side": zone["side"],
        "count": zone["count"],
        "domain": domain,
        "source": source,
        "clock": clock,
        "dim": data["centers"].shape[1],
        "first": int(data["ids"][0]) + 1,
        "xyz": _encode(data["centers"]),
        "measure": _encode(data["measure"]),
        "c0": _encode(data["c0"] + 1),
        "c1": _encode(data["c1"] + 1) if data["c1"] is not None else None,
        "view": zone.get("projection_axes", "xy" if data["centers"].shape[1] == 2 else "iso"),
        "fields": fields,
    }
    text = (
        json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    page = Path(__file__).with_name("face_view.html").read_text(encoding="utf-8")
    if page.count("%%POINTS%%") != 1:
        raise ValueError("Incomplete face viewer template")
    path.write_text(page.replace("%%POINTS%%", text), encoding="utf-8", newline="\n")
