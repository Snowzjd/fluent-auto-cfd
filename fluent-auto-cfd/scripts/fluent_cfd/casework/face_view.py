"""Generate an offline point inspector using the exact stored face values and map palette."""

from __future__ import annotations

import numpy as np

from . import viewer_payload
from .face_plots import label
from .viewer_payload import encode as _encode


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
    viewer_payload.write(path, "face_view.html", "%%POINTS%%", obj)
