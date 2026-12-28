"""Preserve all selected observations in a portable interactive chart."""

from __future__ import annotations

from . import viewer_payload

_MAX_BYTES = 96 * 1024**2


def write(path, meta, lines, values, codes):
    options = meta["selection"]
    count = len(lines)
    size = count * (8 * (len(values) + 1) + (4 if codes is not None else 0))
    if size > _MAX_BYTES:
        raise ValueError(
            "Table viewer exceeds 96 MiB of arrays. Filter rows with --where, select fewer Y columns or omit --viewer"
        )
    x = options["x"]
    groups = meta["table"].get("groups", [])
    payload = {
        "title": options["title"],
        "source": meta["source"]["file"],
        "count": count,
        "xlabel": options["x_label"]
        or x + (" [s]" if options["time_s"] and not x.endswith(("_s", "[s]")) else ""),
        "ylabel": options["y_label"],
        "fields": options["y"],
        "combine": options["combine"],
        "log": options["log_y"],
        "clock": options["time_s"],
        "window": options["statistics"]["window_s"],
        "where": options["where"],
        "groups": [[f"{k} = {group[k]}" for k in options["group_by"]] for group in groups],
        "ids": viewer_payload.encode(codes, "<u4") if codes is not None else None,
        "x": viewer_payload.encode(values[x]),
        "lines": viewer_payload.encode(lines),
        "y": [viewer_payload.encode(values[key]) for key in options["y"]],
    }
    viewer_payload.write(path, "table_view.html", "%%TABLE%%", payload)
