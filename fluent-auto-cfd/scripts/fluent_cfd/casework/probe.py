"""Read-only Case lookup with optional native face samples. Never creates a solver request."""

from __future__ import annotations

import csv
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from ..results import document
from . import caseio
from .storage import fresh, regular, signature


def _stamp(path):
    st = regular(path).stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


_GEOMETRY = ("face_id", "c0_cell_id", "c1_cell_id", "x_m", "y_m", "z_m", "area_m2", "length_m")
_STATS = (
    "min",
    "max",
    "sum",
    "area_weighted_mean",
    "length_weighted_mean",
    "mass_weighted_mean",
    "positive_mass_weighted_mean",
    "negative_mass_weighted_mean",
)
_FLOW = (
    "unit",
    "direction",
    "positive",
    "negative",
    "net",
    "positive_count",
    "negative_count",
    "zero_count",
)


def _label(text):
    # A noncanonical zone can still be inspected offline. Protect spreadsheet text
    # cells while keeping the exact user-supplied name in probe.json.
    if text.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠")) or any(
        c in text for c in "\t\r\n"
    ):
        return "'" + text
    return text


def _geometry(item):
    point = item["center_m"]
    return (
        item["face_id"],
        item["c0_cell_id"],
        item["c1_cell_id"],
        point[0],
        point[1],
        point[2] if len(point) > 2 else None,
        item.get("area_m2"),
        item.get("length_m"),
    )


def _summary(path, samples):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "sample",
                "zone_id",
                "zone",
                "phase",
                "source",
                "field",
                "unit",
                "count",
                "area_m2",
                "length_m",
                *_STATS,
                *("flow_" + k for k in _FLOW),
            )
        )
        for s in samples:
            flow = s["flow"] or {}
            writer.writerow(
                (
                    s["sample"],
                    s["id"],
                    _label(s["zone"]),
                    s["phase"],
                    s["source"],
                    s["field"],
                    s["unit"],
                    s["count"],
                    s.get("area_m2"),
                    s.get("length_m"),
                    *(s["stats"].get(k) for k in _STATS),
                    *(flow.get(k) for k in _FLOW),
                )
            )


def query(
    case: Path,
    data: Path | None = None,
    *,
    zones=(),
    fields=(),
    phase=None,
    source=None,
    list_fields=False,
    strict=False,
    sha256_case=None,
    sha256_data=None,
    allow_renamed=False,
    output=None,
    face_csv=False,
    face_wide=False,
    on_flow=None,
):
    """Cheap metadata by default. Saving evidence or requesting hashes selects full validation."""
    if fields and not zones:
        raise ValueError("Specify --zone with --field")
    if (phase or source) and not fields:
        raise ValueError("--phase and --source apply only to a requested --field")
    if (fields or list_fields) and not data:
        raise ValueError("Face values and --list-fields need a matching CFF --data file")
    if face_csv and face_wide:
        raise ValueError("Choose --face-csv or --face-wide")
    per_face = face_csv or face_wide
    if per_face and not (output and fields):
        raise ValueError("--face-csv or --face-wide requires --output, --zone and --field")
    if list_fields and fields:
        raise ValueError("Choose --list-fields or --field, not both")
    paths = (case, data) if data else (case,)
    before = tuple(map(_stamp, paths))
    sealed = bool(strict or output is not None or sha256_case is not None or sha256_data is not None)
    if sealed:
        snapshot = caseio.inspect(
            case,
            data,
            sha256_case=sha256_case,
            sha256_data=sha256_data,
            allow_renamed=allow_renamed,
            clock_details=True,
        )
    else:
        snapshot = caseio.metadata(case, data, allow_renamed=allow_renamed)
    info = snapshot["case"]
    # A partial lookup has no geometry fingerprint. Do not mistake it for a legacy input.
    if (fields or list_fields) and info["format"] != "cff":
        raise ValueError("Native face queries require .cas.h5 and .dat.h5")
    zones = list(dict.fromkeys(zones))
    fields = list(dict.fromkeys(fields))
    if missing := set(zones) - {z["name"] for z in info["zones"]}:
        raise ValueError(f"Unknown zone {sorted(missing)!r}. Query without --zone to list available names.")
    result = {
        "schema": "fluent-case-probe/v1",
        "status": "queried",
        "launched": False,
        "input_check": "full" if sealed else "metadata_only",
        "complete_mesh_fingerprint": info.get("geometry_sha256") is not None,
        "case": {k: v for k, v in info.items() if sealed or not k.endswith("_sha256")},
        "restart": snapshot["restart"],
        "renamed_pair": snapshot["renamed_pair"],
    }
    if info["mode"] == "steady":
        # The dormant transient defaults on a steady case have no physical meaning here.
        for key in ("dt", "inner"):
            result["case"].pop(key, None)
    if sealed:
        result["files"] = snapshot["files"]
    if zones:
        result["case"]["zones"] = [z for z in info["zones"] if z["name"] in zones]
    if list_fields:
        from .surfaces import discover

        result["face_fields"] = discover(case, data, info, zones=zones)
    with ExitStack() as stack:
        root = stage = None
        if output is not None:
            root = fresh(output)
            stage = Path(stack.enter_context(TemporaryDirectory(prefix=".writing-", dir=root)))
        if fields:
            from .surfaces import sample_zones

            samples = result["samples"] = []
            with ExitStack() as files:
                if per_face:
                    stream = files.enter_context(
                        (stage / "face-values.csv").open("x", encoding="utf-8-sig", newline="")
                    )
                    writer = csv.writer(stream)
                    header = (
                        ("zone_id", "zone", "phase", "source", *_GEOMETRY, *fields)
                        if face_wide
                        else ("sample", *_GEOMETRY, "value")
                    )
                    writer.writerow(header)

                    def write_table(ident, name, domain, origin, rows):
                        prefix = (ident, _label(name), domain, origin)
                        writer.writerows((*prefix, *_geometry(item), *item["values"]) for item in rows)

                indexes = {
                    (zone, key): i * len(fields) + j
                    for i, zone in enumerate(zones)
                    for j, key in enumerate(fields, 1)
                }

                def write_part(zone, key, rows):
                    index = indexes[zone, key]
                    writer.writerows((index, *_geometry(item), item["value"]) for item in rows)

                groups = sample_zones(
                    case,
                    data,
                    info,
                    zones,
                    fields,
                    phase=phase or "phase-1",
                    source=source or "native",
                    on_rows=write_part if face_csv else None,
                    on_table=write_table if face_wide else None,
                    **({"on_flow": on_flow} if on_flow is not None else {}),
                )
                samples.extend(
                    {"sample": number, **groups[zone][key]} for (zone, key), number in indexes.items()
                )
        if tuple(map(_stamp, paths)) != before:
            raise ValueError("Input changed during lookup. Retry with a completed, stationary file pair.")
        if output is not None:
            if fields:
                _summary(stage / "face-summary.csv", result["samples"])
                result["face_summary_sha256"] = signature(stage / "face-summary.csv")
            if per_face:
                result["face_values_layout"] = "wide" if face_wide else "long"
                result["face_values_sha256"] = signature(stage / "face-values.csv")
            document(stage / "probe.json", result)
            if fields:
                (stage / "face-summary.csv").rename(root / "face-summary.csv")
            if per_face:
                (stage / "face-values.csv").rename(root / "face-values.csv")
            (stage / "probe.json").rename(root / "probe.json")
            result["saved"] = {"directory": str(root), "sha256": signature(root / "probe.json")}
    return result
