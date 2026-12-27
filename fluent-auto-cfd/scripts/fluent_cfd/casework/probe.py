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


def _write_rows(writer, index, rows):
    # User-supplied zone names stay in JSON. CSV contains only numbers and a sample ID.
    for item in rows:
        point = item["center_m"]
        writer.writerow(
            [
                index,
                item["face_id"],
                item["c0_cell_id"],
                item["c1_cell_id"],
                point[0],
                point[1],
                point[2] if len(point) > 2 else None,
                item.get("area_m2"),
                item.get("length_m"),
                item["value"],
            ]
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
):
    """Cheap metadata by default. Saving evidence or requesting hashes selects full validation."""
    if fields and not zones:
        raise ValueError("Specify --zone with --field")
    if (phase or source) and not fields:
        raise ValueError("--phase and --source apply only to a requested --field")
    if (fields or list_fields) and not data:
        raise ValueError("Face values and --list-fields need a matching CFF --data file")
    if face_csv and not (output and fields):
        raise ValueError("--face-csv requires --output, --zone and --field")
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

        catalog = discover(case, data, info)
        if zones:
            catalog["zones"] = [z for z in catalog["zones"] if z["name"] in zones]
            if len(catalog["zones"]) != len(zones):
                raise ValueError("A requested zone is not a face zone")
        result["face_fields"] = catalog
    with ExitStack() as stack:
        root = stage = None
        if output is not None:
            root = fresh(output)
            stage = Path(stack.enter_context(TemporaryDirectory(prefix=".writing-", dir=root)))
        if fields:
            from .surfaces import sample_many

            samples = result["samples"] = []
            with ExitStack() as files:
                if face_csv:
                    stream = files.enter_context(
                        (stage / "face-values.csv").open("x", encoding="utf-8-sig", newline="")
                    )
                    writer = csv.writer(stream)
                    writer.writerow(
                        [
                            "sample",
                            "face_id",
                            "c0_cell_id",
                            "c1_cell_id",
                            "x_m",
                            "y_m",
                            "z_m",
                            "area_m2",
                            "length_m",
                            "value",
                        ]
                    )

                for zone in zones:
                    indexes = {key: len(samples) + n for n, key in enumerate(fields, 1)}

                    def write_part(key, rows, index=indexes):
                        _write_rows(writer, index[key], rows)

                    group = sample_many(
                        case,
                        data,
                        info,
                        zone,
                        fields,
                        phase=phase or "phase-1",
                        source=source or "native",
                        on_rows=write_part if face_csv else None,
                    )
                    samples.extend({"sample": indexes[key], **group[key]} for key in fields)
        if tuple(map(_stamp, paths)) != before:
            raise ValueError("Input changed during lookup. Retry with a completed, stationary file pair.")
        if output is not None:
            if face_csv:
                result["face_values_sha256"] = signature(stage / "face-values.csv")
            document(stage / "probe.json", result)
            if face_csv:
                (stage / "face-values.csv").rename(root / "face-values.csv")
            (stage / "probe.json").rename(root / "probe.json")
            result["saved"] = {"directory": str(root), "sha256": signature(root / "probe.json")}
    return result
