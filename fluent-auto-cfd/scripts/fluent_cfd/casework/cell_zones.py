"""Independent full-domain statistics for imported Fluent CFF snapshots."""

from __future__ import annotations

import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..results import document
from . import (
    caseio,
    cell_outputs,
    cell_stats,
    field_pair,
    fields,
    probe,
    section,
    slices,
    surfaces,
)
from .figure_export import export_options, settings
from .storage import bound, canonical, directory, read_json, signature, staged_output

_SCHEMA = "fluent-cell-zones/v1"
_RECEIPT = "cells.json"


def _select(args):
    if (
        not args.data
        or not args.case.name.lower().endswith(".cas.h5")
        or not args.data.name.lower().endswith(".dat.h5")
    ):
        raise ValueError("Select a .cas.h5 and .dat.h5 pair for cell statistics")
    keys = list(dict.fromkeys(args.field))
    if args.list_fields:
        if (
            keys
            or args.axis
            or args.csv
            or args.exceptions
            or args.bins is not None
            or args.bounds
            or args.reference
            or args.reference_sha256
            or args.cells_sha256
            or args.dpi is not None
            or args.formats
            or not args.plots
        ):
            raise ValueError("--list-fields accepts only cell zone, phase and input identity options")
        return None
    if not keys:
        raise ValueError("Choose at least one --field from case cells --list-fields")
    if args.reference_sha256 and not args.reference:
        raise ValueError("--reference-sha256 requires --reference")
    if args.cells_sha256 and not args.verify:
        raise ValueError("--cells-sha256 requires --verify")
    if args.bins is not None and (not args.axis or not 1 <= args.bins <= 4096):
        raise ValueError("--bins needs --axis and a value from 1 through 4096")
    if args.bounds is not None and (
        len(keys) != 1 or not all(map(math.isfinite, args.bounds)) or args.bounds[0] > args.bounds[1]
    ):
        raise ValueError("--bounds requires one field and finite LOW <= HIGH")
    if args.exceptions and not args.bounds:
        raise ValueError("--exceptions requires --bounds")
    return {
        "zones": list(dict.fromkeys(args.zone)),
        "fields": keys,
        "phase": args.phase or "phase-1",
        "axes": list(dict.fromkeys(args.axis)),
        "bins": (args.bins or 32) if args.axis else None,
        "bounds": args.bounds,
        "detail": "all" if args.csv else "exceptions" if args.exceptions else None,
        "comparison": bool(args.reference),
        "figure_export": settings(args.plots, args.dpi, args.formats),
    }


def _geometry(case, info):
    arrays = fields.geometry(case, info)
    xyz = arrays["xyz"]
    extents = np.stack([xyz.min(axis=0), xyz.max(axis=0)], axis=1)
    if info["dimension"] == 2:
        cut = section.planar_polygons(arrays)
        area, centers = section.polygon_measures(cut)
        return area, centers, extents, {"weight": "planar_area", "unit": "m2"}
    from ..post.cell_geometry import integrate_cells

    integrated = integrate_cells(arrays)
    return (
        integrated.pop("volumes_m3"),
        integrated.pop("centers_m"),
        extents,
        {"weight": "volume", "unit": "m3", **integrated},
    )


def _sample(reader, phase, key, ids):
    if key == "speed":
        total = None
        for part in reader.components:
            values = _sample(reader, phase, part, ids)
            total = values if total is None else np.hypot(total, values)
        if total is None:
            raise ValueError("No velocity components on the selected zone")
        return total
    return surfaces._gather(reader.field(phase, "cell", section.variable(key)[0]), ids)


def _cautions(key, values, name):
    observations = {
        "field": key,
        "min": float(values.min()),
        "max": float(values.max()),
        "scope": "combined",
    }
    return [name + note for note in slices._warnings([observations])]


def _analyze(root, meta, reader, reference, zone, active, integrals, idx, outputs):
    options = meta["selection"]
    section_id = slice(zone.lo, zone.hi)
    weights, centers, extents = integrals
    weight, center = weights[section_id], centers[section_id]
    ids = np.arange(zone.lo, zone.hi)
    prefix = f"zone-{idx:03d}"
    profiles = {}
    for axis in options["axes"]:
        k = "xyz".index(axis)
        profiles[axis] = cell_stats.bins(center[:, k], weight, extents[k], options["bins"])
    record = {
        "id": zone.id,
        "name": zone.name,
        "kind": zone.kind,
        "fields": [],
        "missing": [],
        "count": zone.count,
        "measure": math.fsum(weight),
    }
    details = {}
    for key in options["fields"]:
        if zone.id not in active[key]:
            record["missing"].append(key)
            continue
        current = _sample(reader, meta["phase"], key, ids)
        warnings = _cautions(key, current, "当前场 · ")
        values = current
        if reference is not None:
            original = _sample(reference, meta["phase"], key, ids)
            warnings += _cautions(key, original, "参考场 · ")
            values = field_pair.difference(current, original)
            if options["detail"]:
                details["current_" + key] = current
                details["reference_" + key] = original
        if options["detail"]:
            details[("delta_" if reference is not None else "") + key] = values
        stats, levels, cdf = cell_stats.summarize(values, weight, center, zone.lo + 1, options["bounds"])
        if reference is not None:
            stats["current_mean"] = cell_stats.moments(current, weight)["weighted_mean"]
            stats["reference_mean"] = cell_stats.moments(original, weight)["weighted_mean"]
        if key == "vof":
            # VOF is already a dimensionless share of this geometric measure.
            # Keep its signed change when comparing two native cell fields.
            stats["phase_measure"] = math.fsum(values * weight)
        if options["bounds"] and stats["band"]["inside"]["cells"] != zone.count:
            warnings.append("存在超出用户区间的单元。")
        item = {
            "field": key,
            "unit": section.unit(key),
            "statistics": stats,
            "warnings": warnings,
            "profiles": [],
            "images": [],
        }
        record["fields"].append(item)
        outputs.summary(zone, item)
        base = f"{prefix}-{key}"
        if options["figure_export"]:
            item["images"].append(cell_outputs.distribution(root, base, meta, zone, item, levels, cdf))
        for axis, group in profiles.items():
            curve = cell_stats.profile(values, weight, group)
            item["profiles"].append({"axis": axis, "occupied": int(np.count_nonzero(group["count"]))})
            outputs.profile(zone, item, axis, group, curve)
            if options["figure_export"]:
                item["images"].append(
                    cell_outputs.plot_profile(root, base, meta, zone, item, axis, group, curve)
                )
    if details:
        file = prefix + "-cells.csv"
        record["detailed_rows"] = cell_outputs.detail(
            root / file, options, weight, center, zone.lo + 1, details
        )
        record["csv"] = file
    return record


def _build(root, args, bundle, options):
    info = bundle["case"]
    with ExitStack() as stack:
        reader = stack.enter_context(surfaces._reading(args.case, args.data, info))
        if reader.dim == 2 and "z" in options["axes"]:
            raise ValueError("A two-dimensional mesh has no z coordinate")
        phase = section.phase_name(reader, options["phase"])
        zones = section.cell_zones(reader, options["zones"])
        active = section.active_zones(reader, phase, zones, options["fields"], bool(options["zones"]))
        other, reference = stack.enter_context(
            field_pair.compare(args, bundle, reader, phase, active, options["zones"])
        )
        weights, centers, extents, geo = _geometry(args.case, info)
        meta = {
            "schema": _SCHEMA,
            "selection": options,
            "source_files": bundle["files"],
            "geometry_sha256": info["geometry_sha256"],
            "renamed_pair": bundle["renamed_pair"],
            "source_restrictions": info["blocked"],
            "clock": field_pair.clock(bundle),
            "mode": info["mode"],
            "restart": bundle["restart"],
            "reference": reference,
            "phase": phase,
            "phase_label": section.phase_label(phase, reader.aliases),
            "model": reader.model,
            "geometry": geo,
            "mesh_extent_m": extents.tolist(),
            "zones": [],
            "solver_started": False,
            "engineering_acceptance": None,
        }
        if options["figure_export"]:
            stack.enter_context(export_options(**options["figure_export"]))
        outputs = cell_outputs.Tables(stack, root, meta)
        for z in zones:
            if not any(z.id in ids for ids in active.values()):
                continue
            record = _analyze(
                root,
                meta,
                reader,
                other,
                z,
                active,
                (weights, centers, extents),
                len(meta["zones"]) + 1,
                outputs,
            )
            meta["zones"].append(record)
    warnings = any(f["warnings"] for z in meta["zones"] for f in z["fields"])
    meta["status"] = "review_required" if warnings else "measured"
    cell_outputs.html(root / "index.html", meta)
    meta["files"] = {p.name: signature(p) for p in sorted(root.iterdir())}
    document(root / _RECEIPT, meta)
    return meta


def run(args):
    options = _select(args)
    before = probe._stamp(args.case), probe._stamp(args.data)
    full = bool(options or args.strict or args.sha256_case or args.sha256_data)
    if full:
        bundle = caseio.inspect(
            args.case,
            args.data,
            allow_renamed=args.allow_renamed_pair,
            sha256_case=args.sha256_case,
            sha256_data=args.sha256_data,
        )
    else:
        bundle = caseio.metadata(args.case, args.data, allow_renamed=args.allow_renamed_pair)
    if options is None:
        with surfaces._reading(args.case, args.data, bundle["case"]) as reader:
            catalog = section.catalog(reader, args.zone, args.phase)
        if before != (probe._stamp(args.case), probe._stamp(args.data)):
            raise ValueError("Files changed during cell discovery")
        return {
            "status": "listed",
            "solver_started": False,
            "cell_fields": catalog,
            "input_check": "full" if full else "metadata_only",
            "mode": bundle["case"]["mode"],
        }
    verifying = args.verify is not None
    with ExitStack() as stack:
        if verifying:
            root = directory(args.verify.resolve())
            manifest = bound(root, _RECEIPT)
            expected = signature(manifest, args.cells_sha256)
            original = read_json(manifest)
            if original.get("schema") != _SCHEMA or canonical(original.get("selection")) != canonical(
                options
            ):
                raise ValueError("Use the original cell statistics settings for verification")
            stage = Path(stack.enter_context(TemporaryDirectory(prefix="cfd-cells-")))
        else:
            root = args.output.resolve()
            stage = stack.enter_context(staged_output(args.output, _RECEIPT))
        meta = _build(stage, args, bundle, options)
        if before != (probe._stamp(args.case), probe._stamp(args.data)):
            raise ValueError("Case or Data changed while analyzing cell zones")
        if verifying:
            if canonical(original) != canonical(meta) or {p.name for p in root.iterdir()} != {
                _RECEIPT,
                *meta["files"],
            }:
                raise ValueError("Cannot reproduce cell statistics and export inventory")
            for key, value in meta["files"].items():
                signature(bound(root, key), value)
            signature(manifest, expected)
        else:
            expected = signature(stage / _RECEIPT)
    return {
        "status": meta["status"],
        "solver_started": False,
        "engineering_acceptance": None,
        "output": str(root),
        "cells_sha256": expected,
        "verified": verifying,
        "integrity": "pinned" if args.cells_sha256 else "self_consistency",
        "phase": meta["phase"],
        "zones": meta["zones"],
        "geometry": meta["geometry"],
        "clock": meta["clock"],
        "reference": meta["reference"],
        **({"passed": meta["status"] != "review_required"} if args.strict else {}),
    }
