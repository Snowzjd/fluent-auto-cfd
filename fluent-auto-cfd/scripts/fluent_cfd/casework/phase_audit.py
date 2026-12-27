"""Offline command and replayable report tables for saved VOF/Lee checkpoints."""

from __future__ import annotations

import numpy as np

from ..results import document
from . import caseio, lee_audit
from .storage import bound, fresh, signature

SCHEMA = "vof-lee-diagnostics/v1"


def _meta(info):
    return {
        "schema": SCHEMA,
        "phase_model": info["phases"],
        "geometry_sha256": info["geometry_sha256"],
        "boundary_sha256": info["boundary_sha256"],
        "physics_sha256": info["physics_sha256"],
        "source_abs_tolerance_kg_m3_s": lee_audit.ATOL,
        "source_relative_tolerance": lee_audit.RTOL,
        "mass_flux_positive": "outward",
        "source_positive": "evaporation",
        "engineering_acceptance": None,
    }


def entry(label, clock, sample):
    return {"frame": label, **{k: clock[k] for k in ("iteration", "step", "time_s")}, **sample["audit"]}


def review_boundary_change(saved_dir, readback_dir, info, original, report, exceeded):
    """Allow an archive for *review only* if every external change is explained."""
    source_case = saved_dir / "final.cas.h5"
    saved_info = caseio.case_info(source_case)
    caseio.guard(saved_info, info, mode="transient")
    if not _same_numerics(saved_info, info):
        return None
    mesh = lee_audit.inventory(source_case, info)
    before = lee_audit.sample(
        saved_dir / "final.cas.h5", saved_dir / "final.dat.h5", info, mesh, native=original
    )
    after = lee_audit.sample(
        readback_dir / "readback.cas.h5", readback_dir / "readback.dat.h5", info, mesh, native=report
    )
    paired = lee_audit.compare(before, after, mesh)
    if not paired.get("consistent_with_lee_rebuild") or paired["changed_cell_fields"]:
        return None
    if any(
        p["status"] != "measured" for frame in (before, after) for p in frame["audit"]["ports"].values()
    ):
        return None
    reconstructed = {k for k, p in paired["ports"].items() if p["status"] == "exact_face_product"}
    if not reconstructed or any(
        not p["exact_pure_phase_factors"] or p["status"] not in ("unchanged", "exact_face_product")
        for p in paired["ports"].values()
    ):
        return None
    interior = {z["name"] for z in info["zones"] if z["kind"] == "interior"}
    for key in ("mass_kg_s", "liquid_kg_s", "vapor_kg_s"):
        if set(exceeded.get(key, ())) - reconstructed - {"Net"}:
            return None
        for zone, x in original[key].items():
            if zone not in reconstructed | interior | {"Net"} and report[key][zone] != x:
                return None
    return {
        "exceeded": exceeded,
        "saved": before["audit"],
        "readback": after["audit"],
        "comparison": paired,
    }


def _review(items, comparison=None):
    reasons = []
    for item in items:
        name = item["frame"]
        if item["lee"]["status"] != "within_tolerance":
            reasons.append(name + ":lee:" + item["lee"]["status"])
        for zone, flux in item["ports"].items():
            if flux["status"] != "measured":
                reasons.append(name + ":" + zone + ":" + flux["status"])
    if comparison is not None:
        if comparison["changed_cell_fields"]:
            reasons.append("readback:cell_fields_changed")
        if comparison.get("raw_delta", {}).get("exceed_count", 0):
            reasons.append("readback:raw_source_changed")
        for port, status in comparison["ports"].items():
            if status["status"] not in ("unchanged", "exact_face_product"):
                reasons.append("readback:" + port + ":" + status["status"])
    return reasons


def _outlet_history(items):
    """Exclude zero-step readbacks from physical-time statistics."""
    history = {}
    for frame in items:
        if frame["frame"] == "readback":
            continue
        for name, port in frame["ports"].items():
            if "reverse_to_inlet" not in port:
                continue
            stats = history.setdefault(
                name,
                {
                    "saved": 0,
                    "measured": 0,
                    "reverse": 0,
                    "mixed": 0,
                    "last_reverse_time_s": None,
                    "peak_reverse_kg_s": None,
                    "peak_time_s": None,
                },
            )
            stats["saved"] += 1
            if "reverse_kg_s" not in port:
                continue
            stats["measured"] += 1
            if port["reverse_faces"]:
                stats["reverse"] += 1
                stats["mixed"] += int(port["outward_faces"] > 0)
                stats["last_reverse_time_s"] = frame["time_s"]
            if stats["peak_reverse_kg_s"] is None or port["reverse_kg_s"] > stats["peak_reverse_kg_s"]:
                stats.update(
                    peak_reverse_kg_s=port["reverse_kg_s"],
                    peak_time_s=frame["time_s"] if port["reverse_faces"] else None,
                    reverse_to_inlet_at_peak=port["reverse_to_inlet"],
                )
    return history


def _finish(info, items, comparison):
    reasons = _review(items, comparison)
    reverse = [
        p.get("reverse_faces")
        for r in items
        for p in r["ports"].values()
        if p["kind"] != "pressure-far-field"
    ]
    observed = any(n for n in reverse if n is not None)
    if not observed and (not reverse or None in reverse):
        observed = None
    return {
        **_meta(info),
        "status": "review_required" if reasons else "checked",
        "review_reasons": reasons,
        "frames": items,
        "comparison": comparison,
        "reverse_flow_observed": observed,
        "outlet_history": _outlet_history(items),
    }


def _rows(summary):
    sources, ports = [], []
    for item in summary["frames"]:
        clock = {k: item[k] for k in ("frame", "iteration", "step", "time_s")}
        source = item["lee"]
        sources.append(
            {
                **clock,
                "status": source["status"],
                **source.get("delta", {}),
                **{
                    prefix + "_" + k: v
                    for prefix in ("native", "formula")
                    for k, v in source.get(prefix, {}).items()
                },
            }
        )
        for name, values in item["ports"].items():
            ports.append(
                {
                    **clock,
                    "zone": name,
                    **{k: v for k, v in values.items() if k != "matches_native_report"},
                    **{"matches_" + k: v for k, v in values.get("matches_native_report", {}).items()},
                }
            )
    return sources, ports


def tables(root, summary, verify=None):
    from .report import _csv

    sources, ports = _rows(summary)
    _csv(root, "lee-sources.csv", sources, verify)
    _csv(root, "port-directions.csv", ports, verify)


def _details(root, items, mesh, all_cells):
    from .report import _atom, _stream

    with _stream(root, "port-faces.csv", None) as out:
        out.writerow(
            [
                "frame",
                "zone",
                "native_face_id",
                "native_fluid_cell_id",
                "area_m2",
                "outward_mass_kg_s",
                "outward_volume_m3_s",
                "density_kg_m3",
                "liquid_outward_kg_s",
                "vapor_outward_kg_s",
                "liquid_fraction",
                "vapor_fraction",
            ]
        )
        for frame, sample in items:
            for name, values in sample["faces"].items():
                p = mesh["ports"][name]
                for index in range(len(p["area"])):
                    out.writerow(
                        [
                            frame,
                            _atom(name),
                            p["lo"] + index + 1,
                            p["cell_id"][index],
                            p["area"][index],
                            *(
                                values[key][index] if key in values else ""
                                for key in (
                                    "flux",
                                    "volume",
                                    "density",
                                    "liquid_flux",
                                    "vapor_flux",
                                    "liquid_alpha",
                                    "vapor_alpha",
                                )
                            ),
                        ]
                    )
    fluid = mesh["fluid"]
    ids = np.flatnonzero(fluid) + 1
    file = "lee-cells.csv" if all_cells else "lee-exceptions.csv"
    with _stream(root, file, None) as out:
        out.writerow(
            [
                "frame",
                "native_cell_id",
                "volume_m3",
                "temperature_k",
                "liquid_fraction",
                "vapor_fraction",
                "liquid_density_kg_m3",
                "vapor_density_kg_m3",
                "native_kg_m3_s",
                "formula_kg_m3_s",
                "absolute_error_kg_m3_s",
                "tolerance_ratio",
            ]
        )
        for frame, sample in items:
            values = sample["values"]
            computed = sample["computed"]
            raw = values.get("mass_transfer_raw")
            delta = ratio = None
            if raw is not None and computed is not None:
                delta = np.abs(raw[fluid] - computed)
                ratio = delta / (lee_audit.ATOL + lee_audit.RTOL * np.abs(raw[fluid]))
            if not all_cells and ratio is None:
                continue
            selected = range(len(ids)) if all_cells else np.flatnonzero(ratio > 1)
            for idx in selected:
                cell = ids[idx] - 1
                out.writerow(
                    [
                        frame,
                        cell + 1,
                        mesh["volumes"][cell],
                        *(
                            values[k][cell]
                            for k in (
                                "temperature_k",
                                "liquid_fraction",
                                "vapor_fraction",
                                "liquid_density_kg_m3",
                                "vapor_density_kg_m3",
                            )
                        ),
                        raw[cell] if raw is not None else "",
                        *(a[idx] if a is not None else "" for a in (computed, delta, ratio)),
                    ]
                )


def _bind(case, data, inspection):
    signature(case, inspection["files"]["source.cas.h5"])
    signature(data, inspection["files"]["source.dat.h5"])


def inspect_fields(case, data, inspection):
    info = inspection["case"]
    sample = lee_audit.sample(case, data, info, lee_audit.inventory(case, info))
    _bind(case, data, inspection)
    return sample["fields"], _finish(info, [entry("saved", inspection["restart"], sample)], None)


def _same_numerics(a, b):
    return all(a[k] == b[k] for k in ("dt", "pressure_relaxation", "momentum_relaxation"))


def _match(first, second):
    a, b = first["case"], second["case"]
    if not lee_audit.supported(b) or a["blocked"]:
        raise ValueError("Readback requires two supported protected CFF pairs")
    caseio.guard(a, b, mode="transient")
    if not _same_numerics(a, b):
        raise ValueError("Readback numerical settings differ")
    if any(first["restart"][k] != second["restart"][k] for k in ("step", "time_s", "iteration")):
        raise ValueError("Readback must use exactly the same physical clock and iteration")
    if first["files"] == second["files"]:
        raise ValueError("Identical file pairs do not demonstrate a readback")


def run(args):
    if args.data is None:
        raise ValueError("phase-audit requires --data")
    if bool(args.readback_case) != bool(args.readback_data):
        raise ValueError("Supply --readback-case and --readback-data together")
    if not args.readback_case and (args.readback_sha256 or args.readback_data_sha256):
        raise ValueError("Readback SHA-256 requires a readback pair")
    if args.cell_csv and not args.output:
        raise ValueError("--cell-csv requires --output")
    saved = caseio.inspect(
        args.case,
        args.data,
        sha256_case=args.sha256_case,
        sha256_data=args.sha256_data,
        allow_renamed=args.allow_renamed_pair,
    )
    info = saved["case"]
    mesh = lee_audit.inventory(args.case, info)
    left = lee_audit.sample(args.case, args.data, info, mesh)
    frames = [entry("saved", saved["restart"], left)]
    items = [("saved", left)]
    sources = {"saved": saved["files"]}
    renames = {"saved": saved["renamed_pair"]}
    comparison = None
    if args.readback_case:
        other = caseio.inspect(
            args.readback_case,
            args.readback_data,
            sha256_case=args.readback_sha256,
            sha256_data=args.readback_data_sha256,
            allow_renamed=args.allow_renamed_pair,
        )
        _match(saved, other)
        right = lee_audit.sample(args.readback_case, args.readback_data, other["case"], mesh)
        frames.append(entry("readback", other["restart"], right))
        items.append(("readback", right))
        sources["readback"] = other["files"]
        renames["readback"] = other["renamed_pair"]
        comparison = lee_audit.compare(left, right, mesh)
        _bind(args.readback_case, args.readback_data, other)
    _bind(args.case, args.data, saved)
    result = {
        **_finish(info, frames, comparison),
        "solver_started": False,
        "files": sources,
        "renamed_pair": renames,
        "verified_solver_session": False,
        "case_restrictions": info["blocked"],
    }
    if args.strict:
        result["passed"] = not result["review_reasons"]
    if args.output:
        folder = fresh(args.output)
        tables(folder, result)
        _details(folder, items, mesh, args.cell_csv)
        result["table_sha256"] = {path.name: signature(path) for path in sorted(folder.glob("*.csv"))}
        document(folder / "phase-audit.json", result)
        result["output"] = str(folder)
        result["audit_sha256"] = signature(folder / "phase-audit.json")
    return result


def archive(checked):
    """Sample the first saved state, each accepted checkpoint and the zero-step readback."""
    root = checked["root"]
    manifest = checked["manifest"]
    folders = [i["name"] for i in manifest["attempts"] if i["verdict"] == "saved"]
    parts = checked["parts"]
    if not folders or folders[-1] != manifest["checkpoint"] or len(folders) != len(parts):
        raise ValueError("Ambiguous accepted VOF checkpoints")
    info = checked["bundle"]["source"]["case"]
    mesh = lee_audit.inventory(bound(root, folders[0] + "/initial.cas.h5"), info)
    frames = []

    def collect(label, stem, clock, native=None):
        case = bound(root, stem + ".cas.h5")
        data = bound(root, stem + ".dat.h5")
        sampled = lee_audit.sample(case, data, info, mesh, native=native)
        signature(case, manifest["files"][stem + ".cas.h5"])
        signature(data, manifest["files"][stem + ".dat.h5"])
        frames.append(entry(label, clock, sampled))
        return sampled

    collect("initial", folders[0] + "/initial", parts[0]["initial"])
    for folder, part in zip(folders, parts, strict=True):
        left = collect(folder, folder + "/final", part["final"], part["records"][-1])
    comparison = None
    if readback := manifest.get("readback"):
        right = collect("readback", "reopen/readback", readback["saved"], readback["report"])
        comparison = lee_audit.compare(left, right, mesh)
    result = _finish(info, frames, comparison)
    if readback and readback.get("review"):
        result["status"] = "review_required"
        result["review_reasons"].append("native_reopen:" + readback["review"])
    return result
