"""Read-only discovery of saved CFF series from internal file references and clocks."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path

import h5py

from . import caseio, probe
from .storage import directory

_DEFAULT = "*.dat.h5"


def _files(folder, pattern):
    if pattern is None:
        pattern = _DEFAULT
    if not pattern or any(c in pattern for c in ("/", "\\", ":", "\0")):
        raise ValueError("--data-pattern must match local filenames, not directories")
    cases, saves = [], []
    for p in sorted(folder.iterdir(), key=lambda p: (p.name.lower(), p.name)):
        lower = p.name.lower()
        if lower.endswith(".cas.h5"):
            cases.append(p)
        elif lower.endswith(".dat.h5") and fnmatch.fnmatchcase(lower, pattern.lower()):
            saves.append(p)
    return cases, saves


def _names(path):
    name = path.name.lower()
    return {name, name[:-3], name[:-7]}


def _ref(data):
    # Use a reference only as a key in the local index. Never open a path
    # from an untrusted CFF header, even if it points to a real file.
    p, _ = caseio.source_path(data, "dat")
    with h5py.File(p, "r") as f:
        saved = caseio._text(f, "settings/Case File")
    name = Path(saved.replace("\\", "/")).name
    if not name or name in (".", ".."):
        raise ValueError("Empty Case reference. Supply explicitly verified --pair inputs")
    return name


def _inspect(case, data, cache):
    if case not in cache:
        info = caseio.case_info(case, clock_details=True, metadata_only=True)
        cache[case] = info
    info = cache[case]
    clock, _ = caseio._check_paired_data(
        case, ".cas.h5", data, info, allow_renamed=False, clock_details=True
    )
    return info, clock


def _order(pairs, issues):
    """A label in the filename never overrides a clock stored by the solver."""
    from .history import _clock

    if not pairs:
        return None
    first = pairs[0]
    fields = ("mode", "release", "build", "dimension", "cells")
    for row in pairs[1:]:
        different = [k for k in fields if first[k] != row[k]]
        if different:
            issues.append(
                {"data": row["data"], "error": f"Incompatible with {first['data']}: {', '.join(different)}"}
            )
    if len({p["mode"] for p in pairs}) > 1:
        return None
    mode = first["mode"]
    axis = "time_s" if mode == "transient" else "iteration"
    pairs.sort(key=lambda p: (p[axis], p["iteration"], p["data"]))
    prev = None
    for row in pairs:
        try:
            _clock(row, prev, mode)
        except ValueError as exc:
            prior = f" after {prev['data']}" if prev else ""
            issues.append({"data": row["data"], "error": str(exc) + prior})
        prev = row
    return axis


def scan(folder, pattern=None, *, strict=False):
    """List candidates without opening geometry buffers, hashing files, or writing output."""
    root = directory(Path(os.path.abspath(Path(folder).expanduser())))
    cases, datafiles = _files(root, pattern)
    index = {}
    for path in cases:
        for key in _names(path):
            index.setdefault(key, []).append(path)
    used, cache, stamps = set(), {}, {}
    pairs, issues = [], []
    if not datafiles:
        issues.append({"data": None, "error": "No matching .dat.h5 files in the selected folder"})
    for data in datafiles:
        try:
            stamps[data] = probe._stamp(data)
            ref = _ref(data)
            matches = index.get(ref.lower(), [])
            if not matches:
                raise ValueError(
                    f"No local Case matching {ref!r}. Check the Case reference or supply --pair"
                )
            if len(matches) != 1:
                raise ValueError(f"Ambiguous reference {ref!r}: {', '.join(p.name for p in matches)}")
            case = matches[0]
            if case not in stamps:
                stamps[case] = probe._stamp(case)
            info, clock = _inspect(case, data, cache)
            transient = info["mode"] == "transient"
            pairs.append(
                {
                    "case": case.name,
                    "data": data.name,
                    "case_reference": ref,
                    "mode": info["mode"],
                    "release": info["release"],
                    "build": info["build"],
                    "dimension": info["dimension"],
                    "cells": info["cellCount"],
                    "iteration": clock["iteration"],
                    "step": clock["step"] if transient else None,
                    "time_s": clock["time_s"] if transient else None,
                    "saved_dt_s": clock.get("saved_dt_s") if transient else None,
                }
            )
            used.add(case)
        except (KeyError, ValueError, OSError, RuntimeError, IndexError, TypeError, OverflowError) as exc:
            issues.append({"data": data.name, "error": str(exc)})
    axis = _order(pairs, issues)
    if (cases, datafiles) != _files(root, pattern) or any(probe._stamp(p) != s for p, s in stamps.items()):
        raise ValueError("The selected Case/Data files changed during catalog discovery")
    return {
        "status": "review_required" if issues else "indexed",
        "solver_started": False,
        "geometry_verified": False,
        "checksums_computed": False,
        "data_pattern": pattern or _DEFAULT,
        "series_candidate": len(pairs) >= 2 and not issues,
        "axis": axis,
        "matched_files": len(datafiles),
        "pairs": pairs,
        "issues": issues,
        "unreferenced_cases": [c.name for c in cases if c not in used],
        **({"passed": not issues} if strict else {}),
    }


def selection(folder, pattern):
    root = directory(Path(os.path.abspath(Path(folder).expanduser())))
    report = scan(root, pattern)
    if report["issues"]:
        item = report["issues"][0]
        raise ValueError(
            f"{item['data'] or 'Series'}: {item['error']}. Check case catalog or narrow --data-pattern"
        )
    if len(report["pairs"]) < 2:
        raise ValueError(
            "A directory series needs at least two paired saves. Use case slice or case probe for one pair"
        )
    names = [
        {"case": p["case"], "data": p["data"], "reference": p["case_reference"]} for p in report["pairs"]
    ]
    frames = [(root / p["case"], root / p["data"], None, f"save-{i:04d}") for i, p in enumerate(names, 1)]
    source = {
        "type": "directory",
        "status": "snapshots_only",
        "data_pattern": report["data_pattern"],
        "ordered_by": report["axis"],
        "pairs": names,
    }
    return frames, source, None


def check_selection(folder, source):
    """Detect additional saves or new ambiguities which appeared during extraction."""
    root = Path(folder).expanduser()
    cases, datafiles = _files(root, source["data_pattern"])
    if {p.name for p in datafiles} != {row["data"] for row in source["pairs"]}:
        raise ValueError("Directory series changed during extraction")
    lookup = {}
    for p in cases:
        for k in _names(p):
            lookup.setdefault(k, set()).add(p.name)
    for row in source["pairs"]:
        if lookup.get(row["reference"].lower()) != {row["case"]}:
            raise ValueError("Directory Case reference changed during extraction")
