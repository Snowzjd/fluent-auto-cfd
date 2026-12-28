"""Check field differences against an explicitly supplied, same-model reference."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from . import caseio, probe, section, surfaces
from .storage import canonical

_SAME = (
    "geometry_sha256",
    "boundary_sha256",
    "physics_sha256",
    "dimension",
    "cellCount",
    "faceCount",
    "nodeCount",
    "release",
    "build",
    "mode",
    "energy",
    "phases",
    "udf",
    "zones",
)


def clock(bundle):
    record = bundle["restart"]
    if bundle["case"]["mode"] == "transient":
        return f"t = {record['time_s']:.10g} s, step {record['step']}"
    return f"iteration {record['iteration']}"


def same_model(current, other):
    for key in _SAME:
        if canonical(current.get(key)) != canonical(other.get(key)):
            raise ValueError(f"Reference Case differs in {key}. No resampling or cross-model subtraction")
    if not all(current.get(key) for key in _SAME[:3]):
        raise ValueError("Comparisons require complete geometry, boundary and physics identities")


@contextmanager
def compare(args, current, reader, phase, active, zone_names):
    if not args.reference:
        yield None, None
        return
    case, data = args.reference
    hashes = args.reference_sha256 or (None, None)
    stamps = probe._stamp(case), probe._stamp(data)
    baseline = caseio.inspect(
        case, data, allow_renamed=args.allow_renamed_pair, sha256_case=hashes[0], sha256_data=hashes[1]
    )
    same_model(current["case"], baseline["case"])
    with surfaces._reading(case, data, baseline["case"]) as ref:
        if (
            reader.cells != ref.cells
            or reader.model != ref.model
            or reader.components != ref.components
            or reader.aliases != ref.aliases
            or reader.phases.keys() != ref.phases.keys()
        ):
            raise ValueError("Reference has a different cell or phase inventory")
        zones = section.cell_zones(ref, zone_names)
        common = section.active_zones(ref, phase, zones, list(active), bool(zone_names))
        if common != active:
            raise ValueError("Reference field coverage differs for the selected zones")
        yield (
            ref,
            {
                "operation": "current_minus_reference",
                "source_files": baseline["files"],
                "renamed_pair": baseline["renamed_pair"],
                "restart": baseline["restart"],
                "clock": clock(baseline),
                "source_restrictions": baseline["case"]["blocked"],
            },
        )
    if stamps != (probe._stamp(case), probe._stamp(data)):
        raise ValueError("Reference files changed during comparison")


def difference(values, reference):
    if values.shape != reference.shape or not np.array_equal(np.isfinite(values), np.isfinite(reference)):
        raise ValueError("Reference data coverage differs on the selected cells")
    try:
        with np.errstate(over="raise", invalid="raise"):
            delta = values - reference
    except FloatingPointError as exc:
        raise ValueError("Nonfinite difference of cell fields") from exc
    if np.isinf(delta).any():
        raise ValueError("Nonfinite difference of cell fields")
    return delta
