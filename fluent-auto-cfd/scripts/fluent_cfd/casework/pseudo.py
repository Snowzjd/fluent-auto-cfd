"""Only the global automatic pseudo-time *scale* is writable on a proven Coupled Case."""

from __future__ import annotations

import math
import re
from statistics import median

KEYS = (
    "pseudo-transient-formulation?",
    "pseudo-auto-time-step?",
    "pseudo/autotime-lscale-option",
    "pseudo-auto-time-step-scale-factor",
)
MIN_SCALE = 1e-6
MAX_SCALE = 1e6


def settings(values):
    active, automatic, length, factor = (values.get(k) for k in KEYS)
    # Missing or user-specified options never become a default selector.
    scale = None
    if factor is not None and re.fullmatch(r"[+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?", factor):
        parsed = float(factor)
        if math.isfinite(parsed):
            scale = parsed
    return {
        "active": active == "#t",
        "automatic": automatic == "#t",
        "length_option": int(length) if length in ("0", "1") else None,
        "scale": scale,
    }


def qualified(info):
    """Require native CFF evidence; a pressure-based flag alone is insufficient."""
    p = info.get("pseudo_time") or {}
    zones = {z["kind"] for z in info.get("zones", ())}
    return (
        info.get("format") == "cff"
        and info.get("release") == "V221"
        and info.get("build") == 10213
        and not info["blocked"]
        and info["mode"] == "steady"
        and info["scheme"] == 24
        and not info["phases"]
        and "fluid" in zones
        and "solid" not in zones
        and p.get("active") is True
        and p.get("automatic") is True
        and type(p.get("length_option")) is int
        and p["length_option"] in (0, 1)
        and type(p.get("scale")) in (int, float)
        and MIN_SCALE <= p["scale"] <= MAX_SCALE
    )


def bounds(reference):
    return max(MIN_SCALE, reference / 16), reference


def configure(info, req, release, has_data):
    if not qualified(info) or release != "V221" or req.experimental:
        raise ValueError(
            "Steady --adaptive requires SIMPLE or a V221 Build 10213 single-phase fluid-only "
            "Coupled CFF Case with automatic global pseudo-time and length option 0 or 1. "
            "Omit --adaptive to retain this scheme."
        )
    source = info["pseudo_time"]
    reference = initial = source["scale"]
    if req.pseudo_resume is not None:
        resume = req.pseudo_resume
        if not has_data or source["length_option"] != resume.length_option:
            raise ValueError("Inconsistent pseudo-time resume metadata")
        reference, initial = resume.reference, resume.next_scale
    lower, upper = bounds(reference)
    if not lower <= source["scale"] <= upper or not lower <= initial <= upper:
        raise ValueError("Resumed pseudo-time scale outside the original Case limits")
    return {
        "reference": reference,
        "minimum": lower,
        "length_option": source["length_option"],
    }, initial


def validate(info, plan, control, *, saved=False):
    """Validate journal parameters and read them back at initial, final and reopen saves."""
    rule = plan.get("pseudo_time")
    scale = control.pseudo_scale
    if rule is None:
        if scale is not None:
            raise ValueError("No automatic pseudo-time plan")
        return
    if (
        not qualified(info)
        or plan["mode"] != "steady"
        or plan["release"] != "V221"
        or plan["convert"]
        or plan["simple"]
        or type(rule["length_option"]) is not int
        or info["pseudo_time"]["length_option"] != rule["length_option"]
        or control.pressure is not None
        or control.momentum is not None
        or control.subdivisions != 1
        or control.inner != 1
    ):
        raise ValueError("Automatic pseudo-time method or length option differs from the protected Case")
    reference = rule["reference"]
    lower, upper = bounds(reference)
    if (
        not MIN_SCALE <= reference <= MAX_SCALE
        or rule["minimum"] != lower
        or type(scale) not in (int, float)
        or not lower <= scale <= upper
    ):
        raise ValueError("Invalid pseudo-time scale or reference")
    if saved and not math.isclose(info["pseudo_time"]["scale"], scale, rel_tol=1e-10):
        raise ValueError("Saved pseudo-time scale differs from the applied control")


def change(rule, scale, cause):
    lower, upper = bounds(rule["reference"])
    if cause == "pseudo_recovery":
        return min(upper, scale * 1.2)
    if cause in ("numerical_failure", "pseudo_plateau"):
        return max(lower, scale / 2)
    raise ValueError("Unrecognized automatic pseudo-time adjustment")


def reason(ratios):
    """Use disjoint windows of actual iteration rows, independent of flux report spacing."""
    if len(ratios) < 4:
        return None
    size = min(10, len(ratios) // 2)
    first, last = median(ratios[:size]), median(ratios[-size:])
    if last > 1 and last >= 0.95 * first:
        return "pseudo_plateau"
    if first > 0 and last <= 0.25 * first:
        return "pseudo_recovery"
    return None
