"""Explain fixed-step rejection with the same precision intervals used by G3.

These views are derived after replay. They do not rewrite the archived verdict,
replace stepwise checks by endpoint energy, or change historical diagnostics.
"""
from __future__ import annotations

from math import isfinite

from .conservation import _bounded

_DOMAINS = ("hot", "cold", "solid", "global")


def _interval(residual, reference, bound, limit, status):
    if (any(type(x) not in (float, int) or not isfinite(x) for x in (residual, reference, bound, limit))
            or reference < 0 or bound < 0 or not 0 < limit <= 1):
        raise ValueError("Invalid energy precision interval")
    ratio, expected = _bounded(residual, reference, bound, limit)
    if status != expected:
        raise ValueError("Energy status disagrees with the original G3 precision interval")
    return {"status": status, "residual": residual, "reference": reference, "precision": bound,
            "ratio": ratio, "lower": max(0., abs(residual)-bound)/reference if reference else None,
            "upper": (abs(residual)+bound)/reference if reference else None,
            "precision_exceeds_limit": bound > limit * reference if reference else None}


def energy_issues(verdict, limit):
    """Return details only if a per-step or integrated energy test was rejected."""
    checks = verdict["checks"]
    if checks.get("step_energy") is not False and checks.get("cumulative_energy") is not False:
        return None
    rows, cumulative = [], {}
    steps = verdict["step_details"]
    if not steps or len(steps) != verdict["step"]:
        raise ValueError("Missing transient energy evidence")
    for number, step in enumerate(steps, 1):
        if step["step"] != number:
            raise ValueError("Nonconsecutive step energy history")
        b = step["balance"]
        for domain in _DOMAINS:
            row = _interval(b["residual_w"][domain], b["reference_w"][domain],
                            b["precision_w"][domain], limit, b["precision_status"][domain])
            if row["status"] != "pass":
                rows.append({"step": number, "time_s": step["time_s"], "domain": domain,
                             "storage_precision_w": (sum(b["storage_precision_w"].values()) if domain == "global"
                                                     else b["storage_precision_w"][domain]), **row})
    for domain in _DOMAINS:
        item = verdict["cumulative"][domain]
        cumulative[domain] = _interval(item["residual_j"], item["reference_j"], item["precision_j"],
                                       limit, item["precision_status"])
    if (checks["step_energy"] is not (not rows)
            or checks["cumulative_energy"] is not all(r["status"] == "pass" for r in cumulative.values())):
        raise ValueError("Inconsistent transient energy rejection summary")
    counts = {}
    for status in ("unresolved", "fail"):
        selected = [row for row in rows if row["status"] == status]
        counts[status] = {"step_ids": sorted({row["step"] for row in selected}),
                          "step_domain_count": len(selected),
                          "cumulative_domains": [d for d, row in cumulative.items() if row["status"] == status]}
    return {"relative_limit": limit, "steps": len(steps), "counts": counts,
            "issues_w": rows, "cumulative_j": cumulative,
            "scope": "Absolute balance error interval using native printed precision. Diagnostic only."}


def energy_findings(issues):
    observations = []
    for status, text in (
        ("unresolved", "瞬态能量核算的打印精度或参考量不足，无法证明满足守恒门槛。"),
        ("fail", "计入打印误差后，瞬态能量不平衡的下界仍超出守恒门槛。"),
    ):
        detail = issues["counts"][status]
        if detail["step_ids"] or detail["cumulative_domains"]:
            observations.append({"code": "transient_energy_" + status,
                                 "severity": "warning" if status == "unresolved" else "error",
                                 "evidence": {**detail, "relative_limit": issues["relative_limit"]},
                                 "message": text})
    return observations
