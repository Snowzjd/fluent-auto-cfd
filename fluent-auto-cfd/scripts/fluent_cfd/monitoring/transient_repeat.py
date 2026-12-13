"""Cold-run G5 over an entire native time history on the exact same clock."""
from __future__ import annotations

from math import fsum, isfinite

from . import reopen


_DOMAINS = ("hot", "cold", "solid", "global")


def _energy_bounds(run):
    """Absolute print bounds in J. Storage uses the conservative G3 balance bound."""
    steps = run.g3["step_details"]
    if len(steps) != run.case.control.steps:
        raise ValueError("Missing step precision evidence for transient repeat")
    dt = run.case.control.time_step_s
    flux = [step["balance"]["flux_precision_w"] for step in steps]
    result = {}
    for domain in _DOMAINS:
        storage = run.g3["cumulative"][domain].get("precision_j")
        if any(type(v) not in (float, int) or not isfinite(v) or v < 0
               for v in [storage, *(row.get(domain) for row in flux)]):
            raise ValueError("Invalid G3 cumulative or stepwise precision bound")
        net = fsum(row[domain] * dt for row in flux)
        if net > storage:
            raise ValueError("Cumulative energy precision excludes native flux uncertainty")
        # A domain's reference is a max of absolute port/wall rates. Its flux
        # bound covers both. Global reference includes internal wall rates,
        # whereas the global net input uses external boundaries only.
        reference = net if domain != "global" else fsum(
            max(row[d] for d in _DOMAINS[:-1]) * dt for row in flux)
        result[domain] = {"net_in_j": net, "storage_j": storage, "reference_j": reference}
    return result


def _aggregate(statuses):
    states = set(statuses)
    return "fail" if "fail" in states else "unresolved" if "unresolved" in states else "pass"


def compare_histories(a, b, *, relative=.005):
    """Both inputs must already have independent G4 proofs. Temporal refinement is separate."""
    count = a.case.control.steps
    if (a.case.sha256 != b.case.sha256 or len(a.samples) != count or len(b.samples) != count
            or a.zones != b.zones or a.setup["geometry"] != b.setup["geometry"]
            or a.setup["owners"] != b.setup["owners"] or a.case.control.mode != "transient"
            or any(r.g3.get("passed") is not True or r.g4.get("passed") is not True
                   or r.g3.get("statistical_convergence_claimed") is not False
                   or r.g3.get("physical_time_completed") is not True for r in (a,b))):
        raise ValueError("Transient G5 requires two complete G4 trajectories and identical setup")
    failures, errors, peaks, checks = [], {}, {}, {}
    for n, (left, right) in enumerate(zip(a.samples, b.samples, strict=True), 1):
        if left["step"] != n or right["step"] != n:
            raise ValueError("Nonconsecutive G5 time histories")
        row = reopen.compare(left, right, b.case, zones=b.zones, owners=b.setup["owners"],
                             geometry=b.setup["geometry"], previous=b.samples[n-2] if n>1 else None,
                             relative=relative)
        for name, passed in row["checks"].items():
            checks[name] = checks.get(name, True) and passed
        for name, value in row["errors"].items():
            if name not in errors or value > errors[name]:
                errors[name], peaks[name] = value, n
        if not row["passed"]:
            failures.append({"step": n, "time_s": right["time_s"],
                             "failed_checks": sorted(k for k,v in row["checks"].items() if not v)})
    cumulative, domain_status = {}, {}
    bounds_a, bounds_b = _energy_bounds(a), _energy_bounds(b)
    for domain in _DOMAINS:
        first, second = (run.g3["cumulative"][domain] for run in (a,b))
        if any(r["passed"] is not True or r["precision_status"] != "pass" for r in (first,second)):
            raise ValueError("Unresolved cumulative energy cannot establish G5")
        comparisons = {}
        for name in ("net_in_j","storage_j","reference_j"):
            initial, actual = first[name], second[name]
            delta = abs(actual-initial)
            if not isfinite(delta):
                raise ValueError("Nonfinite repeat energy difference")
            bound = max(1.e-12,relative*abs(initial))
            precision = bounds_a[domain][name] + bounds_b[domain][name]
            low, high = max(0., delta - precision), delta + precision
            if not isfinite(high):
                raise ValueError("Nonfinite repeat energy uncertainty")
            status = "pass" if high <= bound else "fail" if low > bound else "unresolved"
            comparisons[name] = {"first": initial, "second": actual, "absolute_difference_j": delta,
                                 "limit_j": bound, "passed": delta <= bound,
                                 "precision_j": precision, "lower_difference_j": low,
                                 "upper_difference_j": high, "precision_status": status}
        cumulative[domain] = comparisons
        domain_status[domain] = _aggregate(c["precision_status"] for c in comparisons.values())
        checks[domain+"_cumulative_repeat"] = all(c["passed"] for c in comparisons.values())
    precision_status = _aggregate(domain_status.values())
    return {"passed": all(checks.values()), "checks": checks, "relative_tolerance": relative,
            "passed_scope": "native_reported_values",
            "cumulative_precision_qualified": precision_status == "pass",
            "precision_status": precision_status, "cumulative_precision_status": domain_status,
            "precision_rule": "Separate cumulative qualification against the same printed first-run limits. "
                              "Sum both absolute print bounds. Integrate flux bounds for net input and reference, "
                              "and use the full G3 balance bound for storage. No statistical independence assumed.",
            "absolute_temperature_tolerance_k": .01, "steps_checked": count,
            "scope": "all_native_steps_and_integrated_energy", "terminal_only": False,
            "time_s": b.samples[-1]["time_s"], "errors": errors, "peak_error_steps": peaks,
            "failed_step_count": len(failures), "first_failure": failures[0] if failures else None,
            "failed_steps": failures, "cumulative": cumulative, "statistical_convergence_claimed": False,
            "temporal_independence_claimed": False,
            "energy_rule": "Compare each net input, storage and reference in J against the first run, absolute floor 1e-12 J."}
