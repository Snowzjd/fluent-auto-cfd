"""Compare the last observed solver state with a completely independent CFF read."""
from __future__ import annotations

import math
from ..config.models import CaseConfig, SIDES, TransientControl
from .conservation import audit_balance
from .quantities import _number, quantities


def compare(original: dict, observed: dict, case: CaseConfig, *, zones: dict, owners: dict, geometry: dict,
            previous: dict | None = None, relative=0.001) -> dict:
    if not 0 < relative <= .005:
        raise ValueError("Invalid reopen tolerance")
    checks, errors = {}, {}
    time_keys = ("step", "time_s", "dt_s") if isinstance(case.control, TransientControl) else ("iteration",)
    for k in time_keys:
        checks[k] = observed[k] == original[k]
    baseline = quantities(original, case)
    values = quantities(observed, case)
    balance = audit_balance(observed, case, zones, owners=owners, volumes_m3=geometry["volumes_m3"],
                            previous=previous)
    checks["conservation"] = balance["passed"]
    from .thermometry import dual_readback, storage_reading
    if dual_readback(case.control):
        for domain in (*SIDES, "solid"):
            first, first_u = storage_reading(original,domain,case.control)
            second, second_u = storage_reading(observed,domain,case.control)
            key = "storage_temperature_" + domain + "_k"
            errors[key] = abs(second-first)
            checks[key] = errors[key]+first_u+second_u <= .01
    for key, target in baseline.items():
        other = values[key]
        if target is None or other is None:
            checks[key] = False
            continue
        if key.endswith("_mass_error"):
            checks[key] = max(target, other) <= case.criteria.mass_imbalance
            continue
        if key.endswith("_k"):
            errors[key] = abs(other - target)
            checks[key] = errors[key] <= .01
        else:
            diff = abs(other - target)
            errors[key] = diff / abs(target) if target else diff
            checks[key] = errors[key] <= (relative if target else 1e-12)
    # Compare primary raw reports as well, avoiding false matches through subtraction.
    for side in SIDES:
        for field in ("p_in", "p_out", "e_in", "e_out", "q_shadow"):
            key = f"{side}_{field}"
            checks[key] = math.isclose(original[key], observed[key], rel_tol=relative, abs_tol=1e-10)
    from ..physics.nitrogen import is_nitrogen
    if is_nitrogen(case):
        for side in SIDES:
            for field in ("h_in","h_out","t_min","t_max","p_min","p_max"):
                key = side+"_"+field
                a,b = _number(original,key),_number(observed,key)
                tol = .01 if field.startswith("t_") else max(1.e-9, relative*abs(a))
                checks[key] = abs(a-b) <= tol
                errors[key] = abs(a-b)
    # A small parasitic heat or mass flux can be below the conservation limit
    # and still disagree with the saved state. Check each named boundary. Emit
    # failure details only to keep previously sealed successful G4 receipts valid.
    for prefix, names, absolute in (("insulated", zones["insulated"], 1.e-10),
                                    ("periodic", zones["periodic"], 1.e-10),
                                    ("periodic_mass", zones["periodic"], 1.e-12)):
        for name in names:
            key = prefix + ":" + name
            before, after = _number(original, key), _number(observed, key)
            if abs(before-after) > max(absolute, relative * abs(before)):
                checks[key] = False
                errors[key] = abs(before-after)
    return {"passed": all(checks.values()), "checks": checks, "metrics": values, "balance": balance,
            "sample": observed, "errors": errors, "relative_tolerance": relative,
            "absolute_temperature_tolerance_k": .01}
