"""Native V221 CHT balances. Positive heat rates enter the owning domain.

Requires an audited fixed-volume, source-free model and
insulated exterior. A translational periodic zone is internal to one domain.
For this regression family it must also have negligible net spanwise flux.
The audit concerns one report only. Residual windows and stability are separate.
"""
from __future__ import annotations

from math import floor, fsum, isclose, isfinite, log10

from ..config.models import CaseConfig, SIDES
from .quantities import _number, quantities

_DOMAINS = (*SIDES, "solid")


def _rounding(value):
    """Half a displayed unit at V221's eight significant digits (%g drops zeros)."""
    return 0.0 if not value else 0.5 * 10.0 ** (floor(log10(abs(value))) - 7)


def _bounded(error, scale, uncertainty, limit):
    """A threshold that intersects the rounding interval is not a pass."""
    if not all(isfinite(x) for x in (error, scale, uncertainty)):
        raise ValueError("Nonfinite balance or precision bound")
    if scale <= 0:
        return None, "unresolved"
    ratio = abs(error) / scale
    if not isfinite(ratio):
        raise ValueError("Nonfinite relative balance error")
    if abs(error) + uncertainty <= limit * scale:
        return ratio, "pass"
    return ratio, "fail" if abs(error) - uncertainty > limit * scale else "unresolved"


def _ownership(zones, owners):
    cells = {zones[s]["cell"]: s for s in SIDES}
    solid = zones["solid"]
    cells[solid] = "solid"
    if len(cells) != 3:
        raise ValueError("Expected three distinct CHT domains")
    expected = {}
    for side in SIDES:
        z = zones[side]
        cell = z["cell"]
        expected.update({z["inlet"]: [cell], z["outlet"]: [cell],
                         z["wall"]: [cell, solid], z["shadow"]: [solid, cell]})
    boundaries = [*zones["insulated"], *zones["periodic"]]
    if len(expected) != 8 or set(owners) != set(expected).union(boundaries):
        raise ValueError("Incomplete or unexpected boundary owners")
    if len(owners) != 8 + len(boundaries) or any(owners[k] != v for k, v in expected.items()):
        raise ValueError("Invalid port or wall-shadow ownership")
    result = {}
    for name in boundaries:
        adjacent = owners[name]
        if not isinstance(adjacent, list) or not adjacent or adjacent[0] not in cells:
            raise ValueError(f"Missing boundary owner for {name}")
        domain = cells[adjacent[0]]
        if name in zones["periodic"]:
            if domain == "solid" or adjacent != [adjacent[0]] * 2:
                raise ValueError(f"Expected a same-fluid periodic pair for {name}")
        elif len(adjacent) != 1:
            raise ValueError(f"Invalid insulated wall owner for {name}")
        result[name] = domain
    return result


def _storage(sample, case, volumes, previous, props):
    rate = dict.fromkeys(_DOMAINS, 0.0)
    precision = rate.copy()
    control = case.control
    if control.mode == "steady":
        if previous is not None or "step" in sample:
            raise ValueError("Unexpected transient data for steady audit")
        return rate, precision
    if control.scheme != "first-order-implicit":
        raise ValueError("Storage requires first-order implicit time integration")
    dt, step = control.time_step_s, sample.get("step")
    if type(step) is not int or not 1 <= step <= control.steps or (previous is None) != (step == 1):
        raise ValueError("Missing or inconsistent previous transient step")
    for row, n in ((sample, step), (previous, step - 1)):
        if row is None:
            continue
        if (type(row.get("step")) is not int or row["step"] != n
                or not isclose(_number(row, "time_s"), n * dt, rel_tol=1e-9)
                or not isclose(_number(row, "dt_s"), dt, rel_tol=1e-9)):
            raise ValueError("Inconsistent transient clock or nonconsecutive steps")
    from .thermometry import storage_reading
    for domain in _DOMAINS:
        volume = _number(volumes, domain)
        if volume <= 0:
            raise ValueError(f"Invalid native volume for {domain}")
        material = props["solid" if domain == "solid" else "fluid"]
        capacity = volume * material["density_kg_m3"] * material["specific_heat_j_kg_k"]
        new, new_u = storage_reading(sample,domain,control)
        initial = (case.physics.solid_initial_temperature_k if domain == "solid"
                   else getattr(case, domain).initial_temperature_k)
        old, old_u = (initial, 0.) if previous is None else storage_reading(previous,domain,control)
        if old <= 0 or capacity <= 0 or not isfinite(capacity):
            raise ValueError(f"Invalid storage inputs for {domain}")
        rate[domain] = capacity * (new - old) / dt
        delta_uncertainty = new_u + old_u
        precision[domain] = (capacity / dt * delta_uncertainty
                             + (abs(rate[domain]) + capacity / dt * delta_uncertainty)
                             * (_rounding(volume) / volume))
    return rate, precision


def audit_balance(sample: dict, case: CaseConfig, zones: dict, *, owners: dict,
                  volumes_m3: dict, previous: dict | None = None) -> dict:
    """Check each domain, the external boundary, and every coupled wall pair."""
    if not case.physics.energy or case.physics.exterior_heat_flux_w_m2 != 0 or case.physics.gravity:
        raise ValueError("Requires energy, an adiabatic exterior and gravity off")
    from ..physics.nitrogen import envelope_checks, is_nitrogen
    nitrogen = is_nitrogen(case)
    if nitrogen and (case.control.mode != "steady" or case.criteria.advective_check != "diagnostic"):
        raise ValueError("SCN2 requires a steady total-heat balance and separate face audit")
    props = {} if nitrogen else {name: getattr(case.materials, name).constants() for name in ("fluid", "solid")}
    metrics = quantities(sample, case)
    owned = _ownership(zones, owners)
    storage, storage_u = _storage(sample, case, volumes_m3, previous, props)
    steady = case.control.mode == "steady"
    criteria = case.criteria
    required = steady and criteria.advective_check == "required"
    checks, mass_error, mismatch, pair_error, periodic = {}, {}, {}, {}, {}
    mismatch_status, pair_status = {}, {}
    if nitrogen:
        checks.update(envelope_checks(sample,case))
    insulated = {name: _number(sample, "insulated:" + name) for name in zones["insulated"]}
    ports, walls, shadows, adv, adv_u = {}, {}, {}, {}, {}
    for side in SIDES:
        flow, out = (metrics[f"{side}_m_{end}_kg_s"] for end in ("in", "out"))
        mass_error[side] = metrics[f"{side}_mass_error"]
        checks[side + "_flow_direction"] = flow > 0 > out
        checks[side + "_mass"] = _bounded(flow + out, max(abs(flow), abs(out)),
            _rounding(flow) + _rounding(out), criteria.mass_imbalance)[1] == "pass"
        ports[side] = metrics[side + "_q_ports_w"]
        walls[side] = metrics[side + "_q_wall_w"]
        shadows[side] = _number(sample, side + "_q_shadow")
        wall, shadow = walls[side], shadows[side]
        pair_error[side], pair_status[side] = _bounded(wall + shadow, max(abs(wall), abs(shadow)),
            _rounding(wall) + _rounding(shadow), criteria.energy_imbalance)
        checks[side + "_wall_shadow"] = pair_status[side] == "pass"
        duty = metrics[side + "_duty_w"]
        adv[side] = metrics[side + "_q_adv_w"]
        if steady:
            checks[side + "_heat_direction"] = duty > 0 and ports[side] * wall < 0
        if adv[side] is None:
            mismatch[side], mismatch_status[side] = None, "unresolved"
        else:
            tin, tout = (metrics[f"{side}_t_{end}_k"] for end in ("in", "out"))
            if nitrogen:
                adv_u[side] = fsum(_rounding(sample[f"{side}_h_{end}"]) for end in ("in","out"))
            else:
                adv_u[side] = props["fluid"]["specific_heat_j_kg_k"] * (
                    (flow + _rounding(flow)) * (_rounding(tin) + _rounding(tout))
                    + abs(tin - tout) * _rounding(flow))
            mismatch[side], mismatch_status[side] = _bounded(
                duty - adv[side], max(abs(duty), abs(adv[side])),
                _rounding(wall) + adv_u[side], criteria.wall_duty_mismatch)
        if required:
            checks[side + "_wall_duty"] = mismatch_status[side] == "pass" and adv[side] > adv_u[side]

    adv_error = None
    adv_status = "unresolved"
    if len(adv_u) == 2:
        adv_error, adv_status = _bounded(adv["hot"] - adv["cold"], max(map(abs, adv.values())),
                                         fsum(adv_u.values()), criteria.energy_imbalance)
    if required:
        checks["advective_balance"] = adv_status == "pass"

    if steady:
        # The solid-side pair and both wall/shadow pairs may individually
        # pass while opposite biases make the two fluid duties inconsistent.
        # Report the extra rejection only on failure so that prior valid G3/G4
        # records remain byte-for-byte replayable. No such equality in transients.
        wall_status = _bounded(fsum(walls.values()), max(map(abs, walls.values())),
                               fsum(map(_rounding, walls.values())), criteria.energy_imbalance)[1]
        if wall_status != "pass":
            checks["steady_wall_balance"] = False

    # Scale by exchanged power, never by reference-dependent gross enthalpy.
    reference = {s: max(abs(ports[s]), abs(walls[s])) for s in SIDES}
    reference["solid"] = max(map(abs, shadows.values()))
    reference["global"] = max(reference.values())
    fluxes = {s: [sample[s + "_e_in"], sample[s + "_e_out"], walls[s]] for s in SIDES}
    fluxes["solid"] = list(shadows.values())
    fluxes["global"] = [sample[f"{s}_e_{end}"] for s in SIDES for end in ("in", "out")]
    for name, heat in insulated.items():
        fluxes[owned[name]].append(heat)
        fluxes["global"].append(heat)
    external_abs = fsum(abs(v) for v in insulated.values())
    checks["insulated"] = _bounded(external_abs, reference["global"],
        fsum(map(_rounding, insulated.values())), criteria.energy_imbalance)[1] == "pass"
    for name in zones["periodic"]:
        side = owned[name]
        mass, heat = _number(sample, "periodic_mass:" + name), _number(sample, "periodic:" + name)
        periodic[name] = {"mass_kg_s": mass, "heat_w": heat}
        checks["periodic_mass:" + name] = _bounded(mass, abs(metrics[side + "_m_in_kg_s"]),
            _rounding(mass), criteria.mass_imbalance)[1] == "pass"
        checks["periodic_heat:" + name] = _bounded(heat, reference[side], _rounding(heat),
                                                   criteria.energy_imbalance)[1] == "pass"

    net = {d: fsum(values) for d, values in fluxes.items()}
    flux_u = {d: fsum(map(_rounding, values)) for d, values in fluxes.items()}
    residual, precision, status, error = {}, {}, {}, {}
    for d in net:
        stored = fsum(storage.values()) if d == "global" else storage[d]
        residual[d] = net[d] - stored
        precision[d] = flux_u[d] + (fsum(storage_u.values()) if d == "global" else storage_u[d])
        error[d], status[d] = _bounded(residual[d], reference[d], precision[d], criteria.energy_imbalance)
        checks[d + "_energy"] = status[d] == "pass"
    return {
        **({"advective_basis":"adjacent_cell_enthalpy_flow","face_audit_required":True} if nitrogen else {}),
        "passed": all(checks.values()), "checks": checks, "mass_error": mass_error,
        "energy_error": error, "storage_w": storage, "wall_mismatch": mismatch,
        "advective_required": required, "advective_error": adv_error, "advective_w": adv,
        "advective_status": adv_status, "advective_precision_w": adv_u,
        "wall_mismatch_status": mismatch_status, "pair_status": pair_status,
        "pair_error": pair_error, "periodic": periodic, "insulated_abs_w": external_abs,
        "net_in_w": net, "residual_w": residual, "reference_w": reference,
        "precision_w": precision, "precision_status": status, "flux_precision_w": flux_u,
        "storage_precision_w": storage_u, "port_w": ports, "wall_w": walls, "shadow_w": shadows,
    }


def sensible_passed(g3):
    """Check precision-aware wall and sensible-heat statuses across the whole G3 window.

    The input is the result of native replay. A terminal scalar-only record may be
    used by isolated validators, never as a substitute for replay of a steady run.
    """
    checks = [g3["balance"]]
    if "window" in g3:
        if not g3["window"]:
            return False
        checks.extend(row["balance"] for row in g3["window"])
    return all(not row.get("face_audit_required") and row["advective_status"] == "pass" and all(
        row["wall_mismatch_status"][side] == "pass" for side in SIDES) for row in checks)


def sensible_qualified(g3: dict, g4: dict) -> bool:
    """Allow port effectiveness only for a verified window and independent readback.

    A diagnostic failure does not reverse an otherwise valid native heat balance.
    Missing evidence is never interpreted as a pass.
    """
    if not isinstance(g3, dict) or not isinstance(g4, dict):
        return False
    try:
        return (g3.get("passed") is True and g4.get("passed") is True
                and bool(g3.get("window")) and sensible_passed(g3) and sensible_passed(g4))
    except (KeyError, TypeError, AttributeError):
        return False
