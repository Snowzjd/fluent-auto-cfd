"""Inlet-referenced hydraulic quantities from a measured CHT port."""
from __future__ import annotations

from math import isfinite


def hydraulic_metrics(*, mass_kg_s: float, inlet_area_m2: float, dp_pa: float,
                      density: float, viscosity: float, cp: float, conductivity: float,
                      diameter_m: float | None, length_m: float | None) -> dict:
    """Use nominal scales only when supplied. Preserve signed static pressure drop."""
    positive = [mass_kg_s, inlet_area_m2, density, viscosity, cp, conductivity]
    positive.extend(value for value in (diameter_m, length_m) if value is not None)
    if not isfinite(dp_pa) or any(not isfinite(value) or value <= 0 for value in positive):
        raise ValueError("Invalid hydraulic inputs or characteristic scales")
    velocity = mass_kg_s / (density * inlet_area_m2)
    unavailable = {}
    re = darcy = None
    if diameter_m is None:
        unavailable["re"] = unavailable["darcy_apparent"] = "missing_hydraulic_diameter"
    else:
        re = density * velocity * diameter_m / viscosity
        if length_m is None:
            unavailable["darcy_apparent"] = "missing_flow_length"
        elif dp_pa <= 0:
            unavailable["darcy_apparent"] = "nonpositive_static_pressure_drop"
        else:
            darcy = 2 * dp_pa * diameter_m / (density * velocity**2 * length_m)
    return {"dp_pa": dp_pa, "velocity_m_s": velocity, "inlet_area_m2": inlet_area_m2,
            "hydraulic_diameter_m": diameter_m, "flow_length_m": length_m,
            "re": re, "pr": cp * viscosity / conductivity, "darcy_apparent": darcy,
            "unavailable": unavailable}
