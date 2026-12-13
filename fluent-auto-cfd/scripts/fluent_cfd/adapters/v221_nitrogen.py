"""V221 SI property-table TUI for the prequalified nitrogen / 316 pair."""
from __future__ import annotations

from ..physics.nitrogen import MOLECULAR_WEIGHT, validate_nitrogen


def _pwl(prop):
    yield f"yes piecewise-linear {len(prop.temperature_k)}"
    for t, value in zip(prop.temperature_k, prop.values, strict=True):
        yield f"{t:.12g} {value:.12g}"


def material_commands(case):
    validate_nitrogen(case)
    fluid, wall = case.materials.fluid, case.materials.solid
    # The inherited names are just V221 seed materials. All active thermal
    # properties are replaced and checked on both independent reads.
    return ["/define/materials/change-create air scn2",
            *_pwl(fluid.density_kg_m3), *_pwl(fluid.specific_heat_j_kg_k),
            *_pwl(fluid.thermal_conductivity_w_m_k), *_pwl(fluid.dynamic_viscosity_pa_s),
            f"yes {MOLECULAR_WEIGHT} no no no",
            "/define/materials/change-create aluminum ss316", f"yes constant {wall.density_kg_m3:g}",
            *_pwl(wall.specific_heat_j_kg_k), *_pwl(wall.thermal_conductivity_w_m_k), "yes"]


def additional_reports(zones):
    """Request native extrema and the adjacent-cell enthalpy flow for diagnostics."""
    cells = " ".join(zones[side]["cell"] for side in ("hot","cold"))
    return [f"/report/volume-integrals/{operation} {cells} () {key} no"
            for key in ("temperature","pressure") for operation in ("minimum","maximum")] + [
            f"/report/surface-integrals/flow-rate {zones[side][role]} () enthalpy no"
            for side in ("hot","cold") for role in ("inlet","outlet")]
