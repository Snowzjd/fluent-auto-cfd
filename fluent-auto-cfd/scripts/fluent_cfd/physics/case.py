"""The fixed double-pipe CHT input supported by the V1.2 workflow."""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

from ..acceptance import (
    AREAS_M2,
    ENERGY_TOL,
    MASS_TOL,
    RESIDUAL_LIMITS,
    SIDES,
    STABILITY_TOL,
    TEMPERATURE_TOL_K,
)


_BASELINE = {
    "name": "DOUBLE-PIPE-CHT",
    "mesh_sha256": "46a515d0046b8a97e113948bf489c202114e41fa17273b4438e1cfae5bac9948",
    "geometry": {
        "length_m": 0.020,
        "inner_radius_m": 0.004,
        "tube_outer_radius_m": 0.005,
        "annulus_outer_radius_m": 0.008,
        "azimuthal_sectors": 64,
        "inlet_area_m2": dict(AREAS_M2),
    },
    "materials": {
        "water": {
            "fluent_name": "water-liquid",
            "density_kg_m3": 998.2,
            "specific_heat_j_kg_k": 4182.0,
            "thermal_conductivity_w_m_k": 0.6,
            "dynamic_viscosity_pa_s": 0.001003,
        },
        "aluminum": {
            "fluent_name": "aluminum",
            "density_kg_m3": 2719.0,
            "specific_heat_j_kg_k": 871.0,
            "thermal_conductivity_w_m_k": 202.4,
        },
    },
    "hot": {
        "inlet_velocity_m_s": 0.05,
        "inlet_temperature_k": 313.15,
        "outlet_gauge_pressure_pa": 0.0,
        "backflow_temperature_k": 313.15,
        "initial_temperature_k": 313.15,
    },
    "cold": {
        "inlet_velocity_m_s": 0.05,
        "inlet_temperature_k": 293.15,
        "outlet_gauge_pressure_pa": 0.0,
        "backflow_temperature_k": 293.15,
        "initial_temperature_k": 293.15,
    },
    "solid": {"initial_temperature_k": 303.15},
    "solver": {
        "fluent_version": "V221",
        "mode": "steady",
        "formulation": "pressure-based",
        "viscous_model": "laminar",
        "energy": True,
        "coupling": "SIMPLE",
        "flow_arrangement": "co-current",
        "operating_pressure_pa": 101325.0,
        "initial_velocity_m_s": 0.0,
        "initial_gauge_pressure_pa": 0.0,
        "insulated_heat_flux_w_m2": 0.0,
        "warmup_discretization": "first-order-upwind",
        "production_discretization": "second-order-upwind",
        "pressure_discretization": "second-order",
        "first_order_iterations": 100,
        "second_order_max_iterations": 900,
    },
    "zones": {
        "hot": {
            "cell": "inner_fluid",
            "inlet": "inner_fluid_inlet",
            "outlet": "inner_fluid_outlet",
            "wall": "inner_tube_interface",
            "shadow": "inner_tube_interface-shadow",
        },
        "cold": {
            "cell": "annulus_fluid",
            "inlet": "annulus_fluid_inlet",
            "outlet": "annulus_fluid_outlet",
            "wall": "outer_tube_interface",
            "shadow": "outer_tube_interface-shadow",
        },
        "solid": "tube_wall",
        "exterior": "walls_annulus_fluid",
        "ends": "exterior:tube_wall",
    },
    "g3": {
        "residual_limits": dict(RESIDUAL_LIMITS),
        "residual_window_iterations": 10,
        "monitor_stride_iterations": 10,
        "stability_window_iterations": 50,
        "mass_imbalance": MASS_TOL,
        "energy_imbalance": ENERGY_TOL,
        "relative_range": STABILITY_TOL,
        "absolute_temperature_range_k": TEMPERATURE_TOL_K,
    },
}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _nonfinite(token):
    raise ValueError(f"non-finite JSON number {token}")


def _require_baseline(value, expected, field):
    if isinstance(expected, dict) and isinstance(value, dict):
        missing = sorted(expected.keys() - value.keys())
        unknown = sorted(value.keys() - expected.keys())
        if missing or unknown:
            raise ValueError(f"unexpected keys at {field}: missing={missing}, unknown={unknown}")
        for key, expected_value in expected.items():
            _require_baseline(value[key], expected_value, f"{field}.{key}")
        return

    if type(expected) is float:
        # Compare before conversion to float, so extra digits cannot round
        # into the trusted baseline.
        matches = type(value) in (int, Decimal) and value == Decimal(str(expected))
    else:
        matches = type(value) is type(expected) and value == expected
    if not matches:
        raise ValueError(f"{field} must match the fixed baseline value {expected!r}")


def load_case(path: Path | None = None) -> dict:
    """Return a fresh baseline, after checking an optional user-supplied JSON."""
    if path is not None:
        path = Path(path)
        try:
            proposed = json.loads(
                path.read_text(encoding="utf-8-sig"),
                object_pairs_hook=_unique_keys,
                parse_float=Decimal,
                parse_constant=_nonfinite,
            )
            _require_baseline(proposed, _BASELINE, "$")
        except (OSError, ValueError, InvalidOperation, RecursionError) as exc:
            raise ValueError(f"Invalid double-pipe case {path}: {exc}") from exc
    return deepcopy(_BASELINE)


def reference_values() -> dict:
    """Compute inlet mass flow from actual mesh areas and Re from nominal diameters."""
    geometry = _BASELINE["geometry"]
    water = _BASELINE["materials"]["water"]
    diameters = {
        "hot": 2 * geometry["inner_radius_m"],
        "cold": 2 * (geometry["annulus_outer_radius_m"] - geometry["tube_outer_radius_m"]),
    }
    result = {}
    for side in SIDES:
        area = geometry["inlet_area_m2"][side]
        mass_flow = water["density_kg_m3"] * _BASELINE[side]["inlet_velocity_m_s"] * area
        diameter = diameters[side]
        result[side] = {
            "inlet_area_m2": area,
            "mass_flow_kg_s": mass_flow,
            "hydraulic_diameter_m": diameter,
            "reynolds": mass_flow * diameter / (water["dynamic_viscosity_pa_s"] * area),
        }
    return result


def uses_pinned_grid(mesh_sha256: str) -> bool:
    """The measured, reduced startup memory allowance applies to one mesh only."""
    return mesh_sha256 == _BASELINE["mesh_sha256"]
