"""One-way upgrade of the immutable v1 reference, with no changes to the source."""
from __future__ import annotations

from pathlib import Path

from ..physics.case import load_case
from ..physics.material_library import builtin_materials
from .models import CaseConfig, SIDES, VERSION


def upgrade_v1(path: Path | None = None) -> CaseConfig:
    """Require exact v1 identity before assigning any implicit units or zone roles."""
    old = load_case(path)
    geo, sol, g3 = old["geometry"], old["solver"], old["g3"]
    zones = old["zones"]
    material = builtin_materials()
    diameters = {"hot": 2 * geo["inner_radius_m"],
                 "cold": 2 * (geo["annulus_outer_radius_m"] - geo["tube_outer_radius_m"])}
    r = geo["annulus_outer_radius_m"]
    return CaseConfig.model_validate({
        "schema_version": VERSION, "name": old["name"], "units": "SI", "purpose": "regression",
        "mesh": {"sha256": old["mesh_sha256"], "solver_length_unit": "m", "cell_count": 47360,
                 "extents_m": {"x": [-r, r], "y": [-r, r], "z": [0, geo["length_m"]]},
                 "min_orthogonal_quality": .15, "max_equivolume_skew": .85},
        "zones": {"hot": zones["hot"], "cold": zones["cold"], "solid": zones["solid"],
                  "insulated": [zones["exterior"], zones["ends"]], "periodic": []},
        "materials": {"fluid": material["water"], "solid": material["aluminum"]},
        **{side: dict(old[side], axis="+z", hydraulic_diameter_m=diameters[side],
                      flow_length_m=geo["length_m"], inlet_area_m2=geo["inlet_area_m2"][side])
           for side in SIDES},
        "physics": {"model": "conjugate-heat-transfer", "formulation": sol["formulation"],
                    "energy": sol["energy"], "viscous": sol["viscous_model"],
                    "arrangement": sol["flow_arrangement"], "gravity": False,
                    "solid_initial_temperature_k": old["solid"]["initial_temperature_k"],
                    "operating_pressure_pa": sol["operating_pressure_pa"],
                    "exterior_heat_flux_w_m2": sol["insulated_heat_flux_w_m2"]},
        "numerics": {"coupling": sol["coupling"], "pressure": sol["pressure_discretization"],
                     "momentum": sol["production_discretization"], "energy": sol["production_discretization"],
                     "initial_gauge_pressure_pa": sol["initial_gauge_pressure_pa"],
                     "initial_velocity_m_s": sol["initial_velocity_m_s"]},
        "control": {"mode": sol["mode"], "first_order_iterations": sol["first_order_iterations"],
                    "second_order_iterations": sol["second_order_max_iterations"],
                    "report_every": g3["monitor_stride_iterations"]},
        "criteria": {"residuals": g3["residual_limits"], "residual_window": g3["residual_window_iterations"],
                     "stability_samples": 1 + g3["stability_window_iterations"] // g3["monitor_stride_iterations"],
                     "mass_imbalance": g3["mass_imbalance"], "energy_imbalance": g3["energy_imbalance"],
                     "wall_duty_mismatch": g3["energy_imbalance"], "relative_range": g3["relative_range"],
                     "temperature_range_k": g3["absolute_temperature_range_k"]},
    })


def differences(first: CaseConfig, second: CaseConfig) -> list[dict]:
    """A pathwise semantic comparison independent of comments and key ordering."""
    changes = []

    def walk(path, left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(left.keys() | right.keys()):
                if key not in left or key not in right:
                    changes.append({"field": path + key, "before": left.get(key), "after": right.get(key),
                                    "change": "added" if key not in left else "removed"})
                else:
                    walk(path + key + ".", left[key], right[key])
        elif left != right:
            changes.append({"field": path.rstrip("."), "before": left, "after": right, "change": "modified"})

    walk("", first.model_dump(mode="json"), second.model_dump(mode="json"))
    return changes
