"""Offline SCN2 field analysis from a verified V221 solver archive."""

from __future__ import annotations

import json
from math import isclose
from pathlib import Path

from ..config.models import SIDES
from ..monitoring.quantities import _number
from ..physics.nitrogen import is_nitrogen, validate_nitrogen
from ..verification import Verified
from .cell_audit import _audited_cells
from .field_reader import _verified_files, cell_field_fingerprint, field_summary, read_fields
from .sampling import along_variable_density_path


_ROLES = (*SIDES, "solid")
_AXIAL_FRACTIONS = tuple(.05 + .90 * i / 16 for i in range(17))
_CELL_VOLUME_RTOL = 2e-5  # VTK's CFF point coordinates are stored as float32.
_SECTION_AREA_RTOL = 1e-5


def _native_cell_slice(audit, role):
    first, last = audit["domains"][role]["cell_ids"]
    return slice(first - 1, last)


def _fingerprints(np, audit, arrays):
    fingerprints = {}
    for role in _ROLES:
        cell_range = _native_cell_slice(audit, role)
        fingerprints[role] = cell_field_fingerprint(
            np, arrays["temperature_k"][cell_range], arrays["density"][cell_range],
        )
    return fingerprints


def _check_vtk_fields(np, grid, role, arrays, geometry, cell_range):
    expected = {
        "temperature_k": arrays["temperature_k"][cell_range],
        "density_kg_m3": arrays["density"][cell_range],
    }
    if role in SIDES:
        expected["pressure_pa"] = arrays["gauge_pa"][cell_range]
        expected["velocity_m_s"] = np.column_stack([arrays[key][cell_range] for key in "uvw"])
    for key, values in expected.items():
        if not np.array_equal(grid.cell_data.get(key), values):
            raise ValueError(f"VTK {role} {key} differs from the audited CFF cell order")
    if np.any(grid.celltypes != 12):  # VTK_HEXAHEDRON
        raise ValueError(f"Unexpected VTK cell family in SCN2 domain {role}")

    centers = grid.cell_centers().points
    expected_centers = geometry["centers_m"][cell_range]
    expected_volumes = geometry["volumes_m3"][cell_range]
    volume_error = np.abs(grid.cell_data["volume_m3"] - expected_volumes) / expected_volumes
    # Compensate up to two float32 coordinate ULPs, at the largest coordinate scale.
    scale = max(abs(value) for value in grid.bounds)
    center_tol = max(1e-12, 2 * float(np.spacing(np.float32(scale))))
    if (centers.shape != expected_centers.shape or not np.all(np.isfinite(centers))
            or not np.all(np.isfinite(volume_error)) or np.any(volume_error > _CELL_VOLUME_RTOL)
            or not np.allclose(centers, expected_centers, atol=center_tol, rtol=0)):
        raise ValueError(f"VTK cell geometry disagrees with the audited CFF geometry for {role}")
    return {"temperature_density_exact": True, "velocity_pressure_exact": True if role in SIDES else None,
            "max_cell_center_error_m": float(np.max(np.abs(centers - expected_centers))),
            "center_tolerance_m": center_tol, "max_cell_volume_relative_error": float(np.max(volume_error)),
            "volume_relative_tolerance": _CELL_VOLUME_RTOL}


def _axis_sections(grid, axis, metrics, side, area):
    j = "xyz".index(axis[1])
    sign = 1 if axis[0] == "+" else -1
    low, high = grid.bounds[2 * j:2 * j + 2]
    upstream = low if sign > 0 else high
    distances = [fraction * (high - low) for fraction in _AXIAL_FRACTIONS]
    coords = [upstream + sign * x for x in distances]
    rows = along_variable_density_path(grid, axis=axis, coordinates_m=coords)
    inlet = _number(metrics, f"{side}_m_in_kg_s")
    outlet = _number(metrics, f"{side}_m_out_kg_s")
    if not inlet > 0 > outlet:
        raise ValueError(f"Native inlet and outlet mass flow signs are invalid for {side}")
    for fraction, distance, row in zip(_AXIAL_FRACTIONS, distances, rows, strict=True):
        if not isclose(row["area_m2"], area, rel_tol=_SECTION_AREA_RTOL):
            raise ValueError(f"SCN2 {side} section area differs from the measured constant channel area")
        flow = row["mass_flow_kg_s"]
        row.update(axial_fraction=fraction, distance_from_upstream_bound_m=distance,
                   difference_from_native_inlet=abs(flow - inlet) / inlet,
                   difference_from_native_outlet=abs(flow + outlet) / -outlet)
    return rows, {
        "inlet_kg_s": inlet, "outlet_kg_s": outlet,
        "native_inlet_outlet_relative_difference": abs(inlet + outlet) / max(inlet, -outlet),
        "max_section_difference_from_native_inlet": max(row["difference_from_native_inlet"] for row in rows),
        "max_section_difference_from_native_outlet": max(row["difference_from_native_outlet"] for row in rows),
    }


def read_nitrogen_grids(run: Verified, *, scratch_dir: Path | None = None):
    """Return VTK grids, the independent CFF audit, and the per-domain cross-check."""
    import numpy as np

    if (not isinstance(run, Verified) or not is_nitrogen(run.case)
            or run.g3.get("passed") is not True or run.g4.get("passed") is not True
            or run.manifest.get("status") != "passed" or run.manifest.get("version") != "V221"):
        raise ValueError("SCN2 field analysis requires an independently replayed G3/G4 V221 archive")
    case = run.case
    validate_nitrogen(case)
    folder = run.folder.resolve()
    out = None if scratch_dir is None else Path(scratch_dir).resolve()
    if out is not None and (out.is_relative_to(folder) or any(
        (parent / "run-manifest.json").is_file() for parent in (out, *out.parents)
    )):
        raise ValueError("Use an output directory outside the source archive")
    audit, arrays, geometry = _audited_cells(folder)
    if (audit["source_status"] != "passed" or audit["case_sha256"] != case.sha256
            or audit["mesh_sha256"] != case.mesh.sha256 or audit["native_files"] != run.g3["files"]
            or audit["solver_sha256"] != run.manifest["solver_sha256"]
            or audit["iteration"] != run.g3["iteration"]):
        raise ValueError("The independently audited CFF files do not match the accepted run")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    native = folder / "results"
    fields = read_fields(native, files=run.g3["files"], mesh=run.mesh, zones=run.zones, reference=run.g3["metrics"],
                         cell_fingerprints=_fingerprints(np, audit, arrays), scratch_dir=out)
    validation = {}
    for role in _ROLES:
        cell_range = _native_cell_slice(audit, role)
        validation[role] = _check_vtk_fields(np, fields[role], role, arrays, geometry, cell_range)
    _verified_files(native, run.g3["files"])
    return fields, audit, validation


def analyze_nitrogen_fields(run: Verified, output_dir: Path, *, make_plots: bool = False) -> dict:
    """Read N2 fields and optionally save the four existing figure types under output_dir/figures."""
    out = Path(output_dir).resolve()
    fields, audit, validation = read_nitrogen_grids(run, scratch_dir=out)
    case = run.case
    summary = field_summary(fields)
    for role in _ROLES:
        target = audit["domains"][role]["native_volume_m3"]
        summary[role]["volume_error"] = abs(summary[role]["volume_m3"] - target) / target
        summary[role]["bulk_temperature_error_k"] = abs(
            summary[role]["t_bulk_k"] - run.g3["metrics"][f"{role}_t_bulk_k"],
        )
        summary[role]["density_range_kg_m3"] = audit["domains"][role]["material_readback"]["density_range_kg_m3"]

    profiles, mass_reference = {}, {}
    setup = run.setup["geometry"]
    for side in SIDES:
        area = _number(setup["inlet_area_m2"], side)
        profiles[side], mass_reference[side] = _axis_sections(
            fields[side], getattr(case, side).axis, run.g3["metrics"], side, area,
        )
    result = {
        "summary": summary, "profiles": profiles, "native_mass_flow_comparison": mass_reference,
        "source": {"run_id": audit["run_id"], "case_sha256": audit["case_sha256"],
                   "mesh_sha256": audit["mesh_sha256"], "native_files": audit["native_files"],
                   "density_model": audit["scn2_material_readback"], "vtk_cross_check": validation},
        "definitions": {
            "mass_flow": "Area sum of saved cell density times velocity projected in each stream's flow direction.",
            "temperature": "Forward mass-weighted static temperature and area-weighted static temperature.",
            "pressure": "Area-weighted static gauge pressure in Pa.",
            "section_location": "17 transverse sections at 5–95% along each stream, measured from its inlet bound.",
            "native_mass_comparison": "Compare each interior cell-based section with the absolute native inlet "
                                      "and outlet face mass rates. Section differences are diagnostic.",
        },
    }
    if make_plots:
        from .plots import render

        figures = render(fields, case, setup, out / "figures", metrics=run.g3["metrics"], section_profiles=profiles)
        result["figures"] = {key: {"file": val["file"], "sha256": val["sha256"]}
                             for key, val in figures["figures"].items()}
    _verified_files(run.folder / "results", run.g3["files"])
    json.dumps(result, allow_nan=False)
    return result

