"""Read hash-bound V221 Fluent volume fields with an optional VTK backend."""
# Local change (2026-12-15): reconcile VTK hex coordinates and split flow fields with audited V221 arrays.

from __future__ import annotations

from hashlib import sha256
import json
from itertools import permutations
from math import isclose, isfinite
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from ..results import digest


_DOMAINS = ("hot", "cold", "solid")
_CASE = "final.cas.h5"
_DATA = "final.dat.h5"
_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
_TEMPERATURE_TOL_K = 0.01
_WORKER_TIMEOUT_S = 120


def _dependencies():
    try:
        import numpy as np
        import pyvista as pv
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet, vtkUnstructuredGrid
        from vtkmodules.vtkIOFLUENTCFF import vtkFLUENTCFFReader
    except (ImportError, OSError) as exc:
        raise RuntimeError("Field reading requires optional NumPy, PyVista and VTK with vtkFLUENTCFFReader") from exc
    return np, pv, vtk_to_numpy, vtkCompositeDataSet, vtkUnstructuredGrid, vtkFLUENTCFFReader


def _verified_files(folder, files):
    if not isinstance(files, dict):
        raise ValueError("Expected accepted final Case/Data SHA-256 values")
    for name in (_CASE, _DATA):
        expected = files.get(name)
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(f"Missing or invalid accepted SHA-256 for {name}")
        path = folder / name
        if digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        with path.open("rb") as stream:
            if stream.read(len(_HDF5_SIGNATURE)) != _HDF5_SIGNATURE:
                raise ValueError(f"Missing native HDF5 signature in {name}")


def _expected_domains(mesh, zones):
    try:
        names = {"hot": zones["hot"]["cell"], "cold": zones["cold"]["cell"], "solid": zones["solid"]}
        inventory = mesh["zones"]
        total = mesh["cell_count"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing native cell inventory or resolved CHT domain names") from exc
    if any(not isinstance(name, str) or not name for name in names.values()) or len(set(names.values())) != len(_DOMAINS):
        raise ValueError("Resolved CHT domains must have three distinct cell zone names")
    domains = {}
    for role, name in names.items():
        row = inventory.get(name) if isinstance(inventory, dict) else None
        expected_type = "solid" if role == "solid" else "fluid"
        if not isinstance(row, dict) or (row.get("kind"), row.get("type")) != ("cell", expected_type):
            raise ValueError(f"Missing or incorrect native cell zone for {role}: {name}")
        count = row.get("count")
        if type(count) is not int or count <= 0:
            raise ValueError(f"Missing or invalid native cell count for {name}")
        domains[role] = {"name": name, "count": count}
    if type(total) is not int or total != sum(row["count"] for row in domains.values()):
        raise ValueError("Native total cell count differs from the resolved CHT domains")
    return domains


def _match_domains(domains, blocks):
    if len(blocks) != len(_DOMAINS):
        raise ValueError("CFF output must contain exactly three volume blocks")
    matches = []
    for ordering in permutations(blocks):
        if all(
            count == domains[role]["count"] and (name is None or name == domains[role]["name"])
            for role, (name, count) in zip(_DOMAINS, ordering)
        ):
            matches.append(ordering)
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous CFF block identity in the accepted native cell census")
    return {
        role: next(index for index, block in enumerate(blocks) if block == identity)
        for role, identity in zip(_DOMAINS, matches[0])
    }


def _finite_array(np, values, shape, label, *, positive=False):
    values = np.asarray(values)
    if values.shape != shape or values.dtype.kind not in "fiu" or not np.all(np.isfinite(values)):
        raise ValueError(f"Invalid or nonfinite CFF field {label}, expected shape {shape}")
    if positive and not np.all(values > 0):
        raise ValueError(f"CFF field {label} must be positive")
    return values


def cell_field_fingerprint(np, temperature, density):
    """Fingerprint ordered CFF cell scalars independent of stored float width."""
    digest = sha256()
    for values in (temperature, density):
        digest.update(np.ascontiguousarray(values, dtype="<f8"))
    return digest.hexdigest()


def _fingerprinted_block_name(np, to_numpy, vtk_grid, observed, domains, fingerprints):
    attrs = vtk_grid.GetCellData()
    count = vtk_grid.GetNumberOfCells()
    values = []
    for key in ("SV_T", "SV_DENSITY"):
        field = attrs.GetArray(key)
        if field is None:
            raise ValueError(f"Missing {key} in the VTK CFF block")
        values.append(_finite_array(np, to_numpy(field), (count,), key, positive=True))
    signature = cell_field_fingerprint(np, *values)
    matches = [role for role, expected in fingerprints.items() if signature == expected]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous VTK block identity for audited CFF cells")
    name = domains[matches[0]]["name"]
    if observed is not None and observed != name:
        raise ValueError("VTK block metadata conflicts with the audited CFF identity")
    return name


def _read_native(case_path: Path, output_dir: Path, domains: dict, cell_fingerprints=None,
                 scalar_geometry=False):
    np, pv, to_numpy, composite_type, grid_type, reader_type = _dependencies()
    reader = reader_type()
    errors = []
    reader.AddObserver("ErrorEvent", lambda *_: errors.append(True))
    reader.GetExecutive().AddObserver("ErrorEvent", lambda *_: errors.append(True))
    reader.SetFileName(str(case_path))
    if scalar_geometry:
        # Do not let VTK decode segmented flow arrays even temporarily.
        reader.UpdateInformation()
        reader.DisableAllCellArrays()
        reader.DisableAllFaceArrays()
        for name in ("SV_T", "SV_DENSITY"):
            reader.SetCellArrayStatus(name, 1)
    reader.Update()
    output = reader.GetOutput()
    if errors or reader.GetErrorCode() or output is None:
        raise ValueError("VTK did not read the native CFF Case/Data")

    blocks = []
    for index in range(output.GetNumberOfBlocks()):
        grid = output.GetBlock(index)
        if not isinstance(grid, grid_type) or not grid.GetNumberOfCells() or not grid.GetNumberOfPoints():
            raise ValueError(f"Empty or non-volume CFF block {index}")
        name = output.GetMetaData(index).Get(composite_type.NAME()) or None
        if cell_fingerprints is not None:
            name = _fingerprinted_block_name(np, to_numpy, grid, name, domains, cell_fingerprints)
        blocks.append((name, grid.GetNumberOfCells()))
    for role, index in _match_domains(domains, blocks).items():
        grid = output.GetBlock(index)
        count = grid.GetNumberOfCells()
        attrs = grid.GetCellData()
        source_names = ["SV_T"]
        if cell_fingerprints is not None:
            source_names.append("SV_DENSITY")
        if role != "solid" and not scalar_geometry:
            source_names.extend(("SV_P", "SV_U", "SV_V", "SV_W"))
        data = {}
        for name in source_names:
            array = attrs.GetArray(name)
            if array is None:
                raise ValueError(f"Missing {name} in CFF domain {domains[role]['name']}")
            data[name] = _finite_array(
                np, to_numpy(array), (count,), f"{role}.{name}", positive=name in ("SV_T", "SV_DENSITY"),
            ).copy()

        # The reader attaches empty fluid arrays to solid grids, and carries
        # the global point table in every block. Clean before PyVista filters.
        attrs.Initialize()
        mesh = pv.wrap(grid).remove_unused_points()
        _finite_array(np, mesh.points, (mesh.n_points, 3), f"{role} coordinates")
        mesh = mesh.compute_cell_sizes(length=False, area=False, volume=True)
        mesh.cell_data["volume_m3"] = _finite_array(
            np, mesh.cell_data.pop("Volume"), (count,), f"{role} volume", positive=True,
        )
        mesh.cell_data["temperature_k"] = data["SV_T"]
        if cell_fingerprints is not None:
            mesh.cell_data["density_kg_m3"] = data["SV_DENSITY"]
        if role != "solid" and not scalar_geometry:
            mesh.cell_data["pressure_pa"] = data["SV_P"]
            mesh.cell_data["velocity_m_s"] = np.column_stack([data[name] for name in ("SV_U", "SV_V", "SV_W")])
        mesh.save(output_dir / f"{role}.vtu")


def _run_reader(case_path, output_dir, domains, cell_fingerprints=None, *, scalar_geometry=False):
    package_root = Path(__file__).resolve().parents[2]
    script = (
        "import json,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
        "from fluent_cfd.post.field_reader import _read_native; "
        "_read_native(Path(sys.argv[2]),Path(sys.argv[3]),**json.load(sys.stdin))"
    )
    try:
        process = subprocess.run(
            [sys.executable, "-B", "-c", script, str(package_root), str(case_path), str(output_dir)],
            input=json.dumps({"domains": domains, "cell_fingerprints": cell_fingerprints,
                              "scalar_geometry": scalar_geometry}),
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=_WORKER_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Isolated VTK CFF reader exceeded {_WORKER_TIMEOUT_S} s") from exc
    if process.returncode:
        diagnostic = (process.stderr or process.stdout).strip().splitlines()
        detail = f": {diagnostic[-1][:400]}" if diagnostic else ""
        if process.returncode == 0xC0000005:
            detail = f" (native access violation 0xC0000005){detail}"
        raise ValueError(f"Isolated VTK CFF reader failed (exit {process.returncode}){detail}")


def _limits(values):
    return [float(values.min()), float(values.max())]


def field_summary(fields: dict) -> dict:
    """Summarize validated cell arrays by resolved role using SI units."""
    np, pv, *_ = _dependencies()
    if not isinstance(fields, dict) or set(fields) != set(_DOMAINS):
        raise ValueError("Expected three CFF field domains: hot, cold and solid")
    result = {}
    for role in _DOMAINS:
        mesh = fields[role]
        if not isinstance(mesh, pv.UnstructuredGrid) or not mesh.n_cells or not mesh.n_points:
            raise ValueError(f"Empty or invalid field grid for {role}")
        count = mesh.n_cells
        bounds = _finite_array(np, mesh.bounds, (6,), f"{role} bounds")
        temperature = _finite_array(
            np, mesh.cell_data.get("temperature_k"), (count,), f"{role} temperature", positive=True,
        )
        volume = _finite_array(np, mesh.cell_data.get("volume_m3"), (count,), f"{role} cell volume", positive=True)
        total = float(np.sum(volume, dtype=np.float64))
        if not isfinite(total) or total <= 0:
            raise ValueError(f"Invalid total CFF volume for {role}")
        bulk_temperature = float(np.dot(temperature, volume / total))
        if not isfinite(bulk_temperature):
            raise ValueError(f"Invalid bulk CFF temperature for {role}")
        summary = {
            "count": count,
            "bounds_m": {axis: bounds[2 * i:2 * i + 2].tolist() for i, axis in enumerate("xyz")},
            "volume_m3": total,
            "t_bulk_k": bulk_temperature,
            "temperature_range_k": _limits(temperature),
        }
        if role != "solid":
            pressure = _finite_array(np, mesh.cell_data.get("pressure_pa"), (count,), f"{role} pressure")
            velocity = _finite_array(np, mesh.cell_data.get("velocity_m_s"), (count, 3), f"{role} velocity")
            speed = np.hypot(np.hypot(velocity[:, 0], velocity[:, 1]), velocity[:, 2])
            _finite_array(np, speed, (count,), f"{role} speed")
            summary.update(pressure_range_pa=_limits(pressure), speed_range_m_s=_limits(speed))
        result[role] = summary
    return result


def _validate_reader_topology(folder, files):
    # The qualified Windows VTK 9.7.2 reader crashes on Fluent polyhedra.
    # Use the same bounded, read-only CFF census as the diagnostic reader.
    from importlib.metadata import version
    if sys.platform != "win32" or version("vtk") != "9.7.2":
        return
    from .cff_arrays import read_cell_zones
    census = read_cell_zones(folder, files=files)
    if not census or any(zone["cellType"] != 4 for zone in census.values()):
        raise ValueError("VTK 9.7.2 CFF geometry is qualified for hexahedra only. "
                         "Use cell-audit or report --cells for supported polyhedra.")


def _restore_coordinates(fields, native_points):
    """Match VTK points to unique native triples before measuring the fine mesh."""
    import numpy as np
    source = np.unique(native_points, axis=0)  # shadows can duplicate exact points
    packed = np.dtype([("x","<f4"), ("y","<f4"), ("z","<f4")])
    def keys(points):
        return np.ascontiguousarray(points, dtype="<f4").view(packed).ravel()
    table, order = np.unique(keys(source), return_index=True)
    if len(table) != len(source):
        raise ValueError("Ambiguous native coordinates at VTK float32 precision")
    for role, grid in fields.items():
        requested = keys(grid.points)
        loc = np.searchsorted(table, requested)
        if (np.any(loc == len(table)) or not np.array_equal(table[loc], requested)):
            raise ValueError(f"Unknown VTK point for {role}")
        restored = source[order[loc]]
        if not np.array_equal(grid.points, restored.astype(grid.points.dtype)):
            raise ValueError(f"Inconsistent VTK point precision for {role}")
        grid.points = restored
        sized = grid.compute_cell_sizes(length=False, area=False, volume=True)
        grid.cell_data["volume_m3"] = sized.cell_data["Volume"].copy()


def _bind_audited_flow(fields, cells):
    """VTK 9.7.2 can lose disjoint SV_P/U/V/W ranges separated by a solid.

    Read those four fields from the checked CFF arrays. Before attaching them,
    compare the ordered VTK temperature, density, centers and cell volumes with
    the audited native zone. Never guess a block from enumeration order.
    """
    import numpy as np
    audit, arrays, geo = cells
    for role, grid in fields.items():
        first, last = audit["domains"][role]["cell_ids"]
        rows = slice(first - 1, last)
        if (grid.n_cells != last - first + 1 or np.any(grid.celltypes != 12)
                or not np.array_equal(grid.cell_data["temperature_k"], arrays["temperature_k"][rows])
                or not np.array_equal(grid.cell_data["density_kg_m3"], arrays["density"][rows])):
            raise ValueError(f"Native scalar order or cell type mismatch for {role}")
        if (not np.allclose(grid.cell_centers().points, geo["centers_m"][rows], rtol=0, atol=1e-12)
                or not np.allclose(grid.cell_data["volume_m3"], geo["volumes_m3"][rows], rtol=2e-5, atol=0)):
            raise ValueError(f"Native geometry mismatch for {role}")
        if role != "solid":
            grid.cell_data["pressure_pa"] = _finite_array(
                np, arrays["gauge_pa"][rows], (grid.n_cells,), f"{role} pressure").copy()
            grid.cell_data["velocity_m_s"] = _finite_array(
                np, np.column_stack([arrays[key][rows] for key in "uvw"]),
                (grid.n_cells, 3), f"{role} velocity")


def read_fields(
    results_dir: Path, *, files: dict, mesh: dict, zones: dict, reference: dict | None = None,
    cell_fingerprints: dict | None = None, scratch_dir: Path | None = None, audited_cells=None,
) -> dict:
    """Read accepted native CFF fields, returning compact PyVista grids by domain.

    The VTK reader runs in a subprocess so a native failure cannot exit the
    caller. Optional native bulk temperature references are checked to 0.01 K.
    Ordered native fingerprints additionally bind ambiguous blocks and retain density.
    """
    folder = Path(results_dir).resolve()
    files = files.copy() if isinstance(files, dict) else files
    _verified_files(folder, files)
    domains = _expected_domains(mesh, zones)
    if cell_fingerprints is not None and (
        not isinstance(cell_fingerprints, dict) or set(cell_fingerprints) != set(_DOMAINS)
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
               for value in cell_fingerprints.values())
        or len(set(cell_fingerprints.values())) != len(_DOMAINS)
    ):
        raise ValueError("Expected distinct audited cell fingerprints for all three domains")
    _, pv, *_ = _dependencies()
    _validate_reader_topology(folder, files)
    with TemporaryDirectory(prefix="fluent-cff-", dir=scratch_dir) as temporary:
        output_dir = Path(temporary)
        if audited_cells is not None:
            if cell_fingerprints is None or audited_cells[0]["native_files"] != files:
                raise ValueError("Missing fingerprint or inconsistent native files in CFF audit")
            _run_reader(folder / _CASE, output_dir, domains, cell_fingerprints, scalar_geometry=True)
        elif cell_fingerprints is None:
            _run_reader(folder / _CASE, output_dir, domains)
        else:
            _run_reader(folder / _CASE, output_dir, domains, cell_fingerprints)
        _verified_files(folder, files)
        fields = {role: pv.read(output_dir / f"{role}.vtu") for role in _DOMAINS}

    if audited_cells is not None:
        _restore_coordinates(fields, audited_cells[1]["xyz"])
        _bind_audited_flow(fields, audited_cells)
    summary = field_summary(fields)
    extents = mesh.get("extents_m")
    if extents is not None:
        for axis in "xyz":
            observed = [
                min(values["bounds_m"][axis][0] for values in summary.values()),
                max(values["bounds_m"][axis][1] for values in summary.values()),
            ]
            expected = extents.get(axis) if isinstance(extents, dict) else None
            if not isinstance(expected, (list, tuple)) or len(expected) != 2 or any(
                type(target) not in (int, float) or not isclose(bound, target, rel_tol=1e-6, abs_tol=1e-10)
                for bound, target in zip(observed, expected)
            ):
                raise ValueError(f"CFF bounds in metres disagree with the native {axis} extent")
    for role, values in summary.items():
        if values["count"] != domains[role]["count"]:
            raise ValueError(f"Field grid count differs from native cell count for {role}")
        key = f"{role}_t_bulk_k"
        if reference is not None and key in reference:
            target = reference[key]
            if type(target) not in (int, float) or not 0 < target < float("inf"):
                raise ValueError(f"Invalid native bulk temperature reference {key}")
            if not isclose(values["t_bulk_k"], target, rel_tol=0, abs_tol=_TEMPERATURE_TOL_K):
                raise ValueError(f"CFF bulk temperature disagrees with native reference {key}")
    return fields
