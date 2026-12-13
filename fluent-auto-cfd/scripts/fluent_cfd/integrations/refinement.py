"""Read-only contract for the PCHE Cartesian Hex8 grid family."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest, sha256
from math import fsum, isclose, prod
from pathlib import Path
import re

from .gci import _LEVELS, _checked_path, _mesh_path, _number, _object, _sha
from ..results import digest


TRIAD_SCHEMA = "pche-uniform-triad/v1"
OBSERVATION_SCHEMA = "pche-uniform-observations/v1"
RECEIPT_SCHEMA = "pche-uniform-solver-metrics/v1"

_PLANES = {"x": (0., .030), "y": (0., .0004, .0014, .0018),
           "z": (0., .0004, .0014, .0018, .0028, .0032)}
_BOXES = {
    "cold_fluid": (.0004, .0004, 0., .0014, .0014, .030),
    "hot_fluid": (.0004, .0018, 0., .0014, .0028, .030),
    "solid_side_minus": (0., 0., 0., .0004, .0032, .030),
    "solid_side_plus": (.0014, 0., 0., .0018, .0032, .030),
    "solid_cap_minus": (.0004, 0., 0., .0014, .0004, .030),
    "solid_separator": (.0004, .0014, 0., .0014, .0018, .030),
    "solid_cap_plus": (.0004, .0028, 0., .0014, .0032, .030),
}
_DOMAINS = {"cold_fluid": "fluid", "hot_fluid": "fluid", "solid_wall": "solid"}
_INTERFACES = {f"{side}_fluid_interface": f"{side}_fluid" for side in ("cold", "hot")}
_FACES = {"exterior:solid_wall": "wall", **dict.fromkeys(_INTERFACES, "wall"),
          **{f"{side}_fluid_{port}": kind for side in ("hot", "cold")
             for port, kind in (("inlet", "velocity-inlet"), ("outlet", "pressure-outlet"))},
          **{f"interior-{name}": "interior" for name in _DOMAINS}}
_GRID_ARTIFACTS = {"inspection_sha256": "inspection.json", "producer_sha256": "producer-manifest.json",
                   "bridge_sha256": "bridge-manifest.json", "bridge_plan_sha256": "bridge-plan.json",
                   "mesh_sha256": "fluent-bridge.msh", "gmsh_sha256": "mesh.msh"}
_JSON_FIELDS = ("inspection_sha256", "producer_sha256", "bridge_sha256")
_SOURCE_MODEL = "native/model.scdoc"
_MAX_CELLS = 999_999


def _require(ok, detail):
    if not ok:
        raise ValueError(f"PCHE refinement evidence: {detail}")


def _same(value, target, *, tol=1e-8, absolute=0.):
    return isclose(_number(value, "measurement"), target, rel_tol=tol, abs_tol=absolute)


def _matches_values(report, values, *, tol=1e-8, absolute=0.):
    return isinstance(report, dict) and report.keys() == values.keys() and all(
        _same(report[key], value, tol=tol, absolute=absolute) for key, value in values.items()
    )


def _file_hash(path):
    # SpaceClaim seals empty stderr files when a native command succeeds.
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@dataclass
class _Snapshot:
    root: Path
    signatures: dict

    def bind(self, relative, signature, *, as_object=False):
        path = _mesh_path(self.root, relative)
        expected = _sha(signature, relative)
        if as_object:
            raw = path.read_bytes()
            actual = sha256(raw).hexdigest()
        else:
            actual = _file_hash(path)
        _require(actual == expected, f"{relative} bytes disagree with the bound SHA-256")
        _require(self.signatures.setdefault(path, expected) == expected, f"{relative} has conflicting bindings")
        return _object(raw, relative) if as_object else path

    def confirm(self):
        _require(all(_file_hash(_checked_path(path)) == expected for path, expected in self.signatures.items()),
                 "source artifacts changed during replay")


def _icad(triad, snapshot):
    root = "icad-native/"
    icad_sha = _sha(triad["icad_model_sha256"], "ICAD native model")
    report_sha = triad["icad_acceptance_sha256"]
    accepted = snapshot.bind("icad-verify.json", report_sha, as_object=True)
    saved_path = root + "acceptance.json"
    saved_sha = digest(_mesh_path(snapshot.root, saved_path))
    _require(snapshot.bind(saved_path, saved_sha, as_object=True) == accepted,
             "saved ICAD acceptance disagrees with independent verification")
    _require(accepted["status"] == "PASSED" and accepted["live"] is True and accepted["prototype"] is True
             and accepted["cad"] == "spaceclaim" and accepted["native_sha256"] == icad_sha
             and accepted["evidence"][_SOURCE_MODEL] == icad_sha,
             "expected the shared live and independently reopened SpaceClaim ICAD source")
    evidence = accepted["evidence"]
    replay_keys = {"observation.json", "native/build.json", "native/reopen.json", _SOURCE_MODEL}
    _require(replay_keys <= evidence.keys(), "incomplete ICAD file inventory")
    records = {name: snapshot.bind(root + name, value, as_object=name in replay_keys - {_SOURCE_MODEL})
               for name, value in evidence.items()}
    observation, built, reopened = (records[key] for key in ("observation.json", "native/build.json",
                                                            "native/reopen.json"))
    _require(observation["native"] == "model.scdoc" and observation["sha256"] == reopened["loaded_sha256"] == icad_sha
             and built["stage"] == "build" and reopened["stage"] == "reopen"
             and type(built["pid"]) is int and type(reopened["pid"]) is int and built["pid"] != reopened["pid"]
             and all(report == {key: observation[stage][key] for key in report}
                     for stage, report in (("build", built), ("reopen", reopened))),
             "ICAD build and independent reopen disagree")
    bodies = {row["id"]: row for row in reopened["bodies"]}
    _require(len(reopened["bodies"]) == len(bodies) == len(_BOXES) and bodies.keys() == _BOXES.keys(),
             "unexpected ICAD body layout")
    volumes = {}
    for name, exact in _BOXES.items():
        row = bodies[name]
        bounds = row["bounds_mm"]
        _require(row["closed"] is True and row["pieces"] == 1 and row["faces"] == 6
                 and len(bounds) == 6 and all(_same(value, target * 1_000, absolute=1e-9)
                                               for value, target in zip(bounds, exact)),
                 f"ICAD body {name} differs from the frozen PCHE geometry")
        volume = prod(b - a for a, b in zip(exact[:3], exact[3:]))
        _require(_same(row["volume_mm3"], volume * 1e9) and _same(row["kernel_volume_mm3"], volume * 1e9),
                 f"ICAD body {name} volume differs from its measured bounds")
        volumes[name] = _number(row["kernel_volume_mm3"], name, positive=True) * 1e-9
    return {"native_sha256": icad_sha, "verification_sha256": _sha(report_sha, "ICAD verification"),
            "acceptance_sha256": saved_sha,
            "attempt": accepted["attempt"], "reopen_pid": reopened["pid"],
            "domain_volume_m3": {**{key: volumes[key] for key in _DOMAINS if key != "solid_wall"},
                                 "solid_wall": fsum(value for key, value in volumes.items()
                                                    if key not in _DOMAINS)}}


def _native_coordinates(path):
    """Measure the staged ASCII bridge's full Cartesian node inventory."""
    with path.open(encoding="ascii") as stream:
        title, dimension, totals, data = (stream.readline(256).strip() for _ in range(4))
        nodes = re.fullmatch(r"\(10 \(0 1 ([0-9a-f]+) 0 3\)\)", totals)
        _require(title.startswith('(0 "') and dimension == "(2 3)" and nodes is not None
                 and data == f"(10 (1 1 {nodes[1]} 1 3)(", "unexpected Fluent ASCII node section")
        node_count = int(nodes[1], 16)
        _require(8 <= node_count <= 2 * (_MAX_CELLS + 1), "Fluent ASCII node census outside the coupon scope")
        coordinates = set()
        for _ in range(node_count):
            point = tuple(_number(float(token), "Fluent ASCII coordinate") for token in stream.readline(256).split())
            _require(len(point) == 3, "malformed Fluent ASCII coordinate")
            coordinates.add(tuple(round(value, 12) for value in point))
        _require(stream.readline(256).strip() == "))", "Fluent ASCII node section did not close")
        census = re.fullmatch(r"\(12 \(0 1 ([0-9a-f]+) 0\)\)", stream.readline(256).strip())
        _require(census is not None, "missing Fluent ASCII global cell census")
    axes = dict(zip("xyz", (sorted(set(axis)) for axis in zip(*coordinates))))
    _require(len(coordinates) == node_count == prod(map(len, axes.values()))
             and int(census[1], 16) == prod(len(axis) - 1 for axis in axes.values()),
             "Fluent ASCII grid points do not form a complete Cartesian product")
    return node_count, axes


def _spacing(inspection, axes, level):
    native = {}
    for axis, planes in _PLANES.items():
        coordinates = axes[axis]
        _require(coordinates[0] == planes[0] and coordinates[-1] == planes[-1]
                 and set(planes) <= set(coordinates), f"{level} native {axis} extents or CAD partition differ")
        report = inspection["native_spacing"][axis]
        _require(len(report) == len(planes) - 1, f"{level} has an incomplete {axis} spacing inventory")
        native[axis] = []
        for lo, hi, recorded in zip(planes, planes[1:], report):
            interval = recorded["interval_m"]
            points = [point for point in coordinates if lo <= point <= hi]
            steps = [end - start for start, end in zip(points, points[1:])]
            step = (hi - lo) / len(steps)
            _require(len(interval) == 2 and _same(interval[0], lo, absolute=1e-12)
                     and _same(interval[1], hi, absolute=1e-12) and type(recorded["divisions"]) is int
                     and recorded["divisions"] == len(steps) and all(_same(v, step, tol=1e-7) for v in steps)
                     and _same(recorded["first_m"], steps[0], absolute=2e-12)
                     and _same(recorded["last_m"], steps[-1], absolute=2e-12),
                     f"{level} reported {axis} spacing differs from the staged Fluent mesh")
            native[axis].append({"interval_m": [lo, hi], "divisions": len(steps), "mean_m": step,
                                 "min_m": min(steps), "max_m": max(steps),
                                 "first_m": steps[0], "last_m": steps[-1]})
    return native


def _bridge(inspection, bridge, mesh_sha, gmsh_sha, level, nodes, total, domain_counts, volumes):
    _require(bridge["schema"] == "am12-cht-bridge-conversion/v1" and bridge["source_file"] == "mesh.msh"
             and bridge["fluent_file"] == "fluent-bridge.msh"
             and bridge["status"] == "pass" and bridge["source_sha256"] == gmsh_sha
             and bridge["fluent_sha256"] == bridge["mesh_sha256"] == mesh_sha
             and bridge["coordinate_unit"] == "m" and bridge["node_count"] == nodes
             and bridge["cell_count"] == total and bridge["face_count"] == inspection["faces"],
             f"{level} invalid Gmsh to Fluent bridge")
    audited = bridge["topology_audit"]
    for key in ("status", "mesh_sha256", "node_count", "cell_count", "face_count", "domain_zones", "face_zones",
                "interfaces", "periodic_pairs", "source_volume_m3", "target_volume_m3"):
        _require(audited[key] == bridge[key], f"{level} bridge topology audit differs from the export")
    domains, faces, interfaces = (bridge[key] for key in ("domain_zones", "face_zones", "interfaces"))
    _require(domains.keys() == _DOMAINS.keys() and faces.keys() == _FACES.keys()
             and interfaces.keys() == _INTERFACES.keys()
             and all(inspection[key] == bridge[key] for key in ("domain_zones", "face_zones", "interfaces"))
             and bridge["periodic_pairs"] == inspection["periodic_pairs"] == {},
             f"{level} domain, boundary or interface inventory disagrees")
    for name, kind in _DOMAINS.items():
        row, count = domains[name], domain_counts[name]
        _require(row["kind"] == kind and row["cell_count"] == count and row["cell_families"] == {"hex8": count}
                 and _same(row["source_volume_m3"], volumes[name]) and _same(row["target_volume_m3"], volumes[name]),
                 f"{level} mesh domain census or volume differs for {name}")
    for name, kind in _FACES.items():
        row = faces[name]
        _require(row["type"] == kind and type(row["face_count"]) is int and row["face_count"] > 0,
                 f"{level} invalid face zone {name}")
    _require(sum(row["face_count"] for row in faces.values()) == inspection["faces"],
             f"{level} face counts do not sum to the native input total")
    for name, fluid in _INTERFACES.items():
        row = interfaces[name]
        _require(row["encoding"] == "two_owner_wall" and row["fluid_domain"] == fluid
                 and row["solid_domain"] == "solid_wall" and row["face_count"] == faces[name]["face_count"]
                 and row["zone_id"] == faces[name]["zone_id"], f"{level} interface is not audited as conformal: {name}")
    return {name: row["face_count"] for name, row in faces.items()}


def _grid(snapshot, level, grid, icad):
    _require(isinstance(grid, dict) and grid.keys() == _GRID_ARTIFACTS.keys(), f"invalid {level} artifact inventory")
    files = {key: snapshot.bind(f"{level}/{name}", grid[key], as_object=key in _JSON_FIELDS)
             for key, name in _GRID_ARTIFACTS.items()}
    inspection, producer, bridge = (files[key] for key in _JSON_FIELDS)
    mesh_sha, gmsh_sha = (_sha(grid[key], key) for key in ("mesh_sha256", "gmsh_sha256"))
    _require(inspection["schema"] == "pche-external-mesh-inspection/v1" and inspection["status"] == "pass"
             and inspection["cell_type"] == "Hex8" and inspection["coordinate_unit"] == "m"
             and inspection["fluent_status"] == "offline_ascii_topology_audited"
             and inspection["fluent_mesh"] == "fluent-bridge.msh"
             and inspection["fluent_mesh_sha256"] == mesh_sha and inspection["gmsh_mesh_sha256"] == gmsh_sha
             and producer["schema"] == "pche-external-mesh-producer/v1" and producer["status"] == "pass"
             and producer["level"] == level and producer["gmsh_mesh_sha256"] == gmsh_sha
             and producer["bridge_plan_sha256"] == _sha(grid["bridge_plan_sha256"], "bridge plan")
             and producer["native_geometry"] == f"icad-native/{_SOURCE_MODEL}"
             and producer["icad_geometry_from_reopen"] is True
             and producer["icad_attempt"] == icad["attempt"] and producer["icad_independent_reopen_pid"] == icad["reopen_pid"]
             and inspection["icad_sha256"] == producer["icad_sha256"] == icad["native_sha256"]
             and type(inspection["reader_pid"]) is int and type(inspection["producer_pid"]) is int
             and inspection["reader_pid"] != inspection["producer_pid"] == producer["producer_pid"],
             f"{level} incompatible producer, inspection, mesh or ICAD identity")
    nodes, axes = _native_coordinates(files["mesh_sha256"])
    spacing = _spacing(inspection, axes, level)
    counts = {axis: [row["divisions"] for row in rows] for axis, rows in spacing.items()}
    nx, ny, nz = (sum(counts[axis]) for axis in "xyz")
    total = nx * ny * nz
    cold, hot = (nx * counts["y"][1] * counts["z"][index] for index in (1, 3))
    domains = {"cold_fluid": cold, "hot_fluid": hot, "solid_wall": total - cold - hot}
    extents = {axis: [values[0], values[-1]] for axis, values in axes.items()}
    _require(type(inspection["cells"]) is int and 0 < total <= _MAX_CELLS
             and inspection["cells"] == producer["expected_cells"] == total
             and inspection["nodes"] == nodes and counts == producer["divisions_by_axis_interval"]
             and all(len(inspection["extents_m"][axis]) == 2 and all(_same(a, b, absolute=1e-12)
                     for a, b in zip(inspection["extents_m"][axis], target)) for axis, target in extents.items()),
             f"{level} native census does not match structured geometry")
    volumes = icad["domain_volume_m3"]
    volume = fsum(volumes.values())
    observed = _number(inspection["total_volume_m3"], level, positive=True)
    _require(_same(observed, volume) and _matches_values(inspection["volumes_m3"], volumes)
             and _matches_values(bridge["source_gmsh_volumes_m3"], volumes)
             and _matches_values(producer["icad_domain_volumes_m3"], volumes),
             f"{level} volume differs from the common ICAD model")
    faces = _bridge(inspection, bridge, mesh_sha, gmsh_sha, level, nodes, total, domains, volumes)
    quality = inspection["quality"]
    _require(quality.keys() == {"minSJ", "minSICN"} and all(
        row["status"] == "pass" and row["threshold"] == .20 and row["evaluated_cells"] == total
        and .20 <= _number(row["min"], metric) <= 1 for metric, row in quality.items()
    ) and _number(inspection["min_jacobian_m3"], "minimum Gmsh Jacobian", positive=True),
             f"{level} native Gmsh quality gate failed")
    min_volume = prod(min(row["mean_m"] for row in spacing[axis]) for axis in "xyz")
    _require(_same(inspection["min_volume_m3"], min_volume, tol=1e-7),
             f"{level} native Gmsh minimum cell volume differs from measured spacing")
    first_layer = {}
    for fluid, band in (("cold_fluid", 1), ("hot_fluid", 3)):
        y, z = spacing["y"][1], spacing["z"][band]
        thickness = {"y_minus": y["first_m"], "y_plus": y["last_m"],
                     "z_minus": z["first_m"], "z_plus": z["last_m"]}
        first_layer[fluid] = thickness
        _require(_matches_values(inspection["first_hex_wall_normal_thickness_m"][fluid], thickness, absolute=2e-12)
                 and _matches_values(inspection["wall_to_first_centroid_m"][fluid],
                                     {wall: value / 2 for wall, value in thickness.items()}, absolute=1e-12),
                 f"{level} near-wall measurements differ from the staged Fluent mesh")
    h = (observed / total)**(1 / 3)
    _require(_same(inspection["volume_equivalent_h_m"], h), f"{level} equivalent size differs")
    return {"level": level, "mesh_file": f"{level}/fluent-bridge.msh", "mesh_sha256": mesh_sha,
            "artifact_sha256": grid, "cell_count": total, "node_count": nodes, "face_count": inspection["faces"],
            "domain_volume_m3": observed, "domain_volumes_m3": inspection["volumes_m3"], "h_m": h,
            "extents_m": extents, "native_spacing": spacing, "first_hex_wall_normal_thickness_m": first_layer,
            "wall_to_first_centroid_m": {fluid: {wall: value / 2 for wall, value in walls.items()}
                                         for fluid, walls in first_layer.items()},
            "cells_by_domain": domains, "faces_by_zone": faces, "interfaces": inspection["interfaces"],
            "minimum_volume_m3": min_volume, "gmsh_quality": quality}


def _pair(denser, lighter):
    label = f"{lighter['level']}/{denser['level']}"
    ratios = {}
    for axis in "xyz":
        pairs = zip(denser["native_spacing"][axis], lighter["native_spacing"][axis])
        ratios[axis] = []
        for fine, coarse in pairs:
            _require(fine["divisions"] > coarse["divisions"] and fine["max_m"] < coarse["min_m"],
                     f"{label}: {axis} did not refine throughout CAD interval {fine['interval_m']}")
            ratios[axis].append(coarse["mean_m"] / fine["mean_m"])
    for fluid, walls in denser["first_hex_wall_normal_thickness_m"].items():
        _require(all(value < lighter["first_hex_wall_normal_thickness_m"][fluid][wall]
                     for wall, value in walls.items()), f"{label}: {fluid} first layer did not refine")
    _require(denser["cell_count"] > lighter["cell_count"] and denser["h_m"] < lighter["h_m"]
             and all(value > lighter["cells_by_domain"][name] for name, value in denser["cells_by_domain"].items()),
             f"{label}: the full CHT domain did not refine")
    return {"r_h": lighter["h_m"] / denser["h_m"], "r_spacing": ratios}


def read_uniform_triad(path: Path, raw: bytes | None = None):
    """Replay frozen CAD provenance and all three grid measurements without a solver."""
    path = _checked_path(path)
    raw = path.read_bytes() if raw is None else raw
    signature = sha256(raw).hexdigest()
    snapshot = _Snapshot(path.parent, {path: signature})
    triad = _object(raw, "PCHE triad")
    _require(triad.keys() == {"schema", "dimension", "icad_model_sha256", "icad_acceptance_sha256", "grids"}
             and triad["schema"] == TRIAD_SCHEMA and type(triad["dimension"]) is int and triad["dimension"] == 3
             and isinstance(triad["grids"], dict) and triad["grids"].keys() == set(_LEVELS),
             "expected the PCHE whole-domain triad schema and three 3D grids")
    try:
        icad = _icad(triad, snapshot)
        rows = {level: _grid(snapshot, level, triad["grids"][level], icad) for level in _LEVELS}
        _require(len({row["mesh_sha256"] for row in rows.values()}) == 3, "the Fluent mesh identities are not distinct")
        _require(len({_sha(triad["grids"][level]["gmsh_sha256"], level) for level in _LEVELS}) == 3,
                 "the Gmsh mesh identities are not distinct")
        pairs = {"r21": _pair(rows["fine"], rows["medium"]), "r32": _pair(rows["medium"], rows["coarse"])}
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed PCHE refinement evidence") from exc
    return {"schema": TRIAD_SCHEMA, "triad_sha256": signature, "icad": icad, "grids": rows,
            "pairs": pairs}, snapshot.confirm


def native_quality(run, row):
    """Tie the coordinate audit to replayed G1/G2 native geometry and quality."""
    expected_zones = {"hot": {"cell": "hot_fluid", "inlet": "hot_fluid_inlet", "outlet": "hot_fluid_outlet",
                             "wall": "hot_fluid_interface", "shadow": "hot_fluid_interface-shadow"},
                      "cold": {"cell": "cold_fluid", "inlet": "cold_fluid_inlet", "outlet": "cold_fluid_outlet",
                               "wall": "cold_fluid_interface", "shadow": "cold_fluid_interface-shadow"},
                      "solid": "solid_wall", "insulated": ["exterior:solid_wall"], "periodic": []}
    level, mesh, setup, case = row["level"], run.mesh, run.setup["geometry"], run.case
    _require(case.hot.axis == "+x" and case.cold.axis == "-x" and case.physics.arrangement == "counter-current"
             and case.physics.viscous == "laminar" and run.zones == expected_zones
             and case.mesh.solver_length_unit == "m" and mesh["node_count"] == row["node_count"]
             and mesh["face_count"] == row["face_count"] and not mesh.get("periodic_readback"),
             f"{level} native Solver census, units, flow direction or zone roles differ")
    for axis, expected in row["extents_m"].items():
        _require(len(mesh["extents_m"][axis]) == 2 and all(_same(value, target, tol=1e-6, absolute=1e-10)
                 for value, target in zip(mesh["extents_m"][axis], expected)), f"{level} native {axis} extent differs")
    domains = {key.removesuffix("_fluid").removesuffix("_wall"): value for key, value in row["domain_volumes_m3"].items()}
    _require(_matches_values(setup["volumes_m3"], domains, tol=1e-6) and
             _same(mesh["total_volume_m3"], row["domain_volume_m3"], tol=1e-6)
             and _same(mesh["minimum_volume_m3"], row["minimum_volume_m3"], tol=1e-6),
             f"{level} native Solver volume differs")
    zone_data = mesh["zones"]
    for name, kind in _DOMAINS.items():
        actual = zone_data[name]
        _require(actual["kind"] == "cell" and actual["type"] == kind and actual["count"] == row["cells_by_domain"][name],
                 f"{level} native Solver domain census differs for {name}")
    for name, kind in _FACES.items():
        actual = zone_data[name]
        _require(actual["kind"] == "face" and actual["type"] == kind and actual["count"] == row["faces_by_zone"][name],
                 f"{level} native Solver face census differs for {name}")
    # V221's port x-coordinate report has been observed at the adjacent
    # cell center. The native corpus measures that offset separately from
    # the geometric port planes, which remain at x=0 and x=0.03 m.
    axial = row["native_spacing"]["x"][0]
    low, high = axial["interval_m"]
    first, last = low + axial["first_m"] / 2, high - axial["last_m"] / 2
    _require(_matches_values(setup["inlet_area_m2"], {"hot": 1e-6, "cold": 1e-6}, tol=1e-6)
             and _matches_values(setup["wall_area_m2"], {"hot": 1.2e-4, "cold": 1.2e-4}, tol=1e-6)
             and all(_matches_values(setup["port_coordinates_m"][side], ports, tol=1e-6, absolute=1e-10)
                     for side, ports in {"hot": {"inlet": first, "outlet": last},
                                         "cold": {"inlet": last, "outlet": first}}.items()),
             f"{level} native Solver port coordinates or areas differ")
    oq = _number(mesh["min_orthogonal_quality"], "Fluent orthogonal quality")
    skew, aspect = setup["max_equivolume_skew"], setup["max_aspect_ratio"]
    _require(case.mesh.min_orthogonal_quality <= oq <= 1, f"{level} native Fluent orthogonal quality fails")
    if case.mesh.max_equivolume_skew is not None:
        _require(0 <= _number(skew, "Fluent equivolume skew") <= case.mesh.max_equivolume_skew,
                 f"{level} native Fluent equivolume skew fails")
    if case.mesh.max_aspect_ratio is not None:
        _require(1 <= _number(aspect, "Fluent aspect ratio") <= case.mesh.max_aspect_ratio,
                 f"{level} native Fluent aspect ratio fails")
    return {"minimum_orthogonal_quality": oq, "maximum_equivolume_skew": skew,
            "maximum_equivolume_skew_by_domain": setup["max_equivolume_skew_by_domain"],
            "maximum_aspect_ratio": aspect, "minimum_cell_volume_m3": mesh["minimum_volume_m3"],
            "geometry": {key: setup[key] for key in ("volumes_m3", "inlet_area_m2", "wall_area_m2", "port_coordinates_m")},
            "port_coordinate_readback": "V221 adjacent cell-center coordinates",
            "y_plus": {"status": "not_applicable_to_laminar_model"}}

