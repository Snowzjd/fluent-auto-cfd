"""Offline V221 cell diagnostics. Keep rejected states separate from engineering reports.

The input is an independently replayed CFF pair. No clipping, resampling or
interpolation. Every cell is assigned to its original zone by native cell ID.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..config.loader import load_config
from ..physics.material_library import TemperatureTable
from ..physics.nitrogen import MAX_GAUGE_PA, is_nitrogen, validate_nitrogen
from ..results import hashes, read_bound
from ..verification import verified_run, replay_rejection
from .field_reader import _verified_files
from .port_flux import _specs


_ROLES = ("hot", "cold", "solid")
_ARCHIVE = ("run-manifest.json", "resolved-case.json", "mesh-audit.json", "zones.json",
            "results/g3.json")
_VOLUME_TOL = 2e-6
_TEMPERATURE_TOL_K = .01
_SCN2_DENSITY_RTOL = 1e-4  # Matches the independent N2 CFF port/density audit.
_CONSTANT_DENSITY_RTOL = 1e-10


def _archive(folder):
    if folder.resolve(strict=True) != folder or any(
            (folder / name).resolve(strict=True) != folder / name for name in
            (*_ARCHIVE, "results/final.cas.h5", "results/final.dat.h5")):
        raise ValueError("Cell diagnosis requires local unlinked evidence files")
    bound = hashes(folder, *_ARCHIVE)
    def read(name):
        return json.loads(read_bound(folder/name, bound[name]))
    record = read("run-manifest.json")
    # A resumed run inherits its setup through the verified parent checkpoint.
    # Bind the receipt, never fabricate or require a second setup in the child.
    source = "lineage.json" if "resumed_from" in record else "setup/setup-readback.json"
    if (folder / source).resolve(strict=True) != folder / source:
        raise ValueError("Cell diagnosis requires unlinked setup evidence")
    bound.update(hashes(folder, source))
    if record.get("version") != "V221" or record.get("command") != "simulate":
        raise ValueError("V221 configured simulation archive required")
    if record.get("status") == "passed":
        run = verified_run(folder)
        case, mesh, zones, setup, g3 = run.case, run.mesh, run.zones, run.setup, run.g3
    elif record.get("status") == "failed":
        proof = replay_rejection(folder)
        if proof.get("verified_rejection") is not True or any(
                bound[name] != value for name, value in proof["raw_evidence_sha256"].items() if name in bound):
            raise ValueError("Incomplete or changed rejected CFF archive")
        case = load_config(folder/"resolved-case.json")
        mesh, zones = read("mesh-audit.json")["mesh"], read("zones.json")
        setup, g3 = read("setup/setup-readback.json"), read("results/g3.json")
    else:
        raise ValueError("Expected an accepted G4 or a complete replayed G3 rejection")
    if (g3["passed"] is not (record["status"] == "passed") or record["case_sha256"] != case.sha256
            or record["mesh_sha256"] != case.mesh.sha256 or record["iteration"] != g3["iteration"]):
        raise ValueError("Archive identity or terminal state changed during replay")
    return record, case, mesh, zones, setup, g3, bound


def _domains(arrays, mesh, zones, owners):
    """Check the solver census and the CFF zone census independently of block order."""
    names = {s: zones[s]["cell"] for s in ("hot", "cold")}
    names["solid"] = zones["solid"]
    cells = arrays["cell_zones"]
    if len(cells) != 3 or set(cells) != set(names.values()):
        raise ValueError("CFF cell names differ from the resolved three-domain assembly")
    result, spans = {}, []
    for role, name in names.items():
        z, expected = cells[name], mesh["zones"][name]
        lo, hi = z["minId"], z["maxId"]
        if (expected["kind"] != "cell" or expected["type"] != ("solid" if role == "solid" else "fluid")
                or z["id"] != expected["id"] or z["dimension"] != 3 or z["cellType"] not in (4, 7)
                or lo < 1 or hi < lo or hi-lo+1 != expected["count"]):
            raise ValueError("CFF volume identity or element family disagrees with native census: " + role)
        result[role] = (name, z)
        spans.append((lo, hi))
    spans.sort()
    if (spans[0][0] != 1 or spans[-1][1] != mesh["cell_count"]
            or any(a[1]+1 != b[0] for a,b in zip(spans, spans[1:]))):
        raise ValueError("Overlapping or incomplete CFF cell ranges")
    for name, match in _specs(mesh,zones,owners).items():
        face = arrays["face_zones"].get(name)
        if (not face or any(face.get(key) != value for key, value in match.items() if key != "count")
                or face["maxId"] - face["minId"] + 1 != match["count"]):
            raise ValueError("CFF face identity, owner or pair mismatch: " + name)
    return result


def _extent(arrays, mesh):
    import numpy as np
    xyz = arrays["xyz"]
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Invalid CFF node coordinates")
    lower, upper = xyz.min(axis=0), xyz.max(axis=0)
    for j, axis in enumerate("xyz"):
        expected = np.asarray(mesh["extents_m"][axis])
        limits = np.array([lower[j], upper[j]])
        if (expected.shape != (2,) or not np.isfinite(expected).all() or not upper[j] > lower[j]
                or not np.allclose(limits, expected, atol=1e-10, rtol=1e-6)):
            raise ValueError("CFF coordinate extent disagrees with native metres: " + axis)
    return lower, upper


def _probe(index, field, centers, first):
    return {"cell_id": int(first + index), "center_m": centers[index].tolist(), "value":float(field[index])}


def _subsets(mask, weight, centers):
    import numpy as np
    count = int(np.count_nonzero(mask))
    volume = float(weight[mask].sum())
    point = None if not count else np.average(centers[mask], axis=0, weights=weight[mask]).tolist()
    return {"count": count, "volume_m3": volume, "volume_fraction": volume/float(weight.sum()),
            "volume_mean_position_m": point}


def _profile(centers, temperature, volume, reverse, *, axis, limits, count):
    """Nonoverlapping centroid bins. These are volumes, never face fluxes."""
    import numpy as np
    low, high = limits
    bins = np.floor((centers[:,axis]-low)/(high-low)*count).astype(np.int64)
    bins = np.clip(bins, 0, count-1)
    volumes = np.bincount(bins, weights=volume, minlength=count)
    means = np.bincount(bins, weights=volume*temperature, minlength=count)
    counts = np.bincount(bins, minlength=count)
    rev = None if reverse is None else np.bincount(bins, weights=volume*reverse, minlength=count)
    result = []
    for i in range(count):
        v = volumes[i]
        entry = {"start_m":float(low + (high-low)*i/count),
                 "end_m":float(low + (high-low)*(i+1)/count),
                 "count":int(counts[i]), "volume_m3":float(v),
                 "t_volume_k":float(means[i]/v) if v else None,
                 "reverse_volume_fraction":float(rev[i]/v) if v and rev is not None else None}
        result.append(entry)
    return result


def _scn2_material_readback(role, properties, temperature, density):
    """Match native CFF density to each cell's own static temperature."""
    import numpy as np

    # The qualified MaterialPair provides a common interval for all properties
    # in each material. Its bounds are inside every configured table.
    limits = properties.valid_temperature_k
    if limits is None or temperature.min() < limits[0] or temperature.max() > limits[1]:
        raise ValueError("CFF temperature outside the material's qualified interval: " + role)
    if density.shape != temperature.shape or not np.all(np.isfinite(density) & (density > 0)):
        raise ValueError("Invalid CFF material density: " + role)
    prop = properties.density_kg_m3
    if role == "solid":
        if isinstance(prop, TemperatureTable):
            raise ValueError("Expected the qualified constant SS316 density")
        reference = prop
        model, rtol = "constant", _CONSTANT_DENSITY_RTOL
    else:
        if not isinstance(prop, TemperatureTable):
            raise ValueError("Expected the qualified temperature-dependent SCN2 density")
        reference = np.interp(temperature, prop.temperature_k, prop.values)
        model, rtol = "piecewise_linear_temperature_table", _SCN2_DENSITY_RTOL
    max_error = float(np.max(np.abs(density - reference) / reference))
    if max_error > rtol:
        raise ValueError(f"CFF density disagrees with the qualified {properties.fluent_name} model for {role}: "
                         f"relative error {max_error:.6g} exceeds {rtol:.6g}")
    return {"material": properties.fluent_name, "temperature_valid_k": list(limits),
            "density_model": model, "density_range_kg_m3": [float(density.min()), float(density.max())],
            "density_max_relative_error": max_error, "density_relative_tolerance": rtol}


def _metrics(role, name, zone, arrays, geo, case, setup, g3, *, envelope, projection, nitrogen):
    import numpy as np
    start = zone["minId"]
    sl = slice(start-1, zone["maxId"])
    t, density = arrays["temperature_k"][sl], arrays["density"][sl]
    v, c = geo["volumes_m3"][sl], geo["centers_m"][sl]
    solid = role == "solid"
    properties = case.materials.solid if solid else case.materials.fluid
    if len(t) != zone["maxId"]-start+1 or not np.all(np.isfinite(t) & (t > 0)):
        raise ValueError("CFF temperature, density or zone assignment is inconsistent: " + role)
    material = None
    if nitrogen:
        material = _scn2_material_readback(role, properties, t, density)
    elif not np.allclose(density, properties.constants()["density_kg_m3"], atol=0, rtol=_CONSTANT_DENSITY_RTOL):
        raise ValueError("CFF temperature, density or zone assignment is inconsistent: " + role)
    volume = float(v.sum())
    expected_volume = setup["geometry"]["volumes_m3"][role]
    volume_error = abs(volume-expected_volume)/expected_volume
    tmean = float(np.average(t, weights=v))
    native_mean = g3["metrics"][role + "_t_bulk_k"]
    if (not math.isfinite(volume_error) or volume_error > _VOLUME_TOL
            or not math.isclose(tmean, native_mean, abs_tol=_TEMPERATURE_TOL_K, rel_tol=0)):
        raise ValueError(f"Cell integration differs from G2/G3 for {role}: relative volume {volume_error:.6g}, "
                         f"mean temperature difference {abs(tmean-native_mean):.6g} K")
    lower, upper = envelope
    # Separate roundoff from excursions. No clipping and no change to the native verdict.
    margin = 1e-7
    result = {"zone":name,"zone_id":zone["id"],"cell_type":zone["cellType"],"count":len(t),
              "cell_ids":[start,zone["maxId"]], "volume_m3":volume,"native_volume_m3":expected_volume,
              "relative_volume_error":volume_error,"mean_k":tmean,"native_mean_k":native_mean,
              "mean_error_k":abs(tmean-native_mean),
              "volume_std_k":float(np.sqrt(np.average((t-tmean)**2,weights=v))),
              "min_k":_probe(np.argmin(t),t,c,start),"max_k":_probe(np.argmax(t),t,c,start),
              "below_envelope":_subsets(t < lower-margin,v,c),"above_envelope":_subsets(t > upper+margin,v,c),
              "under_k":max(0.0,lower-float(t.min())),"over_k":max(0.0,float(t.max())-upper)}
    velocity = np.column_stack([arrays[k][sl] for k in ("u","v","w")])
    gauge = arrays["gauge_pa"][sl]
    reverse = None
    if solid:
        if not (np.isnan(gauge).all() and np.isnan(velocity).all()):
            raise ValueError("Pressure or velocity assigned to a solid zone")
    else:
        if not (np.isfinite(gauge).all() and np.isfinite(velocity).all()):
            raise ValueError("Missing CFF pressure or velocity in a fluid zone")
        if nitrogen and np.any(np.abs(gauge) > MAX_GAUGE_PA):
            raise ValueError("CFF pressure outside the SCN2 isobaric audit interval: " + role)
        axis = getattr(case, role).axis
        projected = velocity[:,"xyz".index(axis[1])] * (1 if axis[0]=="+" else -1)
        reverse = projected < 0
        speed = np.hypot(np.hypot(velocity[:,0],velocity[:,1]), velocity[:,2])
        pressure = gauge+case.physics.operating_pressure_pa
        result.update(axis=axis, min_absolute_pa=_probe(np.argmin(pressure),pressure,c,start),
                      nonpositive_absolute=_subsets(pressure <= 0,v,c),
                      pressure_gauge_range_pa=[float(gauge.min()),float(gauge.max())],
                      max_speed_m_s=_probe(np.argmax(speed),speed,c,start),
                      min_axial_m_s=_probe(np.argmin(projected),projected,c,start),
                      reverse_axial=_subsets(reverse,v,c))
    result["profile"] = _profile(c,t,v,reverse,**projection)
    if material is not None:
        result["material_readback"] = material
    return result

def _summarize(arrays, geo, mesh, zones, case, setup, g3):
    import numpy as np
    nitrogen = is_nitrogen(case)
    if nitrogen:
        validate_nitrogen(case)
    domains = _domains(arrays,mesh,zones,setup["owners"])
    lower, upper = _extent(arrays,mesh)
    n = mesh["cell_count"]
    if n != case.mesh.cell_count:
        raise ValueError("CFF and configured cell counts differ")
    for key in ("temperature_k","u","v","w","gauge_pa","density"):
        if arrays[key].shape != (n,):
            raise ValueError("Wrong CFF cell field length: " + key)
    volumes, centers = geo["volumes_m3"], geo["centers_m"]
    if (volumes.shape != (n,) or centers.shape != (n,3) or not np.isfinite(centers).all()
            or not np.all(np.isfinite(volumes) & (volumes > 0))
            or not np.all((centers >= lower-1e-10) & (centers <= upper+1e-10))):
        raise ValueError("Cell geometry is invalid or outside the native mesh")
    volume = float(volumes.sum())
    if not math.isclose(volume, mesh["total_volume_m3"], rel_tol=_VOLUME_TOL, abs_tol=0):
        raise ValueError("Reconstructed and native total mesh volumes differ")
    levels = [case.physics.solid_initial_temperature_k]
    for stream in (case.hot,case.cold):
        levels.extend((stream.inlet_temperature_k,stream.backflow_temperature_k,stream.initial_temperature_k))
    envelope = [min(levels), max(levels)]
    axis = "xyz".index(case.hot.axis[1])
    # Keep discrete axial layers intact in very short channels. Bins only
    # describe centroid populations, and are not engineering section samples.
    locations = (centers[:,axis]-lower[axis])/(upper[axis]-lower[axis])
    bins = min(16,len(np.unique(np.round(locations,7))))
    projection = {"axis":axis, "limits":(lower[axis],upper[axis]), "count":bins}
    by_domain = {role:_metrics(role,*domains[role],arrays,geo,case,setup,g3,
                              envelope=envelope,projection=projection,nitrogen=nitrogen) for role in _ROLES}
    result = {"domains":by_domain, "cell_count":n, "volume_m3":volume,
            "node_count_in_case":len(arrays["xyz"]), "face_count_in_case":len(arrays["c0"]),
            "native_mesh_counts_before_setup":{"node":mesh["node_count"],"face":mesh["face_count"]},
            "relative_closure_max":float(geo["closure_relative_max"]),
            "relative_face_warp_max":float(geo["face_warp_relative_max"]),
            "temperature_envelope_k":envelope, "excursion_margin_k":1e-7,
            "profile_axis":"xyz"[axis], "profile_count":bins,
            "bounds_m":{k:[float(v),float(w)] for k,v,w in zip("xyz",lower,upper)},
            "max_relative_volume_error":max(row["relative_volume_error"] for row in by_domain.values()),
            "max_mean_error_k":max(row["mean_error_k"] for row in by_domain.values()),
            "tolerances":{"relative_volume":_VOLUME_TOL,"mean_temperature_k":_TEMPERATURE_TOL_K},
            "flags":{"thermal_excursion":any(row[k]["count"] for row in by_domain.values()
                                             for k in ("below_envelope","above_envelope")),
                     "nonpositive_absolute_pressure":any(by_domain[role]["nonpositive_absolute"]["count"]
                                                         for role in ("hot","cold"))}}
    if nitrogen:
        result["scn2_material_readback"] = {
            "operating_pressure_pa": case.physics.operating_pressure_pa,
            "gauge_abs_limit_pa": MAX_GAUGE_PA,
            "domains": {role: row["material_readback"] for role, row in by_domain.items()},
        }
    return result


def _audited_cells(directory: Path) -> tuple[dict, dict, dict]:
    """Validate the bound CFF pair once for scalar audit and spatial consumers."""
    from .cff_arrays import read_cff_arrays
    from .cell_geometry import integrate_cells
    from ._hdf_worker import DLL_SHA256
    folder = Path(directory).absolute()
    record, case, mesh, zones, setup, g3, bound = _archive(folder)
    files = g3["files"]
    _verified_files(folder/"results",files)
    arrays = read_cff_arrays(folder/"results", files=files)
    _domains(arrays,mesh,zones,setup["owners"])
    geo = integrate_cells(arrays)
    stats = _summarize(arrays,geo,mesh,zones,case,setup,g3)
    _verified_files(folder/"results",files)
    if hashes(folder,*bound) != bound:
        raise ValueError("Source changed during cell diagnosis")
    result = {"schema":"fluent-auto-cfd/cell-audit-v1","run_id":folder.name,
              "source_status":record["status"], "mode":case.control.mode,
              "diagnostic_only":True, "verdict_changed":False,"iteration":g3["iteration"],
              "case_sha256":case.sha256,"mesh_sha256":case.mesh.sha256,
              "solver_sha256":record["solver_sha256"],"native_files":files,
              "evidence_sha256":bound, "backend_sha256":DLL_SHA256,
              "failed_checks":[name for name,ok in g3["checks"].items() if not ok],
              **stats, "definitions":[
                  "One-based CFF cell IDs. Signed polyhedral volume and first moments from oriented polygon faces.",
                  "SV_T static temperature [K]. Population standard deviation and mean weighted by cell volume.",
                  "Extrema are measured cell values, never clipped. Excursion counts ignore 1e-7 K of roundoff.",
                  "Negative axial velocity is relative to the declared flow axis. Volume fraction, not outlet mass flux.",
                  "Bins assign a full cell volume by centroid along the increasing global coordinate, not mixing-cup sections.",
                  "Gauge pressure [Pa] plus case operating pressure gives absolute pressure. Speed is the norm of U,V,W.",
              ], "limitations":[
                  "The final fan is centred at the area-weighted centroid of a vertex-mean triangle fan. Warped-face centroids may differ from Fluent's internal geometry.",
                  "Local flow opposite the nominal axis can be normal in a curved passage. It does not establish a dead zone.",
                  "A temperature excursion is a diagnostic flag, never a relaxation or override of a G3 decision.",
                  "The file's own cell IDs need not match another case or a partitioned interactive display.",
              ]}
    json.dumps(result, allow_nan=False)
    return result, arrays, geo


def cell_audit(directory: Path) -> dict:
    """Audit min/max, volumetric means and axial direction in a closed CHT archive."""
    return _audited_cells(directory)[0]
