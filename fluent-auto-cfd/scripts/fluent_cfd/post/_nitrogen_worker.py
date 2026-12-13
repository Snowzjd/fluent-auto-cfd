"""Isolated read-only V221 CFF reduction for both fixed-pressure nitrogen streams."""
from __future__ import annotations

import ctypes as c
import json
from math import fsum
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise SystemExit("The nitrogen reader requires -I -B")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fluent_cfd.physics.material_library import Material, TemperatureTable
from fluent_cfd.post import _hdf_worker as hdf
from fluent_cfd.post._port_temperature_worker import _areas, _moments, _ports


def _limits(material):
    props = (material.density_kg_m3, material.specific_heat_j_kg_k,
             material.thermal_conductivity_w_m_k, material.dynamic_viscosity_pa_s)
    if (material.kind != "fluid" or material.fluent_name != "scn2"
            or not all(isinstance(prop, TemperatureTable) for prop in props)):
        raise ValueError("Expected scn2 with four tabulated properties")
    lo, hi = material.valid_temperature_k or (0., float("inf"))
    low = max(lo, *(p.temperature_k[0] for p in props))
    high = min(hi, *(p.temperature_k[-1] for p in props))
    if not low < high:
        raise ValueError("Empty nitrogen property interval")
    return low, high


def _bounds(t, bounds):
    import numpy as np
    if (t.ndim != 1 or not len(t) or not np.isfinite(t).all()
            or t.min() < bounds[0] or t.max() > bounds[1]):
        raise ValueError("Invalid temperature or outside nitrogen property range")


def _sensible(t, material):
    """Exact piecewise-linear cp integral. No assumption about Fluent's enthalpy datum."""
    import numpy as np
    limits = _limits(material)
    _bounds(t, limits)
    prop = material.specific_heat_j_kg_k
    # Insert the common lower bound when the cp table starts below it.
    knots = np.asarray([limits[0], *(k for k in prop.temperature_k if k > limits[0])])
    cp = np.interp(knots, prop.temperature_k, prop.values)
    cumulative = np.r_[0., np.cumsum(np.diff(knots) * (cp[:-1] + cp[1:]) * .5)]
    i = np.searchsorted(knots, t, side="right") - 1
    return cumulative[i] + (t-knots[i]) * (cp[i] + np.interp(t, knots, cp)) * .5


def _port(areas, m, t, h, q, inlet, material):
    """SV_FLUX is outward, SV_HEAT_FLUX inward. m is already area-integrated."""
    import numpy as np
    if (areas.ndim != 1 or not areas.size or any(v.shape != areas.shape for v in (m, t, h, q))
            or not all(np.isfinite(v).all() for v in (areas, m, t, h, q)) or not np.all(areas > 0)):
        raise ValueError("Invalid nitrogen port fields or area")
    sensible = _sensible(t, material)
    oriented = -m if inlet else m
    fw, rv = oriented > 0, oriented < 0
    forward, reverse = fsum(oriented[fw]), -fsum(oriented[rv])
    if not forward > reverse:
        raise ValueError("Unresolved or reversed net port direction")
    adv, sens = -m*h, -m*sensible
    mass = -fsum(m)
    area = fsum(areas)
    center, std, mad = _moments(t, areas)
    t_fw, std_fw, _ = _moments(t[fw], oriented[fw])
    _, facet_std, _ = _moments(t, np.ones_like(areas))
    offset = h - sensible
    return {
        "area_m2": area, "temperature_area_k": center, "temperature_area_std_k": std,
        "temperature_area_mad_k": mad, "uniformity_area": 1 - .5*mad/center,
        "temperature_facet_std_k": facet_std, "temperature_forward_std_k": std_fw,
        "temperature_min_k": float(t.min()), "temperature_max_k": float(t.max()),
        "forward_faces": int(fw.sum()), "reverse_faces": int(rv.sum()), "zero_flux_faces": int((m == 0).sum()),
        "forward_mass_kg_s": forward, "reverse_mass_kg_s": reverse, "mass_inward_kg_s": mass,
        "reverse_mass_fraction": reverse/(forward+reverse), "reverse_area_fraction": fsum(areas[rv])/area,
        "t_abs_k": float(np.average(t, weights=abs(m))), "t_signed_k": -fsum(m*t)/mass,
        "t_forward_k": t_fw, "t_reverse_k": float(np.average(t[rv], weights=-oriented[rv])) if reverse else None,
        "heat_inward_w": fsum(q), "enthalpy_inward_w": fsum(adv), "sensible_inward_w": fsum(sens),
        "forward_enthalpy_inward_w": fsum(adv[fw]), "reverse_enthalpy_inward_w": fsum(adv[rv]),
        "forward_sensible_inward_w": fsum(sens[fw]), "reverse_sensible_inward_w": fsum(sens[rv]),
        "remainder_w": fsum(q-adv), "zero_flux_remainder_w": fsum(q[m == 0]),
        "enthalpy_datum_min_j_kg": float(offset.min()), "enthalpy_datum_max_j_kg": float(offset.max()),
    }


def _cell_stats(t, gauge, rho, material, operating_pa):
    import numpy as np
    _bounds(t, _limits(material))
    if (gauge.shape != t.shape or rho.shape != t.shape or not np.isfinite(gauge).all()
            or not np.isfinite(rho).all() or rho.min() <= 0 or (operating_pa + gauge.min()) <= 0):
        raise ValueError("Invalid nitrogen pressure or density")
    prop = material.density_kg_m3
    expected = np.interp(t, prop.temperature_k, prop.values)
    rel = abs(rho - expected)/expected
    return {
        "count": len(t), "temperature_min_k": float(t.min()), "temperature_max_k": float(t.max()),
        "pressure_abs_min_pa": operating_pa + float(gauge.min()),
        "pressure_abs_max_pa": operating_pa + float(gauge.max()),
        "pressure_gauge_min_pa": float(gauge.min()), "pressure_gauge_max_pa": float(gauge.max()),
        "density_min_kg_m3": float(rho.min()), "density_max_kg_m3": float(rho.max()),
        "density_max_relative_error": float(rel.max()), "density_mean_relative_error": float(rel.mean()),
    }


def _run(request):
    import numpy as np
    if (not isinstance(request, dict)
            or request.keys() != {"folder", "files", "zones", "cells", "material", "operating_pa"}
            or request["operating_pa"] != 5_000_000):
        raise ValueError("Invalid nitrogen CFF request or pressure")
    material = Material.model_validate(request["material"])
    _limits(material)
    folder, files = hdf._inputs(request)
    reader = hdf._Reader()
    reader.remaining = 20_100_000
    args = [hdf._S, c.c_uint, hdf._I]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        with reader.handle("F", "Fopen", args, os.fsencode(folder / files[0]), 0, 0) as file:
            topology = reader.topology(file)
            ports = _ports(topology, request["zones"])
            cells = reader.topology(file, cells=True)
            inventory = {name: {"id": z["id"], "count": z["maxId"]-z["minId"]+1} for name, z in cells.items()}
            if inventory != request["cells"]:
                raise ValueError("Cell inventory differs from verified mesh")
            arrays, fluid = hdf._connectivity(reader, file, cells, topology)
            areas = _areas(arrays, ports, fluid)
        with reader.handle("F", "Fopen", args, os.fsencode(folder / files[1]), 0, 0) as file:
            fields = {k: reader.field(file, k) for k in ("FLUX", "T", "H", "HEAT_FLUX")}
            state = {k: hdf._join(reader.blocks(file, "results/1/phase-1/cells/SV_"+k, "cell"), len(fluid))
                     for k in ("T", "P", "DENSITY", "H")}
        rows, states = {}, {}
        for name, spec in request["zones"].items():
            zone = topology[name]
            lo, hi = zone["minId"], zone["maxId"]
            q = hdf._slice(fields["HEAT_FLUX"], lo, hi)
            row = {"zone": name, "zone_id": spec["id"], "face_count": len(q),
                   "face_ids": [lo, hi], "heat_inward_w": fsum(q)}
            if name in ports:
                values = [hdf._slice(fields[k], lo, hi) for k in ("FLUX", "T", "H")]
                row.update(_port(areas[name], *values, q, spec["zoneType"] == 10, material))
                # Compare the distinct control-surface and adjacent-cell conventions.
                # Preserve Fluent's observed datum without assigning a reference temperature.
                m, t, h = values
                owner_ids = arrays["c0"][lo-1:hi]
                owner_t = state["T"][owner_ids]
                owner_h = h + (_sensible(owner_t, material) - _sensible(t, material))
                row["owner_reconstructed_enthalpy_inward_w"] = -fsum(m*owner_h)
                row["owner_enthalpy_inward_w"] = -fsum(m*state["H"][owner_ids])
                row["owner_minus_face_enthalpy_inward_w"] = row["owner_enthalpy_inward_w"]-row["enthalpy_inward_w"]
            rows[name] = row
        for name, zone in cells.items():
            sl = slice(zone["minId"]-1, zone["maxId"])
            if fluid[sl].all():
                states[name] = _cell_stats(*(state[k][sl] for k in ("T", "P", "DENSITY")),
                                           material, request["operating_pa"])
                offset = state["H"][sl] - _sensible(state["T"][sl], material)
                if not np.isfinite(offset).all():
                    raise ValueError("Missing or nonfinite nitrogen cell enthalpy")
                states[name].update(enthalpy_datum_min_j_kg=float(offset.min()),
                                    enthalpy_datum_max_j_kg=float(offset.max()))
    hdf._inputs(request)
    return {"backend_sha256": hdf.DLL_SHA256, "files": request["files"], "zones": rows, "cells": states}


if __name__ == "__main__":
    try:
        text = sys.stdin.read(131_073)
        if len(text) > 131_072:
            raise ValueError("Oversized nitrogen worker request")
        print(json.dumps(_run(json.loads(text)), allow_nan=False))
    except (ValueError, ArithmeticError, OSError, KeyError, TypeError, ImportError) as exc:
        print(str(exc)[:400], file=sys.stderr)
        raise SystemExit(1)
