"""Headless PNG plots using native-cell values. Never interpolate through solid regions."""

from __future__ import annotations

import numpy as np

from ..post.cell_slice import slice_cells
from . import fields
from .cloud import _field as _field
from .cloud import _raster as _raster
from .figure_export import ExportError
from .section import neighbors, planar_polygons
from .trends import _line_plot as _line_plot
from .trends import series as series


def spatial(root, case, info, values, axis, fraction):
    arrays = fields.geometry(case, info)
    if info["dimension"] == 2:
        cut = planar_polygons(arrays)
        note = "Native planar cells. No nodal averaging."
    else:
        if axis == "auto":
            short, middle, long = map(int, np.argsort(np.ptp(arrays["xyz"], axis=0)))
            candidates = [middle, short, long]
        else:
            candidates = ["xyz".index(axis)]
        for ix in candidates:
            coords = arrays["xyz"][:, ix]
            pos = float(coords.min() + fraction * np.ptp(coords))
            try:
                cut = slice_cells(arrays, axis=ix, position_m=pos, allow_planar_center=True)
            except ValueError as exc:
                if "numerical tolerance" not in str(exc) or ix == candidates[-1]:
                    raise
                continue
            if arrays["fluid"][cut["cell_indices"]].any() or ix == candidates[-1]:
                break
        note = f"Native cell sections at {'xyz'[ix]} = {pos:.8g} m. No nodal averaging."
    items = [
        ("pressure_pa", "Static gauge pressure", "Pa", "viridis"),
        ("temperature_k", "Static temperature", "K", "inferno"),
        ("liquid_temperature_k", "Liquid temperature", "K", "inferno"),
        ("vapor_temperature_k", "Vapor temperature", "K", "magma"),
        ("speed_m_s", "Velocity magnitude", "m/s", "viridis"),
        ("speed_liquid_m_s", "Liquid velocity magnitude", "m/s", "viridis"),
        ("speed_vapor_m_s", "Vapor velocity magnitude", "m/s", "viridis"),
        ("vapor_fraction", "Vapor volume fraction", "Fraction", "cividis"),
    ]
    paths = []
    notes = []
    for k, title, unit, cmap in items:
        if k in values:
            try:
                paths.append(_field(root, k, title, unit, cmap, cut, values[k], note))
            except ExportError:
                raise
            except ValueError as exc:
                notes.append(f"{k}: {exc}")
    cut["neighbors"] = neighbors(arrays, cut)
    for suffix in ("", "_liquid", "_vapor"):
        key = "speed" + suffix + "_m_s"
        if key not in values:
            continue
        vector = np.column_stack([values["v" + "xyz"[i] + suffix + "_m_s"] for i in cut["plane_axes"]])
        try:
            paths.append(
                _field(
                    root,
                    "streamlines" + suffix,
                    "Projected streamlines" + suffix.replace("_", ", "),
                    "Total speed [m/s]",
                    "viridis",
                    cut,
                    values[key],
                    note + "  In-plane velocity, seeded on a masked grid.",
                    vector=vector,
                )
            )
        except ExportError:
            raise
        except ValueError as exc:
            notes.append(f"streamlines{suffix}: {exc}")
    return paths, notes
