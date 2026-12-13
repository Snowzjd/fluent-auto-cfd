"""Headless engineering figures from read-only Fluent CFF field grids."""

from __future__ import annotations

import json
from math import isfinite, nextafter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config.models import CaseConfig, SIDES
from ..results import digest
from .field_reader import _dependencies, field_summary
from .sampling import along_path


_SIDES = {"hot": ("#a6402b", "o"), "cold": ("#245484", "s")}
_ROLES = (*SIDES, "solid")
_DPI = 400
_GRID_FRACTIONS = (0.05, 0.95)
_FILES = {
    "temperature": "temperature.png", "vectors": "velocity_vectors.png",
    "streamlines": "streamlines.png", "profiles": "axial_profiles.png",
}


def _plotting():
    try:
        import matplotlib as mpl
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import LineCollection, PolyCollection
        from matplotlib.figure import Figure
    except (ImportError, OSError) as exc:
        raise RuntimeError("Plotting requires optional Matplotlib with the Agg backend") from exc
    return mpl, Figure, FigureCanvasAgg, LineCollection, PolyCollection


def _axis(axis):
    return "xyz".index(axis[1]), 1 if axis[0] == "+" else -1


def _plane(np, grid, normal, coordinate):
    low, high = grid.bounds[2 * normal:2 * normal + 2]
    if not low < coordinate < high:
        raise ValueError("Plot plane must be inside the fluid or solid grid bounds")
    point = list(grid.center)
    direction = [0] * 3
    direction[normal] = 1
    if np.any(np.asarray(grid.points[:, normal], dtype=float) == coordinate):
        coordinate = nextafter(coordinate, high)
    point[normal] = coordinate
    cut = grid.slice(normal=direction, origin=point, generate_triangles=True)
    if not cut.n_cells or not cut.is_all_triangles:
        raise ValueError(f"Missing triangular cut at {'xyz'[normal]}={coordinate:g} m")
    return cut, coordinate


def _layout(grids, flow_axis):
    candidates = []
    for axis in range(3):
        if axis == flow_axis:
            continue
        low = max(grid.bounds[2 * axis] for grid in grids)
        high = min(grid.bounds[2 * axis + 1] for grid in grids)
        width = max(grid.bounds[2 * axis + 1] for grid in grids) - min(grid.bounds[2 * axis] for grid in grids)
        if low < high and width > 0:
            candidates.append(((high - low) / width, axis == 1, axis, (low + high) / 2))
    if not candidates:
        return None
    _, _, normal, coordinate = max(candidates)
    transverse = next(axis for axis in range(3) if axis not in (normal, flow_axis))
    return normal, coordinate, (flow_axis, transverse)


def _spread(np, points, limit, *, initial=None):
    if not len(points):
        raise ValueError("No eligible points for vector glyphs or streamline seeds")
    spans = np.ptp(points, axis=0)
    normalized = (points - points.min(axis=0)) / np.where(spans > 0, spans, 1.0)
    index = initial if initial is not None else int(np.argmin(np.sum((normalized - normalized.mean(axis=0)) ** 2, axis=1)))
    selected = []
    distance = np.full(len(points), np.inf)
    for _ in range(min(limit, len(points))):
        selected.append(index)
        distance = np.minimum(distance, np.sum((normalized - normalized[index]) ** 2, axis=1))
        index = int(np.argmax(distance))
        if distance[index] <= 0:
            break
    return selected


def _color_limits(values):
    low, high = min(float(value.min()) for value in values), max(float(value.max()) for value in values)
    if low == high:
        pad = max(abs(low) * 1e-6, 1e-10)
        return low - pad, high + pad
    return low, high


def _physical_axes(ax, projection, grids):
    for dimension, axis in enumerate(projection):
        low = min(grid.bounds[2 * axis] for grid in grids) * 1000
        high = max(grid.bounds[2 * axis + 1] for grid in grids) * 1000
        padding = (high - low) * 0.035
        if dimension == 0:
            ax.set(xlabel=f"{'xyz'[axis]} (mm)", xlim=(low - padding, high + padding))
        else:
            ax.set(ylabel=f"{'xyz'[axis]} (mm)", ylim=(low - padding, high + padding))


def _figure(figure_type, canvas_type, *, height=3.65):
    fig = figure_type(figsize=(7.20, height), layout="constrained", facecolor="white")
    canvas_type(fig)
    return fig


def _temperature(np, plotting, fields, case):
    mpl, figure_type, canvas_type, _, poly_type = plotting
    flow_axis, _ = _axis(case.hot.axis)
    common = _layout([fields[role] for role in _ROLES], flow_axis)
    groups = [(_ROLES, common)] if common else [
        ([role], _layout([fields[role]], _axis(getattr(case, role, case.hot).axis)[0])) for role in _ROLES
    ]
    fig = _figure(figure_type, canvas_type)
    axes = fig.subplots(1, len(groups), squeeze=False)[0]
    cuts, metadata = [], []
    for ax, (roles, view) in zip(axes, groups):
        if view is None:
            raise ValueError("No longitudinal temperature cut can be defined")
        normal, coordinate, projection = view
        _physical_axes(ax, projection, [fields[role] for role in roles])
        title = f"{'xyz'[normal]} = {coordinate * 1000:.4g} mm"
        if len(roles) == 1:
            title = f"{roles[0].title()} | {title}"
        ax.set_title(title)
        for role in roles:
            cut, sampled = _plane(np, fields[role], normal, coordinate)
            triangles = cut.faces.reshape((-1, 4))[:, 1:]
            values = np.asarray(cut.cell_data["temperature_k"])
            surface = poly_type(
                cut.points[triangles][:, :, projection] * 1000,
                edgecolors="none", antialiaseds=False, cmap="inferno",
            )
            surface.set_array(values)
            ax.add_collection(surface)
            cuts.append(surface)
            metadata.append({
                "domain": role, "normal_axis": "xyz"[normal], "coordinate_m": sampled,
                "projection": "".join("xyz"[axis] for axis in projection), "triangles": len(triangles),
            })
    bounds = _color_limits([surface.get_array() for surface in cuts])
    for surface in cuts:
        surface.set_norm(mpl.colors.Normalize(*bounds))
    fig.colorbar(cuts[0], ax=list(axes), label="Static temperature (K)")
    fig.suptitle("Cell-centered temperature")
    return fig, {"planes": metadata, "color_range_k": bounds}


def _velocity_panels(np, plotting, fields, case, *, curves, streamwise_glyph_scale=False):
    mpl, figure_type, canvas_type, line_type, _ = plotting
    fig = _figure(figure_type, canvas_type, height=3.5)
    axes = fig.subplots(1, 2)
    panels = []
    for ax, side in zip(axes, SIDES):
        grid = fields[side]
        axis = getattr(case, side).axis
        flow_axis, sign = _axis(axis)
        view = _layout([grid], flow_axis)
        if view is None:
            raise ValueError(f"No longitudinal velocity view for {side}")
        normal, coordinate, projection = view
        _physical_axes(ax, projection, [grid])
        ax.set_title(f"{side.title()} fluid | flow {axis}")
        metadata = {"axis": axis, "projection": "".join("xyz"[item] for item in projection)}
        if curves:
            panel = _trace(np, grid, flow_axis, sign, projection)
        else:
            cut, sampled = _plane(np, grid, normal, coordinate)
            centers = np.asarray(cut.cell_centers().points)
            indices = _spread(np, centers, 48)
            velocity = np.asarray(cut.cell_data["velocity_m_s"])[indices]
            panel = {"points": centers[indices][:, projection] * 1000, "vectors": velocity[:, projection],
                     "speed": np.linalg.norm(velocity, axis=1), "metadata": {
                         "normal_axis": "xyz"[normal], "coordinate_m": sampled,
                         "sites_m": centers[indices].tolist(),
                     }}
        panel["metadata"].update(metadata)
        panels.append(panel)
    speeds = [panel["speed"] for panel in panels]
    bounds = _color_limits(speeds)
    norm = mpl.colors.Normalize(*bounds)
    # Crop the pale yellow end so fast paths stay visible on the white canvas.
    speed_map = mpl.colors.ListedColormap(mpl.colormaps["viridis"](np.linspace(.03, .78, 256)))
    speed_max = max(float(np.max(speed)) for speed in speeds)
    if not isfinite(speed_max) or speed_max <= 0:
        raise ValueError("No positive velocity is available to plot")
    if streamwise_glyph_scale:
        # The PCHE spans one millimetre across the flow and 30 along it.
        # Scale arrows from the streamwise extent so direction is readable.
        glyph_mm_per_m_s = min(ax.get_xlim()[1] - ax.get_xlim()[0] for ax in axes) * 0.055 / speed_max
    else:
        glyph_mm_per_m_s = min(
            min(ax.get_xlim()[1] - ax.get_xlim()[0], ax.get_ylim()[1] - ax.get_ylim()[0]) for ax in axes
        ) * 0.16 / speed_max
    for ax, panel in zip(axes, panels):
        if curves:
            collection = line_type(panel["segments"], cmap=speed_map, norm=norm, linewidths=1.05)
            collection.set_array(panel["speed"])
            ax.add_collection(collection)
            for start, stop in panel["arrows"]:
                ax.annotate("", xy=stop, xytext=start, arrowprops={
                    "arrowstyle": "-|>", "color": "#343a40", "lw": 0.55, "mutation_scale": 7,
                })
        else:
            points = panel["points"]
            vectors = glyph_mm_per_m_s * panel["vectors"]
            quiver = ax.quiver(*points.T, *vectors.T, panel["speed"], angles="xy", scale_units="xy", scale=1,
                               cmap=speed_map, norm=norm, width=0.005, headwidth=3.6, headlength=4.5, pivot="middle")
            if streamwise_glyph_scale:
                ax.quiverkey(quiver, .91, .025, glyph_mm_per_m_s * .10, "0.10 m/s", labelpos="W",
                             coordinates="axes", color="#384b55")
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=speed_map), ax=list(axes), label="Speed (m/s)")
    fig.suptitle("3-D streamlines | projected" if curves else "Cell velocity | in-plane vectors")
    result = {side: panel["metadata"] for side, panel in zip(SIDES, panels)}
    result["color_range_m_s"] = bounds
    result["speed_colormap"] = "viridis[0.03:0.78]"
    if not curves:
        result["glyph_mm_per_m_s"] = glyph_mm_per_m_s
        if streamwise_glyph_scale:
            fig.supxlabel("Axes have independent scales. Arrow lengths share the same velocity key.", fontsize=8)
            result["glyph_reference_m_s"] = .10
    return fig, result


def _trace(np, grid, flow_axis, sign, projection):
    _, pv, *_ = _dependencies()
    low, high = grid.bounds[2 * flow_axis:2 * flow_axis + 2]
    seed_cut, sampled = _plane(np, grid, flow_axis, (low if sign > 0 else high) + sign * 0.05 * (high - low))
    centers = np.asarray(seed_cut.cell_centers().points)
    normal_speed = sign * np.asarray(seed_cut.cell_data["velocity_m_s"])[:, flow_axis]
    forward = normal_speed > 0
    candidates = centers[forward]
    if not len(candidates):
        raise ValueError("No positive-flow sites for streamline seeds")
    seeds = candidates[_spread(np, candidates, 12, initial=int(np.argmax(normal_speed[forward])))]
    points_grid = grid.cell_data_to_point_data()
    span = np.asarray(grid.bounds)[1::2] - np.asarray(grid.bounds)[::2]
    max_length = float(np.linalg.norm(span)) * 4
    trajectories = points_grid.streamlines_from_source(
        pv.PolyData(seeds), vectors="velocity_m_s", integrator_type=45, integration_direction="forward",
        max_length=max_length, max_steps=2000, compute_vorticity=False, interpolator_type="cell",
    )
    if not trajectories.n_lines or "velocity_m_s" not in trajectories.point_data:
        raise ValueError("VTK integrated no physical 3-D streamlines from the positive flow seeds")
    positions_m = np.asarray(trajectories.points)
    positions = positions_m[:, projection] * 1000
    speed = np.linalg.norm(np.asarray(trajectories.point_data["velocity_m_s"]), axis=1)
    segments, colors, arrows, endpoints = [], [], [], []
    lines = trajectories.lines
    index = 0
    while index < len(lines):
        size = lines[index]
        ids = lines[index + 1:index + 1 + size]
        index += size + 1
        vertices = positions[ids]
        connected = np.any(np.diff(vertices, axis=0) != 0, axis=1)
        if not np.any(connected):
            continue
        line = np.stack((vertices[:-1], vertices[1:]), axis=1)[connected]
        segments.extend(line)
        colors.extend(((speed[ids][:-1] + speed[ids][1:]) / 2)[connected])
        middle = len(line) // 2
        start, stop = line[middle]
        arrows.append((start + (stop - start) * 0.42, start + (stop - start) * 0.65))
        endpoints.append(positions_m[ids[[0, -1]]].tolist())
    if not segments or not np.all(np.isfinite(segments)) or not np.all(np.isfinite(colors)):
        raise ValueError("No finite projected streamline segments")
    return {
        "segments": segments, "speed": np.asarray(colors), "arrows": arrows,
        "metadata": {"seed_coordinate_m": sampled, "seed_sites_m": seeds.tolist(),
                     "line_endpoints_m": endpoints,
                     "lines": len(arrows), "projected_segments": len(segments),
                     "maximum_length_m": max_length, "total_steps_limit": 2000},
    }


def _wall_reference(side, metrics, geometry):
    record = None
    if metrics is not None:
        for key in (f"{side}_t_wall_k", f"{side}_t_wall"):
            if key in metrics:
                value = metrics[key]
                if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid native wall temperature {key}")
                if record is not None:
                    if value != record["temperature_k"]:
                        raise ValueError(f"Conflicting native wall temperature values for {side}")
                    continue
                record = {"temperature_k": value, "source_key": key}
    if record is not None:
        areas = geometry.get("wall_area_m2", {})
        if not isinstance(areas, dict):
            raise ValueError("Invalid native wall area data")
        area = areas.get(side)
        if area is not None:
            if type(area) not in (int, float) or not isfinite(area) or area <= 0:
                raise ValueError(f"Invalid native wall area for {side}")
            record["wall_area_m2"] = area
    return record


def _profiles(np, plotting, fields, case, geometry, metrics, section_profiles=None):
    _, figure_type, canvas_type, _, _ = plotting
    density = case.materials.fluid.density_kg_m3
    if section_profiles is None and type(density) not in (float, int):
        raise ValueError("Axial section plots require a constant fluid density")
    walls = {side: _wall_reference(side, metrics, geometry) for side in SIDES}
    fig = _figure(figure_type, canvas_type, height=4.05)
    layout = fig.add_gridspec(2, 2, width_ratios=(4.6, 1.3)) if any(walls.values()) else fig.add_gridspec(2, 1)
    temp_ax = fig.add_subplot(layout[0, 0])
    press_ax = fig.add_subplot(layout[1, 0], sharex=temp_ax)
    metadata = {}
    for side in SIDES:
        grid = fields[side]
        axis = getattr(case, side).axis
        component, sign = _axis(axis)
        low, high = grid.bounds[2 * component:2 * component + 2]
        entrance = low if sign > 0 else high
        if section_profiles is None:
            distances = np.linspace(*_GRID_FRACTIONS, 17) * (high - low)
            coordinates = (entrance + sign * distances).tolist()
            sections = along_path(grid, axis=axis, coordinates_m=coordinates, density_kg_m3=density)
        else:
            sections = section_profiles[side]
            distances = np.array([row["distance_from_upstream_bound_m"] for row in sections])
        color, marker = _SIDES[side]
        style = {"color": color, "marker": marker, "ms": 2.8, "lw": 1.15, "label": f"{side.title()} fluid"}
        temp_ax.plot(distances * 1000, [item["t_mass_forward_k"] for item in sections], **style)
        press_ax.plot(distances * 1000, [item["p_area_pa"] for item in sections], **style)
        metadata[side] = {"axis": axis, "distance_from_upstream_bound_m": distances.tolist(), "sections": sections,
                          "wall_mean": walls[side]}
    handles, labels = temp_ax.get_legend_handles_labels()
    press_ax.set(xlabel="Distance from upstream bound (mm)", ylabel="Static gauge pressure (Pa)")
    temp_ax.set(ylabel="Forward mass-weighted T (K)")
    temp_ax.tick_params(labelbottom=False)
    temp_ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, ncol=2)
    if any(walls.values()):
        wall_ax = fig.add_subplot(layout[:, 1])
        wall_ax.set(xlim=(-0.5, 1.5), ylabel="Native wall mean (K)", xticks=[0, 1], xticklabels=["Hot", "Cold"])
        wall_ax.set_title("Fluid-side wall")
        for index, side in enumerate(SIDES):
            record = walls[side]
            if record is not None:
                color, marker = _SIDES[side]
                wall_ax.scatter(index, record["temperature_k"], color=color, marker=marker, s=28)
        low, high = temp_ax.get_ylim()
        all_temperatures = [wall["temperature_k"] for wall in walls.values() if wall]
        pad = max(high - low, max(all_temperatures) - min(all_temperatures)) * 0.04
        wall_ax.set_ylim(min(low, *all_temperatures) - pad, max(high, *all_temperatures) + pad)
    fig.suptitle("Axial profiles")
    density_basis = ({"density_kg_m3": density} if section_profiles is None
                     else {"density_source": "native_cell_sv_density"})
    return fig, {**density_basis, "domains": metadata}


def render(fields: dict, case: CaseConfig, geometry: dict, output_dir: Path, *, metrics: dict | None = None,
           section_profiles: dict | None = None) -> dict:
    """Render engineering PNGs plus a JSON sampling manifest without a GUI."""
    if not isinstance(geometry, dict) or geometry.get("passed", True) is not True:
        raise ValueError("Expected validated geometry metadata")
    if metrics is not None and not isinstance(metrics, dict):
        raise ValueError("Expected flat terminal report metrics")
    np, pv, *_ = _dependencies()
    plotting = _plotting()
    mpl = plotting[0]
    summary = field_summary(fields)
    style = {
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
        "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(style), TemporaryDirectory(prefix=".plots-", dir=output_dir) as temporary:
        staging = Path(temporary)
        figures = {
            "temperature": _temperature(np, plotting, fields, case),
            "vectors": _velocity_panels(np, plotting, fields, case, curves=False,
                                        streamwise_glyph_scale=section_profiles is not None),
            "streamlines": _velocity_panels(np, plotting, fields, case, curves=True),
            "profiles": _profiles(np, plotting, fields, case, geometry, metrics, section_profiles),
        }
        manifest = {
            "case_sha256": case.sha256, "dpi": _DPI, "fields": summary,
            "versions": {"numpy": np.__version__, "pyvista": pv.__version__,
                         "vtk": ".".join(map(str, pv.vtk_version_info)), "matplotlib": mpl.__version__},
            "sampling_definitions": {
                "temperature": "Piecewise constant cell temperature on planar triangles. Axes are scaled independently.",
                "vectors": "Projected cell-centered velocity on a longitudinal plane, with deterministic spatially spread glyphs.",
                "streamlines": "VTK RK45 forward integration in the 3-D field after cell-to-point velocity averaging. "
                               "Positive-flow seeds at 5% of the axial bounds start at the maximum axial-speed site "
                               "and then maximize spatial separation. Lines are then projected.",
                "profiles": "17 transverse sections at 5–95% of the axial grid bounds. Temperature is positive-normal mass "
                            "weighted using constant density. Static gauge pressure is area weighted.",
                "wall_mean": "Native area-weighted fluid-side wall temperature shown as a domain marker. "
                             "No spatial wall distribution is inferred.",
            },
            "figures": {},
        }
        if section_profiles is not None:
            manifest["sampling_definitions"]["vectors"] += (
                " Glyph magnification uses the streamwise span and the 0.10 m/s reference arrow."
            )
            manifest["sampling_definitions"]["profiles"] = (
                "17 transverse sections at 5–95% of the axial grid bounds. Forward temperature is weighted by "
                "positive normal mass flow from each triangle's saved cell density and velocity. Static gauge "
                "pressure is area weighted. The original inlet and outlet mass rates are reported separately."
            )
        for key, (figure, data) in figures.items():
            filename = _FILES[key]
            path = staging / filename
            figure.savefig(path, dpi=_DPI, facecolor="white")
            manifest["figures"][key] = {"file": filename, "sha256": digest(path), **data}
            figure.clear()
        manifest_path = staging / "plots.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for filename in (*_FILES.values(), "plots.json"):
            (staging / filename).replace(output_dir / filename)
    return manifest
