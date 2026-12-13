"""Reproducible planar sampling of cell-centered Fluent fluid fields."""

from __future__ import annotations

from math import isfinite, nextafter

from .field_reader import _dependencies, _finite_array


_AXES = {
    f"{sign}{axis}": (index, direction)
    for index, axis in enumerate("xyz")
    for sign, direction in (("+", 1.0), ("-", -1.0))
}


def _number(value, field):
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _field_arrays(np, grid):
    count = grid.n_cells
    attrs = grid.cell_data
    return (
        _finite_array(np, attrs.get("temperature_k"), (count,), "temperature_k", positive=True),
        _finite_array(np, attrs.get("pressure_pa"), (count,), "pressure_pa"),
        _finite_array(np, attrs.get("velocity_m_s"), (count, 3), "velocity_m_s"),
    )


def _sample(np, grid, component, sign, vertex_coordinates, coordinate, density):
    lower, upper = grid.bounds[2 * component:2 * component + 2]
    if not lower <= coordinate <= upper or lower == upper:
        raise ValueError("Section coordinate lies outside the fluid grid")

    # A nominal cut can be a few ULPs away from an actual layer. VTK's CFF
    # point coordinates are often float32, even in a double precision solve.
    # Snap only to a unique coplanar layer, never to an arbitrary nearby point.
    plane = coordinate
    tolerance = 4 * abs(float(np.spacing(np.float32(coordinate))))
    nearby = vertex_coordinates[np.abs(vertex_coordinates - coordinate) <= tolerance]
    if len(nearby) >= 3 and np.all(nearby == nearby[0]):
        plane = float(nearby[0])
    sampled_coordinate = plane
    if plane == lower:
        sampled_coordinate = nextafter(plane, upper)
    elif plane == upper:
        sampled_coordinate = nextafter(plane, lower)
    elif np.any(vertex_coordinates == plane):
        # At an internal layer, take the limit in the specified flow
        # direction. This avoids counting both owner faces at a coplanar cut.
        sampled_coordinate = nextafter(plane, upper if sign > 0 else lower)
    normal, origin = [0.0] * 3, list(grid.center)
    normal[component] = sign
    origin[component] = sampled_coordinate
    surface = grid.slice(normal=normal, origin=origin, generate_triangles=True)
    if not surface.n_cells:
        raise ValueError("Section has no intersection with the fluid grid")
    surface = surface.compute_cell_sizes(length=False, area=True, volume=False)
    areas = _finite_array(np, surface.cell_data.get("Area"), (surface.n_cells,), "section cell area")
    if np.any(areas < 0):
        raise ValueError("Section contains a negative cell area")
    areas = areas.astype(np.float64, copy=False)
    area = float(np.sum(areas))
    if not isfinite(area) or area <= 0:
        raise ValueError("Section has no finite positive fluid area")

    temperature, pressure, velocity = _field_arrays(np, surface)
    area_weights = areas / area
    area_temperature = float(np.dot(area_weights, temperature))
    area_pressure = float(np.dot(area_weights, pressure))
    deviation = temperature - area_temperature
    temperature_std = float(np.sqrt(np.dot(area_weights, deviation**2)))
    uniformity = 1.0 - 0.5 * float(np.dot(area_weights, np.abs(deviation) / area_temperature))

    normal_velocity = sign * velocity[:, component]
    forward = np.maximum(normal_velocity, 0.0) * areas
    reverse = np.maximum(-normal_velocity, 0.0) * areas
    forward_volume_rate = float(np.sum(forward))
    reverse_volume_rate = float(np.sum(reverse))
    if not isfinite(forward_volume_rate) or not isfinite(reverse_volume_rate):
        raise ValueError("Section volume rates are nonfinite")
    if forward_volume_rate <= 0:
        raise ValueError("Section has no positive mass flow in the requested direction")
    if density is None:
        rho = _finite_array(np, surface.cell_data.get("density_kg_m3"), (surface.n_cells,),
                            "section native cell density", positive=True)
        forward_mass = forward * rho
        forward_mass_rate = float(np.sum(forward_mass))
        reverse_mass_rate = float(np.sum(reverse * rho))
        forward_weight = forward_mass / forward_mass_rate if forward_mass_rate > 0 else None
        forward_flux, reverse_flux = forward_mass_rate, reverse_mass_rate
    else:
        forward_mass_rate = density * forward_volume_rate
        reverse_mass_rate = density * reverse_volume_rate
        forward_weight = forward / forward_volume_rate
        forward_flux, reverse_flux = forward_volume_rate, reverse_volume_rate
    if not isfinite(forward_mass_rate) or not isfinite(reverse_mass_rate) or forward_mass_rate <= 0:
        raise ValueError("Section has no representable positive mass flow")
    flux_scale = max(forward_flux, reverse_flux)
    backflow_fraction = (reverse_flux / flux_scale) / (forward_flux / flux_scale + reverse_flux / flux_scale)
    result = {
        "coordinate_m": coordinate,
        "nominal_layer_m": plane,
        "sample_coordinate_m": sampled_coordinate,
        "area_m2": area,
        "t_area_k": area_temperature,
        "p_area_pa": area_pressure,
        "mass_flow_kg_s": forward_mass_rate - reverse_mass_rate,
        "forward_mass_flow_kg_s": forward_mass_rate,
        "reverse_mass_flow_kg_s": reverse_mass_rate,
        "t_mass_forward_k": float(np.dot(forward_weight, temperature)),
        "backflow_fraction": backflow_fraction,
        "t_std_k": temperature_std,
        "temperature_uniformity": uniformity,
    }
    if density is None:
        result["density_area_kg_m3"] = float(np.dot(area_weights, rho))
        result["mass_flux_kg_m2_s"] = result["mass_flow_kg_s"] / area
    if not all(isfinite(value) for value in result.values()):
        raise ValueError("Section produced a nonfinite engineering quantity")
    return result


def section(grid, *, axis: str, coordinate_m: float, density_kg_m3: float) -> dict:
    """Return a single cell-centered plane integral at the requested coordinate."""
    return along_path(grid, axis=axis, coordinates_m=[coordinate_m], density_kg_m3=density_kg_m3)[0]


def along_path(grid, *, axis: str, coordinates_m: list[float], density_kg_m3: float) -> list[dict]:
    """Evaluate transverse sections in the exact order supplied.

    The signed coordinate axis defines the positive normal. A coplanar
    internal layer is sampled from its downstream limit and an external
    bound from inside the domain. Temperature and gauge pressure means use
    triangle area. The forward temperature uses only positive normal mass
    flux, with the supplied constant density. Backflow fraction is reverse
    mass magnitude divided by both magnitudes combined. The area-weighted
    uniformity uses 1 − mean(|T−mean(T)|)/(2×mean(T)) in absolute kelvin.
    """
    return _along_path(grid, axis, coordinates_m, density_kg_m3, cell_density=False)


def along_variable_density_path(grid, *, axis: str, coordinates_m: list[float]) -> list[dict]:
    """Integrate each cut triangle with its owning cell's saved CFF density."""
    return _along_path(grid, axis, coordinates_m, None, cell_density=True)


def _along_path(grid, axis, coordinates_m, density_kg_m3, *, cell_density):
    if not isinstance(axis, str) or axis not in _AXES:
        raise ValueError("axis must be one of +x, -x, +y, -y, +z, -z")
    if not isinstance(coordinates_m, list) or not coordinates_m:
        raise ValueError("coordinates_m must be a nonempty list")
    coordinates = [_number(value, "coordinate_m") for value in coordinates_m]
    density = None
    if not cell_density:
        density = _number(density_kg_m3, "density_kg_m3")
        if density <= 0:
            raise ValueError("density_kg_m3 must be positive")
    np, pv, *_ = _dependencies()
    if not isinstance(grid, pv.UnstructuredGrid) or not grid.n_cells or not grid.n_points:
        raise ValueError("Section requires a nonempty fluid UnstructuredGrid")
    _field_arrays(np, grid)
    if cell_density:
        _finite_array(np, grid.cell_data.get("density_kg_m3"), (grid.n_cells,),
                      "native cell density", positive=True)
    points = _finite_array(np, grid.points, (grid.n_points, 3), "grid coordinates")
    component, sign = _AXES[axis]
    vertex_coordinates = points[:, component].astype(np.float64, copy=False)
    return [
        {"axis": axis, **_sample(np, grid, component, sign, vertex_coordinates, coordinate, density)}
        for coordinate in coordinates
    ]
