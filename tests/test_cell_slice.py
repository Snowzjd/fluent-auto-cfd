"""Analytic cross-sections from native-shaped CFF arrays, without Fluent or VTK."""

from fractions import Fraction

import pytest

np = pytest.importorskip("numpy")

from fluent_cfd.post.cell_geometry import integrate_cells
from fluent_cfd.post.cell_slice import slice_cells


_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
          (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _mesh(points, shells):
    faces = {}
    for cell, faces_in_cell in enumerate(shells):
        for face in faces_in_cell:
            key = tuple(sorted(face))
            if key in faces:
                faces[key][2] = cell
            else:
                # Stored CFF winding is inward for the first cell.
                faces[key] = [tuple(reversed(face)), cell, -1]
    rings, c0, c1 = zip(*faces.values())
    return {"xyz": np.asarray(points, dtype=float), "c0": np.asarray(c0), "c1": np.asarray(c1),
            "face_sizes": np.asarray([len(face) for face in rings]), "face_nodes": np.concatenate(rings),
            "temperature_k": np.full(len(shells), 300.)}


def _prism(profile):
    count = len(profile)
    points = [(x, y, z) for z in (0, 2) for x, y in profile]
    rings = [tuple(reversed(range(count))), tuple(range(count, 2 * count))]
    for i in range(count):
        j = (i + 1) % count
        rings.append((i, j, j + count, i + count))
    return _mesh(points, [rings])


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_cube_position_is_retained_and_axes_are_in_native_order(axis):
    lengths = np.array([2., 3., 7.])
    origins = np.array([-12., .1, 41.])
    mesh = _mesh(np.asarray(_CORNERS) * lengths + origins, [_FACES])
    for value in mesh.values():
        value.setflags(write=False)
    position = origins[axis] + .237 * lengths[axis]
    result = slice_cells(mesh, axis=axis, position_m=position)
    plane_axes = tuple(i for i in range(3) if i != axis)
    assert result["axis"] == axis and result["position_m"] is position
    assert result["plane_axes"] == plane_axes
    assert result["cell_indices"].tolist() == [0]
    assert result["areas_m2"] == pytest.approx([lengths[list(plane_axes)].prod()])
    ring, = result["polygons"]
    assert ring.shape == (4, 2)
    np.testing.assert_allclose(np.ptp(ring, axis=0), lengths[list(plane_axes)])
    np.testing.assert_allclose(ring.min(axis=0), origins[list(plane_axes)])
    assert np.linalg.det(np.stack([ring[1] - ring[0], ring[2] - ring[1]])) > 0


def test_shared_warped_face_has_identical_vertices_and_conserves_area():
    points = list(_CORNERS) + [(2, 0, 0), (2, 1, 0), (2, 0, 1), (2, 1, 1)]
    points[6] = (1.2, 1, 1)
    mapped = np.array([1, 8, 9, 2, 5, 10, 11, 6])
    mesh = _mesh(points, [_FACES, [tuple(mapped[list(face)]) for face in _FACES]])
    integrate_cells(mesh)

    result = slice_cells(mesh, axis=2, position_m=.31)

    assert result["cell_indices"].tolist() == [0, 1]
    assert result["areas_m2"].sum() == pytest.approx(2, abs=1e-14)
    left, right = (set(map(tuple, ring)) for ring in result["polygons"])
    common = left & right
    assert len(common) >= 3
    assert np.ptp([p[0] for p in common]) > .01  # One corner bends the triangulated shared face.
    assert {min(p[1] for p in common), max(p[1] for p in common)} == {0., 1.}


def test_concave_footprint_is_not_filled_by_convex_hull():
    mesh = _prism([(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)])
    integrate_cells(mesh)
    result = slice_cells(mesh, axis=2, position_m=.63)
    assert result["polygons"][0].shape == (6, 2)
    assert (1., 1.) in map(tuple, result["polygons"][0])
    assert result["areas_m2"] == pytest.approx([7.])


def test_concave_face_pairs_true_boundary_crossings_and_keeps_disjoint_rings():
    mesh = _prism([(0, 0), (6, 0), (6, 5), (5, 5), (5, 1), (1, 1), (1, 5), (0, 5)])
    integrate_cells(mesh)
    result = slice_cells(mesh, axis=1, position_m=3.17)
    assert result["plane_axes"] == (0, 2)
    assert result["cell_indices"].tolist() == [0, 0]
    assert result["areas_m2"] == pytest.approx([2., 2.])
    assert {float(ring[:, 0].min()) for ring in result["polygons"]} == {0., 5.}


def test_exit_the_mesh_gives_empty_arrays_without_moving_plane():
    mesh = _mesh(_CORNERS, [_FACES])
    result = slice_cells(mesh, axis=0, position_m=Fraction(2, 1))
    assert result["position_m"] == Fraction(2, 1)
    assert result["polygons"] == []
    assert result["cell_indices"].shape == result["areas_m2"].shape == (0,)


@pytest.mark.parametrize(("axis", "value", "message"), [
    (True, .3, "axis"), (3, .3, "axis"), (0, True, "finite numeric"), (0, "0.3", "finite numeric"),
    (0, float("inf"), "finite"), (0, float("nan"), "finite"), (2, 10**500, "finite"),
    (1, 0., "mesh vertex"), (2, 1 - 1e-15, "mesh vertex"), (2, .5, "face center"),
])
def test_invalid_plane_geometry_is_rejected(axis, value, message):
    with pytest.raises(ValueError, match=message):
        slice_cells(_mesh(_CORNERS, [_FACES]), axis=axis, position_m=value)


def test_open_contour_fails_loudly():
    with pytest.raises(ValueError, match="Open or branching"):
        slice_cells(_mesh(_CORNERS, [_FACES[:-1]]), axis=2, position_m=.3)


def test_nested_raw_contours_cannot_be_rendered_as_two_filled_polygons():
    outer = [(0, 0), (4, 0), (4, 4), (0, 4)]
    inner = [(1, 1), (3, 1), (3, 3), (1, 3)]
    points = [(x, y, z) for z in (0, 1) for x, y in outer + inner]
    rings = []
    for i in range(4):
        j = (i + 1) % 4
        rings.extend(((i, j, j+8, i+8), (i+4, i+12, j+12, j+4),
                      (i, i+4, j+4, j), (i+8, j+8, j+12, i+12)))
    with pytest.raises(ValueError, match="nested contours"):
        slice_cells(_mesh(points, [rings]), axis=2, position_m=.3)


def test_large_coordinate_offset_does_not_erase_section_area():
    shift = np.array([2.0**42, -2.0**39, 2.0**40])
    mesh = _mesh(np.asarray(_CORNERS) + shift, [_FACES])
    result = slice_cells(mesh, axis=0, position_m=shift[0] + .31)
    assert result["areas_m2"] == pytest.approx([1.])
    np.testing.assert_allclose(np.ptp(result["polygons"][0] - shift[1:], axis=0), [1., 1.])


def test_self_intersecting_planar_face_is_not_an_odd_even_surface():
    mesh = _prism([(0, 0), (4, 0), (0, 4), (3, 2)])
    with pytest.raises(ValueError, match="Self-intersecting CFF face"):
        slice_cells(mesh, axis=1, position_m=1.5)
