"""Analytic and malformed meshes, independent of optional native readers."""
import pytest

np = pytest.importorskip("numpy")
from fluent_cfd.post import cell_geometry


_CUBE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
         (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
_RINGS = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
          (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def _mesh(points=_CUBE, rings=_RINGS):
    # Fixtures are written with ordinary outward normals. Store them in
    # V221 native order, whose right-hand normal points toward c0.
    return {"xyz": np.array(points, dtype=float), "face_sizes": np.array(list(map(len, rings))),
            "face_nodes": np.concatenate([r[::-1] for r in rings]), "c0": np.zeros(len(rings), dtype=int),
            "c1": np.full(len(rings), -1), "temperature_k": np.full(1, 300.0)}


def test_translated_cube_and_read_only_inputs():
    mesh = _mesh()
    shift = np.array([2.0**42, -2.0**39, 2.0**40])
    mesh["xyz"] += shift
    for a in mesh.values():
        a.setflags(write=False)
    result = cell_geometry.integrate_cells(mesh)
    np.testing.assert_allclose(result["volumes_m3"], [1])
    np.testing.assert_allclose(result["centers_m"] - shift, [[.5, .5, .5]])
    assert result["closure_relative_max"] < 1e-14
    assert result["face_warp_relative_max"] == 0


def test_two_cells_share_one_face_across_blocks(monkeypatch):
    points = _CUBE + [(3, 0, 0), (3, 1, 0), (3, 0, 1), (3, 1, 1)]
    mapping = np.array([1, 8, 9, 2, 5, 10, 11, 6])
    mesh = _mesh(points, _RINGS + [mapping[list(r)] for r in _RINGS[:-1]])
    mesh["c0"][6:] = 1
    mesh["c1"][3] = 1
    mesh["temperature_k"] = np.array([290., 310.])
    monkeypatch.setattr(cell_geometry, "_BLOCK_CORNERS", 24)
    result = cell_geometry.integrate_cells(mesh)
    np.testing.assert_allclose(result["volumes_m3"], [1, 2])
    np.testing.assert_allclose(result["centers_m"], [[.5, .5, .5], [2, .5, .5]])


def test_oblique_tetrahedron():
    mesh = _mesh([(0, 0, 0), (2, 0, 0), (.2, 3, 0), (-.5, .5, 4)],
                 [(0, 1, 3), (0, 2, 1), (0, 3, 2), (1, 2, 3)])
    result = cell_geometry.integrate_cells(mesh)
    np.testing.assert_allclose(result["volumes_m3"], [4])
    np.testing.assert_allclose(result["centers_m"][0], mesh["xyz"].mean(axis=0))
    assert result["face_warp_relative_max"] < 1e-14


def test_two_distinct_boundary_faces_with_coincident_vertices_are_preserved():
    points = _CUBE + [(x + 1, y, z) for x, y, z in _CUBE]
    rings = _RINGS + [tuple(i + 8 for i in r) for r in _RINGS]
    mesh = _mesh(points, rings)
    mesh["c0"][6:] = 1
    mesh["temperature_k"] = np.array([310., 295.])
    result = cell_geometry.integrate_cells(mesh)
    np.testing.assert_allclose(result["volumes_m3"], [1, 1])
    np.testing.assert_allclose(result["centers_m"], [[.5, .5, .5], [1.5, .5, .5]])


def test_flat_tetrahedron_cannot_pass_with_zero_signed_volume():
    mesh = _mesh([(0, 0, 0), (2, 0, 0), (0, 2, 0), (2, 2, 0)],
                 [(0, 1, 3), (0, 2, 1), (0, 3, 2), (1, 2, 3)])
    with pytest.raises(ValueError, match="signed"):
        cell_geometry.integrate_cells(mesh)


def test_concave_prism_signed_fan_cancellation():
    # A 4x4 square with the upper-right 3x3 square removed. The mean of
    # the vertices lies outside the L, so unsigned fan integration fails.
    polygon = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)]
    points = [(x, y, z) for z in (0, 2) for x, y in polygon]
    sides = [(i, (i + 1) % 6, (i + 1) % 6 + 6, i + 6) for i in range(6)]
    mesh = _mesh(points, [range(5, -1, -1), range(6, 12), *sides])
    result = cell_geometry.integrate_cells(mesh)
    np.testing.assert_allclose(result["volumes_m3"], [14])
    np.testing.assert_allclose(result["centers_m"], [[9.5 / 7, 9.5 / 7, 1]])


def test_warped_top_face_has_a_diagnostic_warp_measure():
    mesh = _mesh()
    mesh["xyz"][6, 2] = 2
    result = cell_geometry.integrate_cells(mesh)
    np.testing.assert_allclose(result["volumes_m3"], [1.25])
    assert result["face_warp_relative_max"] > .1
    assert result["closure_relative_max"] < 1e-14


def test_warped_pentagon_volume_from_vertical_columns():
    # The projected footprint is a 2x2 square with a half-unit corner cut.
    # Integrate height over it, independently of signed 3-D tetrahedra.
    roof = np.array([(0, 0, 1), (2, 0, 1), (2, 1, 2), (1, 2, 1), (0, 2, 1)])
    points = np.vstack((roof * [1, 1, 0], roof))
    rings = [range(4, -1, -1), range(5, 10)]
    rings += [(i, (i + 1) % 5, (i + 1) % 5 + 5, i + 5) for i in range(5)]
    result = cell_geometry.integrate_cells(_mesh(points, rings))
    edges = np.roll(roof, -1, axis=0)
    weights = np.sqrt([104, 66, 42, 26, 104])  # Initial triangle areas times 10.
    center = np.average((roof + edges + roof.mean(axis=0)) / 3, weights=weights, axis=0)
    u, v = roof - center, edges - center
    area_xy = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
    expected = np.sum(area_xy * (roof[:, 2] + edges[:, 2] + center[2]) / 3)
    assert result["volumes_m3"][0] == pytest.approx(expected, rel=1e-13)


@pytest.mark.parametrize("rings, message", [
    (_RINGS[:-1], "edges"),
    ([_RINGS[0][::-1], *_RINGS[1:]], "oriented"),
    ([r[::-1] for r in _RINGS], "signed"),
    ([(0, 3, 0, 1), *_RINGS[1:]], "Repeated vertex"),
    (_RINGS * 2, "duplicate"),
])
def test_bad_winding_and_broken_rings(rings, message):
    with pytest.raises(ValueError, match=message):
        cell_geometry.integrate_cells(_mesh(rings=rings))


def test_disconnected_closed_shells_do_not_make_one_cell():
    points = _CUBE + [(x + 5, y, z) for x, y, z in _CUBE]
    rings = _RINGS + [tuple(i + 8 for i in r) for r in _RINGS]
    with pytest.raises(ValueError, match="Euler"):
        cell_geometry.integrate_cells(_mesh(points, rings))


@pytest.mark.parametrize("key,value", [
    ("face_nodes", -1), ("face_nodes", 8), ("face_sizes", 2), ("face_sizes", 5),
    ("c0", -1), ("c1", -2), ("c1", 1), ("c1", 0), ("xyz", np.nan), ("temperature_k", np.inf),
])
def test_invalid_cff_input(key, value):
    mesh = _mesh()
    mesh[key][0] = value
    with pytest.raises(ValueError):
        cell_geometry.integrate_cells(mesh)


def test_degenerate_cube():
    mesh = _mesh()
    mesh["xyz"][:, 2] = 0
    with pytest.raises(ValueError, match="Zero-length"):
        cell_geometry.integrate_cells(mesh)
