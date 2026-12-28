"""Native section colors and streamline topology. No Fluent or private archives."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("matplotlib")

from fluent_cfd.casework import cloud
from fluent_cfd.casework.figure_export import export_options


def box(x0=0.0, x1=1.0, y0=0.0, y1=1.0):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)


def cut(*cells, ids=None, native=None, pairs=None):
    ids = np.arange(len(cells)) if ids is None else np.asarray(ids)
    view = {"polygons": cells, "plane_axes": (0, 1), "cell_indices": ids}
    if native is not None:
        view["native_indices"] = np.asarray(native)
    if pairs is not None:
        view["neighbors"] = np.asarray(pairs, dtype=int).reshape(-1, 2)
    return view


def draw(folder, view, values, *, name="field", vector=None, limits=None):
    return cloud._field(
        folder,
        name,
        "Velocity magnitude",
        "m/s",
        "viridis",
        view,
        values,
        "Native section.",
        vector=vector,
        limits=limits,
    )


@pytest.fixture
def render(monkeypatch):
    rendered = []

    def capture(fig, path):
        rendered.append(fig)
        return path.name

    def take(view, values, **options):
        draw(Path(), view, values, **options)
        return rendered[-1]

    monkeypatch.setattr(cloud, "_save", capture)
    yield take
    for fig in rendered:
        fig.clear()


def words(fig):
    return " ".join(v.get_text() for v in fig.texts)


def lines(fig):
    return fig.axes[0].collections[1].get_segments()


def test_raster_retains_concavity_noncontiguous_ids_and_full_vector_mask():
    shape = np.array([(0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3)])
    # A solid in the recess and an uncovered opening must remain masked.
    x, y, uv = cloud._raster(
        [shape[::-1], box(1, 2, 1, 2)], [2, 0], (0, 0), (3, 3), np.array([[np.nan, 5], [55, 6], [7, -1]])
    )
    expected = (y[:, None] >= 1) & (x >= 1) & (x < 2)
    np.testing.assert_array_equal(np.ma.getmaskarray(uv[..., 0]), expected)
    np.testing.assert_array_equal(np.ma.getmaskarray(uv[..., 1]), expected)
    assert np.all(uv[..., 0].compressed() == 7)
    assert np.all(uv[..., 1].compressed() == -1)


def test_shared_edge_ownership_uses_half_open_intervals_in_both_windings():
    rings = [np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]), np.array([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)])]
    probe = np.array([0.125, 0.25, 0.5, 0.9])
    points, offsets, *_ = cloud._geometry(rings)
    owners = cloud._sample(cloud._edges(points, offsets), probe, probe)
    np.testing.assert_array_equal(owners, (probe[None, :] < probe[:, None]).astype(int))


def test_rejects_ambiguous_overlapping_native_cells():
    with pytest.raises(ValueError, match="Overlapping cells"):
        cloud._raster([box(), box()], [0, 1], (0, 0), (1, 1), np.ones((2, 2)))


def test_contiguous_native_face_connects_independent_of_winding_and_slot_order(render):
    view = cut(box(1, 2)[::-1], box(), ids=[2, 0], native=[67, 901], pairs=[(901, 67)])
    fig = render(view, [1, 66, 2], vector=[[1, 0], [0, 1], [2, 0]])
    trajectories = lines(fig)
    assert trajectories
    for path in trajectories:
        np.testing.assert_allclose(path[[0, -1], 0], fig.axes[0].get_xlim(), atol=1e-11)
        np.testing.assert_allclose(path[:, 1], path[0, 1])
        assert np.all(np.diff(path[:, 0]) > 0)


@pytest.mark.parametrize("mode", ["wall", "sliver", "gap", "duplicate", "opposing", "stagnant", "inactive"])
def test_no_false_streamline_even_for_subgrid_barriers(render, mode):
    delta = 1e-7
    vel = [[1, 0], [1, 0]]
    cells = [box(), box(1, 2)]
    values = [1.0, 1.0]
    native = [8, 9]
    pairs = [(8, 9)]
    if mode == "wall":
        pairs = []  # Geometrically coincident but not a two-sided mesh face.
    if mode == "gap":
        cells[1] = box(1 + delta, 2)
    if mode == "duplicate":
        native = [8, 8]  # disjoint pieces of the same native cell
        pairs = [(8, 8)]
    if mode == "opposing":
        vel[1] = [-1, 0]
    if mode in ("sliver", "stagnant", "inactive"):
        cells = [box(), box(1 + delta, 2), box(1, 1 + delta)]
        native.append(11)
        pairs = [(8, 11), (11, 9)]
        values.append(np.nan if mode == "inactive" else 1.0)
        vel.append([0, 0] if mode == "stagnant" else [np.nan, 1] if mode == "sliver" else [1, 0])
    fig = render(cut(*cells, native=native, pairs=pairs), values, vector=vel)
    centre = fig.axes[0].get_xlim()[1] / 2
    traces = lines(fig)
    assert (
        traces
        and any(p[:, 0].mean() < centre for p in traces)
        and any(p[:, 0].mean() > centre for p in traces)
    )
    assert not any(p[:, 0].min() < centre - 1e-8 and p[:, 0].max() > centre + 1e-8 for p in traces)
    if mode == "opposing":
        assert any(p[0, 0] > p[-1, 0] for p in traces)


def test_concave_rays_stop_at_first_native_boundary(render):
    shape = np.array([(0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3)])
    fig = render(cut(shape), [3.0], vector=[[1, 0]])
    extent = fig.axes[0].get_xlim()[1]
    paths = [p / extent for p in lines(fig)]
    assert any(p[:, 1].mean() < 1 / 3 and np.ptp(p[:, 0]) > 0.99 for p in paths)
    assert all(np.ptp(p[:, 0]) <= 1 / 3 + 1e-10 for p in paths if p[:, 1].mean() > 1 / 3)


def test_no_stagnant_arrows_or_outputs(tmp_path):
    with pytest.raises(ValueError, match="No in-plane flow"):
        draw(tmp_path, cut(box()), [35.0], vector=[[0.0, 0.0]])
    assert not list(tmp_path.iterdir())


def test_projection_respects_the_displayed_direction_and_does_not_change_inputs(render):
    rings = [box(0, 25, 0, 1)]
    vectors = np.array([[10.0, 0.4]])
    values = np.array([111.0])
    for arr in rings + [vectors, values]:
        arr.setflags(write=False)
    fig = render(cut(*rings), values, vector=vectors)
    ax = fig.axes[0]
    for trajectory in lines(fig):
        dx, dy = np.diff(trajectory, axis=0).T
        np.testing.assert_allclose(dx / ax.get_xlim()[1], dy / ax.get_ylim()[1], atol=1e-14)
    assert "Uniform value   111" in words(fig)
    assert "Y magnified" in words(fig)


def test_mixed_sign_scale_preserves_zero_without_clipping_or_recoloring_masked_cells():
    values = np.array([-0.001, 0.0, 1.0, np.nan])
    scale = cloud._scale(values, "coolwarm", None)
    assert scale["limits"] == (-1, 1)
    np.testing.assert_allclose(scale["colors"], [0.4995, 0.5, 1.0, np.nan])
    assert scale["below"] == scale["above"] == 0
    assert scale["masked"] == 1
    assert not np.allclose(scale["cmap"](0.5), scale["cmap"].get_bad())


def test_fixed_limits_clip_colors_but_show_native_extrema_and_counts(render):
    values = np.array([-1.0, 0.25, 12.0, np.nan])
    view = cut(*(box(i, i + 1) for i in range(4)))
    fig = render(view, values, limits=(0, 1))
    text = words(fig)
    assert all(
        msg in text
        for msg in ["Fixed scale", "Min  -1", "Max  12", "1 below scale", "1 above scale", "Gray"]
    )
    colors = fig.axes[0].collections[0].get_array()
    np.testing.assert_allclose(colors.filled(np.nan), [0, 0.25, 1, np.nan])
    np.testing.assert_allclose(values, [-1, 0.25, 12, np.nan])
    assert fig.axes[1].get_xticks()[[0, -1]].tolist() == [0, 1]


def test_vof_uses_physical_limits_by_default(render):
    fig = render(cut(box(), box(1, 2)), [0.001, 0.005], name="vapor_fraction")
    assert "Fixed scale" in words(fig)
    np.testing.assert_allclose(fig.axes[0].collections[0].get_array(), [0.001, 0.005])


@pytest.mark.parametrize("limits", [(0, 0), (1, -1), (np.nan, 1), (0, np.inf)])
def test_invalid_limits_fail_without_creating_a_file(tmp_path, limits):
    with pytest.raises(ValueError, match="Color limits"):
        draw(tmp_path, cut(box()), [1.0], limits=limits)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("delta", [0.0, 1e-12])
def test_uniform_or_roundoff_fields_have_no_fabricated_colorbar(render, delta):
    fig = render(cut(box(), box(1, 2)), [370.0, 370.0 + delta])
    text = words(fig)
    assert ("roundoff" if delta else "Uniform") in text
    assert "Min" not in text and "Max" not in text
    np.testing.assert_allclose(fig.axes[0].collections[0].get_array(), [0.5, 0.5])
    assert not fig.axes[1].axison


def test_finite_extreme_range_and_close_shifted_ticks():
    with np.errstate(over="raise", invalid="raise"):
        scale = cloud._scale(np.array([-1e308, 0.0, 1e308]), "viridis", None)
        np.testing.assert_allclose(scale["colors"], [0, 0.5, 1])
        positions, labels, description = cloud._ticks(500.0, 500.0 + 1e-9, "Native scale", 7)
    assert len(set(labels)) == len(positions)
    assert "Δ from 500" in description


def test_unique_thin_extrema_are_located_without_inflating_their_area(render):
    tiny = 1e-5
    cells = [box(0, 1, 0, tiny), box(0, 1, tiny, 1 - tiny), box(0, 1, 1 - tiny, 1)]
    fig = render(cut(*cells, native=[99, 4, 600]), [-10.0, 1.0, 10.0])
    text = words(fig)
    assert "cell 100" in text and "cell 601" in text
    ax = fig.axes[0]
    assert len(ax.lines) == 4 and all(line.get_markerfacecolor() == "none" for line in ax.lines)
    height = np.ptp(ax.collections[0].get_paths()[0].vertices[:, 1])
    assert height == pytest.approx(tiny * ax.get_ylim()[1])
    other = render(cut(*cells), [0.0, 0.0, 1.0])
    assert "cell 1" not in words(other) and "cell 3" in words(other)


def test_vertical_elongation_and_large_coordinate_offsets_are_explicit(render):
    view = cut(box(2e4, 2e4 + 1e-6, -0.1, 0.1))
    view["plane_axes"] = (1, 2)
    fig = render(view, [1.0])
    assert "Y magnified" in words(fig) and "Y₀ = 20000 m" in words(fig)
    assert fig.axes[0].get_xlabel().startswith("ΔY")
    assert fig.axes[0].get_ylabel().startswith("Z")
    readings = [label.get_text() for label in fig.axes[0].get_xticklabels()]
    assert len(readings) == len(set(readings)) >= 3


@pytest.mark.parametrize(
    "values,view,error",
    [
        ([1.0], cut(), "did not intersect"),
        ([1.0], cut(box(0, 0)), "Degenerate"),
        ([np.nan], cut(box()), "No active cells"),
        ([1.0], cut(box(), ids=[-1]), "cell indices"),
        ([1.0], cut(box(), ids=[1]), "cell values"),
        ([1.0], cut(box(), native=[-10]), "native section"),
    ],
)
def test_bad_data_never_writes_a_picture(tmp_path, values, view, error):
    with pytest.raises(ValueError, match=error):
        draw(tmp_path, view, values)
    assert not list(tmp_path.iterdir())


def test_sparse_64bit_native_neighbors_do_not_alias_or_truncate(render):
    ids = np.array([2**56, 2**56 + 1, 2**56 + 2], dtype=np.int64)
    view = cut(box(), box(1, 2), box(2, 3), native=ids, pairs=[(ids[0], ids[1])])
    fig = render(view, [1, 1, 1], vector=[[1, 0]] * 3)
    width = fig.axes[0].get_xlim()[1]
    pathset = lines(fig)
    assert any(np.ptp(p[:, 0]) > 0.66 * width for p in pathset)
    assert all(np.ptp(p[:, 0]) < 0.67 * width for p in pathset)


def test_skinny_channel_still_seeds_interior_when_all_regular_samples_miss(render):
    channel = cut(box(0, 10, 0, 0.427), box(0, 10, 0.427, 0.428), box(0, 10, 0.428, 1))
    fig = render(channel, [np.nan, 1.0, np.nan], vector=[[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    height = fig.axes[0].get_ylim()[1]
    traces = lines(fig)
    assert traces and all(np.all((p[:, 1] / height > 0.427) & (p[:, 1] / height < 0.428)) for p in traces)


def test_clipping_perimeter_has_correct_hole_orientation_and_scales_with_boundary():
    rings = []
    pairs = []
    n = 9
    for j in range(n):
        for i in range(n):
            cell = len(rings)
            ring = box(i, i + 1, j, j + 1)
            rings.append(ring[::-1] if (i + j) % 2 else ring)
            if i:
                pairs.append((cell - 1, cell))
            if j:
                pairs.append((cell - n, cell))
    pts, offsets, *_ = cloud._geometry(rings)
    edges = cloud._edges(pts, offsets)
    winding = cloud._winding(edges, offsets)
    active = np.ones(len(rings), dtype=bool)
    active[len(rings) // 2] = False
    links = cloud._links(edges, np.arange(len(rings)), pairs, winding)
    outline = cloud._outline(edges, winding, links, active)
    assert outline is not None and len(outline.vertices) == 4 * n + 4 + 2
    areas = []
    for path in outline.to_polygons():
        x, y = path.T
        areas.append(0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1)))
    assert sorted(areas) == pytest.approx([-1, n * n])


def test_mixed_faces_and_topologically_unproven_contacts(render):
    left = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    view = cut(left, box(1, 2))  # no native adjacency supplied
    fig = render(view, [1.0, 2.0], vector=[[1.0, 0.0], [1.0, 0.0]])
    mid = fig.axes[0].get_xlim()[1] / 2
    assert all(p[:, 0].min() >= mid - 1e-10 or p[:, 0].max() <= mid + 1e-10 for p in lines(fig))


def test_asymmetric_fixed_diverging_scale_keeps_neutral_at_zero():
    scale = cloud._scale(np.array([-2.0, 0.0, 18.0]), "coolwarm", (-2.0, 18.0))
    np.testing.assert_allclose(scale["colors"], [0.0, 0.1, 1.0])
    rgb = np.array(scale["cmap"](0.1))[:3]
    assert np.ptp(rgb) < 0.03 and rgb.min() > 0.9


def test_close_values_do_not_emit_unlabeled_position_marks(render):
    fig = render(cut(box(0, 1e-5), box(1e-5, 1)), [380.0, 380.0 + 1e-7])
    assert "Span" in words(fig) and not fig.axes[0].lines


def test_small_signal_on_fixed_scale_preserves_physical_limits_and_flags_low_contrast(render):
    fig = render(cut(box(), box(1, 2)), [0.00975, 0.01025], limits=(0, 1))
    assert "Data spans 0.05% of the color scale" in words(fig)
    positions, labels, _ = cloud._ticks(1e-17, 1.0, "Fixed scale", 7)
    assert positions[0] == 0 and float(labels[0]) == 1e-17


def test_native_save_is_stable_and_exportable(tmp_path):
    view = cut(box(), box(1, 2), pairs=[(1, 0)])
    with export_options(dpi=112, formats=("svg", "pdf")):
        for sub in ("a", "b"):
            root = tmp_path / sub
            root.mkdir()
            assert draw(root, view, [0.02, 0.03], vector=[[1, 0], [2, 0]]) == "field.png"
    for suffix in ("svg", "png", "pdf"):
        name = "field." + suffix
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    root = tmp_path / "a"
    assert (root / "field.png").read_bytes().startswith(b"\x89PNG")
    assert (root / "field.pdf").read_bytes().startswith(b"%PDF")
    assert ET.parse(root / "field.svg").getroot().tag.endswith("svg")
