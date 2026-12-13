import json

import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.post.plots import _wall_reference, render
from fluent_cfd.results import digest


def _fields(np, pv):
    fields = {}
    for role, bounds, velocity in (
        ("hot", (0.0, 0.001), [0.05, 0.012, 0.002]),
        ("cold", (0.0012, 0.0022), [-0.04, 0.008, -0.001]),
        ("solid", (0.001, 0.0012), None),
    ):
        grid = pv.RectilinearGrid(
            np.linspace(0, 0.004, 9), np.linspace(0, 0.002, 5), np.linspace(*bounds, 4),
        ).cast_to_unstructured_grid()
        centers = grid.cell_centers().points
        base = {"hot": 313.0, "cold": 294.0, "solid": 303.0}[role]
        grid.cell_data["temperature_k"] = base - 100 * centers[:, 0]
        grid.cell_data["volume_m3"] = 0.004 * 0.002 * (bounds[1] - bounds[0]) / grid.n_cells * np.ones(grid.n_cells)
        if velocity is not None:
            grid.cell_data["velocity_m_s"] = np.tile(velocity, (grid.n_cells, 1))
            grid.cell_data["pressure_pa"] = (0.004 - centers[:, 0]) * 300
        fields[role] = grid
    return fields


def test_creates_reproducible_figures_and_records_3d_integration(tmp_path):
    np = pytest.importorskip("numpy")
    pv = pytest.importorskip("pyvista")
    pytest.importorskip("matplotlib")
    pillow = pytest.importorskip("PIL.Image")
    fields = _fields(np, pv)
    before = {role: set(grid.cell_data) for role, grid in fields.items()}
    case_data = upgrade_v1().model_dump(mode="json")
    case_data["hot"]["axis"] = "+x"
    case_data["cold"]["axis"] = "-x"
    case_data["physics"]["arrangement"] = "counter-current"
    case = CaseConfig.model_validate(case_data, strict=True)
    geometry = {"passed": True, "wall_area_m2": {"hot": 0.000008}}
    metrics = {"hot_t_wall_k": 303.25}
    manifest = render(fields, case, geometry, tmp_path, metrics=metrics)
    assert json.loads((tmp_path / "plots.json").read_text(encoding="utf-8"))["case_sha256"] == case.sha256
    assert set(manifest["figures"]) == {"temperature", "vectors", "streamlines", "profiles"}
    for image in manifest["figures"].values():
        expected = tmp_path / image["file"]
        assert digest(expected) == image["sha256"]
        with pillow.open(expected) as png:
            assert png.format == "PNG" and png.width == 2880
            assert png.info["dpi"][0] == pytest.approx(400, abs=0.002)
            assert png.convert("L").getextrema()[0] < 90

    profiles = manifest["figures"]["profiles"]["domains"]
    assert profiles["hot"]["wall_mean"] == {
        "source_key": "hot_t_wall_k", "temperature_k": 303.25, "wall_area_m2": 0.000008,
    }
    assert profiles["cold"]["wall_mean"] is None
    for role, sign in (("hot", 1), ("cold", -1)):
        samples = profiles[role]["sections"]
        assert len(samples) == 17
        assert (samples[-1]["coordinate_m"] - samples[0]["coordinate_m"]) * sign > 0
        stream = manifest["figures"]["streamlines"][role]
        lines = np.asarray(stream["line_endpoints_m"])
        assert lines.shape == (stream["lines"], 2, 3)
        assert np.all(sign * (lines[:, 1, 0] - lines[:, 0, 0]) > 0)
        assert stream["projection"] == "xz"
        # Positive off-plane y drift demonstrates integration in the volume.
        assert np.any(lines[:, 1, 1] - lines[:, 0, 1] > 0.0001)
        assert set(fields[role].cell_data) == before[role] and not fields[role].point_data

    repeated = render(fields, case, geometry, tmp_path, metrics=metrics)
    assert repeated == manifest


def test_native_wall_marker_requires_consistent_report_evidence():
    assert _wall_reference("cold", {}, {}) is None
    assert _wall_reference("hot", {"hot_t_wall": 303}, {}) == {
        "temperature_k": 303, "source_key": "hot_t_wall",
    }
    with pytest.raises(ValueError, match="Conflicting"):
        _wall_reference("hot", {"hot_t_wall": 303, "hot_t_wall_k": 302}, {})
    with pytest.raises(ValueError, match="Invalid native wall temperature"):
        _wall_reference("cold", {"cold_t_wall": True}, {})
