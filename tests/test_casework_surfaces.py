"""Synthetic CFF zones: split/nonmonotone records, both owner sides, real signs."""

from __future__ import annotations

import json

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from fluent_cfd.casework import surfaces as s

WALL = "liner-42:shadow"


def put(g, key, values, first=1):
    ds = g.create_dataset(key, data=values)
    ds.attrs["minId"], ds.attrs["maxId"] = first, first + len(values) - 1
    return ds


def vector(g, key, values):
    a = np.asarray(values, dtype=np.float64)
    if len(a) > 2:
        # Lexical order differs from native scalar ID order.
        put(g, key + "/1", a[2:], 3)
        put(g, key + "/7", a[:2])
    else:
        put(g, key + "/1", a)


def pair(tmp_path, *, dim=3, multi=True, axis=False, split=True, swirl=False):
    case, data = tmp_path / "grid.cas.h5", tmp_path / "grid.dat.h5"
    points = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (2, 0), (0, 2)], dtype=float)
    if dim == 3:
        points = np.column_stack([points, np.full(6, 12.0)])
        rings = [[1, 2, 4], [1, 2, 3, 4], [1, 5, 6], [1, 2, 3, 4], [1, 2, 4]]
    else:
        rings = [[1, 2], [1, 2], [1, 5], [4, 3], [1, 4]]
    counts = {"cellCount": 2, "nodeCount": 6, "faceCount": 5, "dimension": dim}
    with h5py.File(case, "w") as h:
        if axis is not None:
            h["settings/Rampant Variables"] = np.array(
                [
                    f"(case-config (rp-axi? . {'#t' if axis else '#f'}) (sg-swirl? . {'#t' if swirl else '#f'}))".encode()
                ]
            )
        m = h.create_group("meshes/1")
        for name, n in counts.items():
            m.attrs[name] = [n]
        put(m, "nodes/coords/2", points[:2])
        put(m, "nodes/coords/3", points[2:], 3)
        put(m, "faces/c0/1", [1, 1])
        put(m, "faces/c0/2", [2, 1, 2], 3)
        put(m, "faces/c1/1", [2])
        parts = [(1, 3), (4, 5)] if split else [(1, 5)]
        for i, (start, end) in enumerate(parts):
            g = m.create_group("faces/nodes/" + str(i + 1))
            g.attrs["minId"], g.attrs["maxId"] = start, end
            selected = rings[start - 1 : end]
            g["nnodes"] = [len(v) for v in selected]
            g["nodes"] = np.concatenate(selected)
        c = m.create_group("cells/zoneTopology")
        c["id"], c["minId"], c["maxId"] = [11], [1], [2]
        c["name"] = np.array([b"bulk;"])
        f = m.create_group("faces/zoneTopology")
        f["id"], f["minId"], f["maxId"] = [5, 9, 6], [1, 5, 2], [1, 5, 4]
        f["name"] = np.array([f"mid;return.9;{WALL};".encode()])
        # A wall-shadow zone reference is NOT a C1 face-to-cell map.
        f["c0"], f["c1"] = [11, 11, 11], [11, 0, 11]
    with h5py.File(data, "w") as h:
        phase = h.create_group("results/1/phase-1")
        phase.attrs["phaseId"] = [1]
        f, c = phase.create_group("faces"), phase.create_group("cells")
        vector(f, "SV_T", [900, 310, 350, 490, 460])
        vector(f, "SV_P", [155, 14, -8, 7, 30])
        vector(f, "SV_FLUX", [7, -2, 2, 0, 5])
        vector(f, "SV_HEAT_FLUX", [2, 10, -4, 2, 1])
        vector(f, "SV_DENSITY", [5] * 5)
        vector(c, "SV_T", [330, 440])
        vector(c, "SV_P", [180, 120])
        for key, value in [("SV_U", 3), ("SV_V", 4), ("SV_W", 12)]:
            if key != "SV_W" or dim == 3 or swirl:
                vector(f, key, [value] * 5)
                vector(c, key, [value] * 2)
        put(f, "SV_WALL_YPLUS/1", [0.0, 3.0, 7.0], first=2)
        if multi:
            for i in (2, 3):
                p = h.create_group(f"results/1/phase-{i}")
                p.attrs["phaseId"] = [i]
                alpha = np.array([0.1, 0.2, 0.8, 0.6, 0.5])
                vector(p, "faces/SV_VOF", alpha if i == 2 else 1 - alpha)
                vector(p, "cells/SV_VOF", [0.25, 0.75] if i == 2 else [0.75, 0.25])
                if i == 2:
                    vector(p, "faces/SV_FLUX", [0, -1, 3, 0, 4])
                else:
                    vector(p, "faces/SV_T", [360] * 5)
    info = {
        **counts,
        "format": "cff",
        "geometry_sha256": None,
        "energy": True,
        "phases": {"mechanism": "vof-lee", "vapor_id": 2, "liquid_id": 3} if multi else None,
        "zones": [
            {"id": 11, "kind": "fluid", "name": "bulk"},
            {"id": 6, "kind": "wall", "name": WALL},
            {"id": 5, "kind": "interior", "name": "mid"},
            {"id": 9, "kind": "pressure-outlet", "name": "return.9"},
        ],
    }
    return case, data, info


@pytest.mark.parametrize("split", [True, False])
def test_exact_area_and_signed_weighting(tmp_path, split):
    args = pair(tmp_path, split=split)
    old = [p.read_bytes() for p in args[:2]]
    keys = [
        "pressure",
        "temperature",
        "mass_flow",
        "mass_flux",
        "heat_flow",
        "heat_flux",
        "speed",
        "yplus",
    ]
    result = s.sample_many(*args, WALL, keys, phase="mixture", include_values=True)
    json.dumps(result, allow_nan=False)
    assert old == [p.read_bytes() for p in args[:2]]
    temp = result["temperature"]
    assert temp["count"] == 3 and temp["area_m2"] == 4
    assert temp["side"] == "boundary" and temp["source"] == "native"
    assert temp["phase"] == "phase-1" and temp["unit"] == "K"
    assert temp["stats"] == {
        "min": 310,
        "max": 490,
        "area_weighted_mean": 375,
        "mass_weighted_mean": 330,
        "positive_mass_weighted_mean": 310,
        "negative_mass_weighted_mean": 350,
    }
    assert [r["face_id"] for r in temp["values"]] == [2, 3, 4]
    assert [r["area_m2"] for r in temp["values"]] == [1, 2, 1]
    assert [r["c0_cell_id"] for r in temp["values"]] == [1, 2, 1]
    assert all(r["c1_cell_id"] is None for r in temp["values"])
    assert temp["values"][1]["center_m"] == pytest.approx([2 / 3, 2 / 3, 12])
    flow = temp["flow"]
    assert flow["direction"] == "inward_positive"
    assert [flow[k] for k in ("positive", "negative", "net", "gross")] == [2, -2, 0, 4]
    assert flow["unit"] == "kg/s" and flow["net_near_zero"]
    assert [flow[k + "_count"] for k in ("positive", "negative", "zero")] == [1, 1, 1]
    assert flow["negative_measure_fraction"] == 0.5 and flow["zero_area_m2"] == 1
    assert result["pressure"]["stats"]["min"] == -8
    assert result["speed"]["stats"]["min"] == result["speed"]["stats"]["max"] == 13
    assert [v["value"] for v in result["mass_flux"]["values"]] == [2, -1, 0]
    assert result["mass_flow"]["stats"]["sum"] == 0
    assert [v["value"] for v in result["heat_flow"]["values"]] == [10, -4, 2]
    assert result["heat_flow"]["stats"]["sum"] == 8
    assert result["heat_flux"]["unit"] == "W/m^2"
    assert result["heat_flux"]["stats"]["area_weighted_mean"] == 2
    assert result["yplus"]["stats"]["min"] == 0


def test_native_and_owner_values_are_distinct(tmp_path):
    args = pair(tmp_path)
    for source, expected in [("native", 155), ("c0", 180), ("c1", 120)]:
        out = s.sample(*args, "mid", "pressure", source=source, include_values=True)
        assert out["source"] == source and out["stats"]["area_weighted_mean"] == expected
        assert out["flow"]["net"] == 7 and out["flow"]["direction"] == "file_positive"
        assert out["values"][0]["c1_cell_id"] == 2
    projected = s.sample(*args, WALL, "temperature", source="c0", include_values=True)
    assert [r["value"] for r in projected["values"]] == [330, 440, 330]
    assert projected["stats"]["mass_weighted_mean"] == 385
    assert projected["stats"]["area_weighted_mean"] == 385
    assert "values" not in s.sample(*args, "return.9", "pressure")
    listed = s.discover(*args)
    json.dumps(listed, allow_nan=False)
    zones = {z["name"]: z for z in listed["zones"]}
    assert set(zones) == {WALL, "mid", "return.9"}
    assert "c1" in zones["mid"]["fields"]["phase-1"]
    assert "c1" not in zones[WALL]["fields"]["phase-1"]
    assert "heat_flux" not in zones[WALL]["fields"]["phase-1"]["c0"]


def test_explicit_phase_no_mixture_fallback(tmp_path):
    args = pair(tmp_path)
    vapor = s.sample(*args, WALL, "vof", phase="vapor")
    liquid = s.sample(*args, WALL, "vof", phase="liquid")
    assert vapor["phase"] == "phase-2" and liquid["phase"] == "phase-3"
    assert vapor["stats"]["area_weighted_mean"] == pytest.approx(0.6)
    assert vapor["stats"]["mass_weighted_mean"] == pytest.approx(0.65)
    assert liquid["stats"]["area_weighted_mean"] == pytest.approx(0.4)
    assert liquid["flow"] is None and liquid["stats"]["mass_weighted_mean"] is None
    assert s.sample(*args, WALL, "temperature", phase="liquid")["stats"]["min"] == 360
    assert s.sample(*args, "mid", "vof", phase="vapor", source="c1")["stats"]["max"] == 0.75
    with pytest.raises(ValueError, match="temperature"):
        s.sample(*args, WALL, "temperature", phase="vapor")
    with pytest.raises(ValueError, match="pressure"):
        s.sample(*args, WALL, "pressure", phase="liquid")
    args[2]["phases"] = {"mechanism": "unknown"}
    with pytest.raises(ValueError, match="phase"):
        s.sample(*args, WALL, "vof", phase="vapor")
    assert s.sample(*args, WALL, "vof", phase="phase-2")["stats"]["max"] == 0.8


def test_planar_speed_rates_and_single_phase(tmp_path):
    args = pair(tmp_path, dim=2, multi=False)
    listed = s.discover(*args)
    assert listed["model"] == "planar" and listed["phase_aliases"] == {}
    out = s.sample_many(
        *args, WALL, ["speed", "temperature", "mass_flow", "heat_flow", "heat_flux"], include_values=True
    )
    assert out["mass_flow"]["unit"] == "kg/(m s)" and out["heat_flow"]["unit"] == "W/m"
    assert out["heat_flux"]["stats"]["length_weighted_mean"] == 2
    assert out["temperature"]["length_m"] == 4
    assert out["temperature"]["stats"]["length_weighted_mean"] == 375
    assert out["speed"]["stats"]["max"] == 5
    assert out["speed"]["values"][1]["center_m"] == [1.0, 0.0]
    assert out["speed"]["flow"]["positive_length_m"] == 1
    for phase in ("vapor", "liquid", "mixture", "phase-2"):
        with pytest.raises(ValueError, match="phase"):
            s.sample(*args, WALL, "pressure", phase=phase)


@pytest.mark.parametrize("axis", [True, None])
def test_no_planar_rates_for_axisymmetric_or_unproven_geometry(tmp_path, axis):
    args = pair(tmp_path, dim=2, axis=axis)
    listed = s.discover(*args)
    assert listed["model"] == ("axisymmetric" if axis else "2d-unknown")
    assert "mass_flow" not in listed["units"]
    for key in ("mass_flow", "heat_flow", "mass_flux", "heat_flux"):
        with pytest.raises(ValueError, match=key):
            s.sample(*args, WALL, key)
    temp = s.sample(*args, WALL, "temperature")
    assert "area_m2" not in temp and temp["length_m"] == 4
    assert temp["flow"] is None and temp["stats"]["mass_weighted_mean"] is None
    assert temp["stats"]["length_weighted_mean"] == 375


def test_swirl_requires_three_saved_components(tmp_path):
    args = pair(tmp_path, dim=2, axis=True, swirl=True)
    assert s.sample(*args, WALL, "speed")["stats"]["min"] == 13
    with h5py.File(args[1], "r+") as h:
        del h["results/1/phase-1/faces/SV_W"]
    with pytest.raises(ValueError, match="speed"):
        s.sample(*args, WALL, "speed")


@pytest.mark.parametrize("scale", [0.0, 1e-34, 1e-18])
def test_tiny_flow_or_cancellation_never_divides_by_net(tmp_path, scale):
    args = pair(tmp_path)
    with h5py.File(args[1], "r+") as h:
        fg = h["results/1/phase-1/faces/SV_FLUX"]
        fg["7"][1] = -scale
        fg["1"][0] = scale
    out = s.sample(*args, WALL, "temperature")
    assert out["flow"]["net_near_zero"] and out["flow"]["gross"] == 2 * scale
    assert out["stats"]["mass_weighted_mean"] == (pytest.approx(330) if scale > 1e-30 else None)
    if scale <= 1e-30:
        assert out["stats"]["positive_mass_weighted_mean"] is None
        assert out["stats"]["negative_mass_weighted_mean"] is None


def test_partial_native_coverage_withholds_statistics_and_mass_weighting(tmp_path):
    args = pair(tmp_path)
    with h5py.File(args[1], "r+") as h:
        group = h["results/1/phase-1/faces"]
        del group["SV_FLUX/7"]
        del group["SV_T/7"]
    listed = s.discover(*args)
    zone = next(z for z in listed["zones"] if z["name"] == WALL)
    assert "temperature" in zone["partial"]["phase-1"]["native"]
    assert "temperature" not in zone["fields"]["phase-1"]["native"]
    for k in ("temperature", "mass_flow"):
        with pytest.raises(ValueError, match="incomplete"):
            s.sample(*args, WALL, k)
    pressure = s.sample(*args, WALL, "pressure")
    assert pressure["flow"] is None
    assert pressure["stats"]["area_weighted_mean"] == 1.25
    assert pressure["stats"]["mass_weighted_mean"] is None
    assert s.sample(*args, "return.9", "temperature")["stats"]["min"] == 460


def test_partial_cell_coverage_checks_actual_owners_only(tmp_path):
    args = pair(tmp_path)
    with h5py.File(args[1], "r+") as h:
        group = h["results/1/phase-1/cells"]
        del group["SV_P"]
        put(group, "SV_P/2", [120.0], 2)
    assert s.sample(*args, "mid", "pressure", source="c1")["stats"]["max"] == 120
    with pytest.raises(ValueError, match="Missing"):
        s.sample(*args, "mid", "pressure", source="c0")
    with pytest.raises(ValueError, match="Missing"):
        s.sample(*args, WALL, "pressure", source="c0")


def test_metadata_only_discovery_and_shared_reads(monkeypatch, tmp_path):
    args = pair(tmp_path)
    calls = []
    read = h5py.Dataset.__getitem__

    def spy(ds, key):
        if "/zoneTopology/" not in ds.name and "/settings/" not in ds.name:
            calls.append((ds.name, key))
        return read(ds, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    s.discover(*args)
    assert calls == []
    s.sample_many(
        *args, "return.9", ["u", "v", "speed", "mass_flow", "mass_flux", "heat_flow", "heat_flux"]
    )
    assert not any("/faces/nodes/1/" in path for path, _ in calls)
    assert not any("/cells/" in path for path, _ in calls)
    for name in ("SV_U", "SV_V", "SV_W", "SV_FLUX", "SV_HEAT_FLUX"):
        slices = [key for path, key in calls if "/" + name + "/" in path]
        assert slices == [slice(2, 3)]


def test_out_of_zone_nonfinite_is_not_read(tmp_path):
    args = pair(tmp_path)
    with h5py.File(args[1], "r+") as h:
        h["results/1/phase-1/faces/SV_T/7"][0] = np.nan
    s.sample(*args, WALL, "temperature")
    with pytest.raises(ValueError, match="Nonfinite"):
        s.sample(*args, "mid", "temperature")


def test_streaming_geometry_matches_single_block(monkeypatch, tmp_path):
    args = pair(tmp_path, split=False)
    keys = ["temperature", "speed", "mass_flow", "heat_flux"]
    reference = s.sample_many(*args, WALL, keys, include_values=True)
    monkeypatch.setattr(s, "_MAX_FACES", 1)
    assert s.sample_many(*args, WALL, keys, include_values=True) == reference
    monkeypatch.setattr(s, "_MAX_ROWS", 1)
    with pytest.raises(ValueError, match="Per-face"):
        s.sample_many(*args, WALL, keys, include_values=True)
    result = s.sample_many(*args, WALL, keys)
    assert result["heat_flux"]["stats"] == reference["heat_flux"]["stats"]


@pytest.mark.parametrize(
    ("zone", "field", "source"),
    [
        ("../untrusted", "pressure", "native"),
        ("bulk", "temperature", "native"),
        (WALL, "SV_T", "native"),
        (WALL, "temperature", "c1"),
        (WALL, "temperature", "guess"),
        (WALL, "heat_flow", "c0"),
        (WALL, "mass_flow", "c0"),
        ("mid", "yplus", "native"),
    ],
)
def test_unknown_or_unsupported_requests_fail_closed(tmp_path, zone, field, source):
    with pytest.raises(ValueError):
        s.sample(*pair(tmp_path), zone, field, source=source)


@pytest.mark.parametrize("keys", [[], ["temperature", "temperature"], "pressure", ["pressure", "bogus"]])
def test_multi_field_input_validation(tmp_path, keys):
    with pytest.raises(ValueError):
        s.sample_many(*pair(tmp_path), WALL, keys)


@pytest.mark.parametrize(
    ("path", "idx", "value", "field"),
    [
        ("phase-1/faces/SV_T/1", 0, 0.0, "temperature"),
        ("phase-1/faces/SV_DENSITY/1", 0, -3.0, "density"),
        ("phase-1/faces/SV_P/1", 0, np.nan, "pressure"),
        ("phase-1/faces/SV_U/1", 0, np.inf, "speed"),
        ("phase-1/faces/SV_WALL_YPLUS/1", 1, -3.0, "yplus"),
        ("phase-2/faces/SV_VOF/1", 0, -0.1, "vof"),
        ("phase-2/faces/SV_VOF/1", 0, 1.01, "vof"),
    ],
)
def test_invalid_physical_values_neither_clamped_nor_averaged(tmp_path, path, idx, value, field):
    args = pair(tmp_path)
    with h5py.File(args[1], "r+") as h:
        h["results/1/" + path][idx] = value
    with pytest.raises(ValueError):
        s.sample(*args, WALL, field, phase=path.split("/")[0])


@pytest.mark.parametrize(
    "fault",
    [
        "phase",
        "overlap",
        "bad-range",
        "owner",
        "bad-node",
        "flat",
        "same-owner",
        "zone-name",
        "soft-link",
        "external-link",
        "bad-count",
        "overlap-zone",
        "malformed",
        "bad-node-count",
        "nonfinite",
    ],
)
def test_invalid_ranges_topology_and_links_are_rejected(tmp_path, fault):
    args = pair(tmp_path)
    with h5py.File(args[0], "r+") as cf, h5py.File(args[1], "r+") as df:
        m = cf["meshes/1"]
        p = df["results/1/phase-1"]
        if fault == "phase":
            p.attrs["phaseId"] = 4
        elif fault == "overlap":
            p["faces/SV_P/1"].attrs.update({"minId": 2, "maxId": 4})
        elif fault == "bad-range":
            p["faces/SV_P/1"].attrs["maxId"] = 100
        elif fault == "owner":
            m["faces/c0/1"][1] = 3
        elif fault == "bad-node":
            m["faces/nodes/1/nodes"][4] = 0
        elif fault == "flat":
            m["faces/nodes/1/nodes"][3:7] = 1
        elif fault == "same-owner":
            m["faces/c1/1"][0] = 1
        elif fault == "zone-name":
            args[2]["zones"][1]["name"] = "drift"
        elif fault == "soft-link":
            del p["faces/SV_P/1"]
            p["faces/SV_P/1"] = h5py.SoftLink("/results/1/phase-1/faces/SV_T/1")
        elif fault == "external-link":
            del m["nodes/coords/2"]
            m["nodes/coords/2"] = h5py.ExternalLink("elsewhere.h5", "/untrusted")
        elif fault == "bad-count":
            args[2]["faceCount"] = 4
        elif fault == "overlap-zone":
            m["faces/zoneTopology/maxId"][2] = 5
        elif fault == "malformed":
            del p["faces/SV_P/1"]
            put(p, "faces/SV_P/1", np.zeros((3, 2)), 3)
        elif fault == "bad-node-count":
            m["faces/nodes/1/nnodes"][1] = 1
        elif fault == "nonfinite":
            m["nodes/coords/2"][1, 0] = np.inf
    with pytest.raises(ValueError):
        s.sample(*args, "mid" if fault == "same-owner" else WALL, "pressure")


def test_changed_file_evidence_is_detected(tmp_path, monkeypatch):
    args = pair(tmp_path)
    marks = iter([1, 2, 1, 3])
    monkeypatch.setattr(s, "_stamp", lambda _: next(marks))
    with pytest.raises(ValueError, match="changed"):
        s.sample(*args, WALL, "pressure")


def test_stream_sink_has_no_json_limit_and_preserves_order(tmp_path, monkeypatch):
    args = pair(tmp_path)
    keys = ["pressure", "temperature"]
    expected = s.sample_many(*args, WALL, keys, include_values=True)
    seen = {key: [] for key in keys}
    calls = []

    def sink(key, rows):
        calls.append(key)
        seen[key].extend(rows)

    monkeypatch.setattr(s, "_MAX_ROWS", 1)
    monkeypatch.setattr(s, "_MAX_FACES", 1)
    result = s.sample_many(*args, WALL, keys, on_rows=sink)
    assert calls == keys * 3
    for key in keys:
        assert seen[key] == expected[key]["values"]
        assert "values" not in result[key]
        assert result[key]["stats"] == expected[key]["stats"]


def test_json_and_callback_independent_and_sink_errors_are_not_silent(tmp_path):
    args = pair(tmp_path)

    def mutate(_, rows):
        for row in rows:
            row["value"] = 0

    out = s.sample(*args, WALL, "temperature", include_values=True, on_rows=mutate)
    assert out["values"][0]["value"] == 310

    def fail(_key, _rows):
        raise OSError("write failed")

    with pytest.raises(ValueError, match="write failed"):
        s.sample(*args, WALL, "temperature", on_rows=fail)
    with pytest.raises(ValueError, match="callable"):
        s.sample(*args, WALL, "temperature", on_rows=42)


def test_negligible_direction_is_withheld_without_discarding_gross_mean(tmp_path):
    args = pair(tmp_path)
    with h5py.File(args[1], "r+") as h:
        h["results/1/phase-1/faces/SV_FLUX/7"][1] = -1e-16
    result = s.sample(*args, WALL, "temperature")
    assert result["flow"]["positive"] == 1e-16
    assert not result["flow"]["net_near_zero"]
    assert result["stats"]["positive_mass_weighted_mean"] is None
    assert result["stats"]["negative_mass_weighted_mean"] == 350
    assert result["stats"]["mass_weighted_mean"] == pytest.approx(350)


def test_absent_energy_and_phase_identity_do_not_enable_dormant_arrays(tmp_path):
    args = pair(tmp_path)
    args[2]["energy"] = False
    for field in ("temperature", "heat_flux", "heat_flow"):
        with pytest.raises(ValueError, match=field):
            s.sample(*args, WALL, field)
    args[2]["phases"] = None
    with pytest.raises(ValueError, match="phase inventory"):
        s.discover(*args)


def test_solid_wall_does_not_use_padded_phase_values(tmp_path):
    args = pair(tmp_path)
    args[2]["zones"][0]["kind"] = "solid"
    wall = next(z for z in s.discover(*args)["zones"] if z["name"] == WALL)
    assert set(wall["fields"]["phase-1"]["native"]) == {
        "temperature",
        "density",
        "heat_flow",
        "heat_flux",
    }
    assert not wall["fields"]["phase-2"]["native"]
    assert not wall["fields"]["phase-3"]["c0"]
    assert s.sample(*args, WALL, "temperature")["flow"] is None
    with pytest.raises(ValueError, match="vof"):
        s.sample(*args, WALL, "vof", phase="vapor")


def test_ambiguous_open_port_and_physical_model_are_rejected(tmp_path):
    args = pair(tmp_path, dim=2)
    args[2]["axisymmetric"] = True
    with pytest.raises(ValueError, match="axisymmetry"):
        s.discover(*args)
    args[2]["axisymmetric"] = False
    args[2]["zones"][2]["kind"] = "pressure-outlet"
    with pytest.raises(ValueError, match="C1"):
        s.discover(*args)


def test_conflicting_release_metadata_and_repeated_polygon_node(tmp_path):
    args = pair(tmp_path)
    args[2].update(release="V221", build=42)
    for i, path in enumerate(args[:2]):
        with h5py.File(path, "r+") as h:
            h["settings/Origin"] = np.array([f"ANSYS_FLUENT 22.1 Build {42 + i}".encode()])
    with pytest.raises(ValueError, match="release"):
        s.discover(*args)
    with h5py.File(args[1], "r+") as h:
        h["settings/Origin"][0] = b"ANSYS_FLUENT 22.1 Build 42"
    with h5py.File(args[0], "r+") as h:
        h["meshes/1/faces/nodes/1/nodes"][6] = 3
    with pytest.raises(ValueError, match="Repeated"):
        s.sample(*args, WALL, "temperature")


def test_large_sparse_zone_reads_only_requested_face_and_owner(tmp_path, monkeypatch):
    """The last face has a large global ID, but its payload fits in two tiny chunks."""
    n = 10**8
    case, data = tmp_path / "sparse.cas.h5", tmp_path / "sparse.dat.h5"
    counts = {"dimension": 3, "faceCount": n, "nodeCount": 3, "cellCount": n}

    def sparse(g, key, dtype, last):
        ds = g.create_dataset(key, (n,), dtype=dtype, chunks=(64,))
        ds.attrs["minId"], ds.attrs["maxId"] = 1, n
        ds[-1] = last

    with h5py.File(case, "w") as h:
        mesh = h.create_group("meshes/1")
        mesh.attrs.update(counts)
        put(mesh, "nodes/coords/1", np.eye(3))
        sparse(mesh, "faces/c0/1", "i8", n)
        group = mesh.create_group("faces/nodes/1")
        group.attrs["minId"], group.attrs["maxId"] = 1, n
        group.create_dataset("nnodes", (n,), dtype="i4", chunks=(64,), fillvalue=3)
        group.create_dataset("nodes", (n * 3,), dtype="i8", chunks=(64,))[-3:] = [1, 2, 3]
        f = mesh.create_group("faces/zoneTopology")
        f["id"], f["minId"], f["maxId"] = [2, 3], [1, n], [n - 1, n]
        c = mesh.create_group("cells/zoneTopology")
        c["id"], c["minId"], c["maxId"] = [1], [1], [n]
    with h5py.File(data, "w") as h:
        phase = h.create_group("results/1/phase-1")
        sparse(phase, "faces/SV_P/1", "f8", 12.0)
        sparse(phase, "cells/SV_P/1", "f8", 33.0)
    info = {
        **counts,
        "zones": [
            {"id": 1, "kind": "fluid", "name": "core"},
            {"id": 2, "kind": "wall", "name": "rest"},
            {"id": 3, "kind": "wall", "name": "tip"},
        ],
    }
    get = h5py.Dataset.__getitem__
    touched = []

    def checked_read(ds, key):
        if ds.size >= n:
            assert isinstance(key, slice) and key.start >= ds.size - 3
            touched.append(ds.name)
        return get(ds, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", checked_read)
    s.discover(case, data, info)
    assert not touched
    for source, value in [("native", 12), ("c0", 33)]:
        report = s.sample(case, data, info, "tip", "pressure", source=source, include_values=True)
        assert report["values"][0]["face_id"] == report["values"][0]["c0_cell_id"] == n
        assert report["values"][0]["value"] == value
    assert touched.count("/results/1/phase-1/faces/SV_P/1") == 1
    assert touched.count("/results/1/phase-1/cells/SV_P/1") == 1
