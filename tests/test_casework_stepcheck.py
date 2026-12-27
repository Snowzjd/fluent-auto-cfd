"""In-memory replay fixtures for step comparisons. No Fluent executable or archive writes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("h5py")
from fluent_cfd.casework import stepcheck


def archive(name, intervals, *, split=(), boiling=False, start=2.0):
    initial = {"time_s": start, "step": 32, "iteration": 50}
    info = {
        "format": "cff",
        "dimension": 3 if boiling else 2,
        "cellCount": 3,
        "energy": True,
        "scheme": 20,
        "pressure_relaxation": 0.3,
        "momentum_relaxation": 0.7,
        "phases": {"mechanism": "vof"} if boiling else None,
        "zones": [{"name": "in", "kind": "mass-flow-inlet"}, {"name": "out", "kind": "pressure-outlet"}],
    }
    source = {"case": info, "files": {"source.cas.h5": "c" * 64, "source.dat.h5": "d" * 64}}
    plan = {"mode": "transient", "dt": intervals[0], "initialize": None, "cores": 2}
    request = {"residual_limit": 1e-3, "energy_limit": 1e-6}
    bundle = {"source": source, "request": request, "plan": plan, "udf": {}}
    parts = []
    attempts = []
    records = []
    for i, dt in enumerate(intervals, 1):
        records.append(
            {
                "dt": dt,
                "residual_max_ratio": 0.8,
                "inner_iterations": 4,
                "mass_scale_kg_s": 1.25,
                "mass_kg_s": {"in": 1.5, "out": -1.0, "Net": 0.5},
                "heat_w": {"wall": 100.0, "Net": 5.0},
                "pressure_pa": {"in": 150, "out": 20 if name == "a" else 25},
            }
        )
        if boiling:
            records[-1].update(
                liquid_kg_s={"in": 1.5, "out": -0.7, "Net": 0.8},
                vapor_kg_s={"in": 0, "out": -0.3, "Net": -0.3},
            )
        if i in split or i == len(intervals):
            t = math.fsum(intervals[:i])
            parts.append(
                {
                    "initial": parts[-1]["final"] if parts else initial,
                    "final": {"time_s": start + t, "step": 32 + i, "iteration": 50 + 4 * i},
                    "records": records,
                    "solver": {"version": "synthetic", "build": 7, "warnings": []},
                    "controls": {"inner": 30, "pressure": None, "momentum": None, "subdivisions": 1},
                    "initial_fields": {"phases": {"total_mass_kg": 1.0}} if boiling else None,
                    "fields": {"phases": {"total_mass_kg": 1.0 + t * 0.5}} if boiling else {},
                }
            )
            attempts.append({"name": f"part-{len(parts):04d}", "verdict": "saved"})
            records = []
    manifest = {
        "attempts": attempts,
        "checkpoint": attempts[-1]["name"],
        "geometry_sha256": "e" * 64,
        "physics_sha256": "1" * 64,
        "boundary_sha256": "2" * 64,
        "solver_sha256": "3" * 64,
    }
    receipt = {
        "manifest_sha256": name * 64,
        "status": "completed",
        "reopened": True,
        "experimental": False,
        "physical_steps": len(intervals),
        "target_time_s": parts[-1]["final"]["time_s"],
        "residual_target_all_steps": True,
    }
    return {"root": Path(name), "manifest": manifest, "bundle": bundle, "parts": parts, "receipt": receipt}


@pytest.fixture()
def runs(monkeypatch):
    data = {"a": archive("a", [0.2] * 2), "b": archive("b", [0.1] * 4)}
    calls = []

    def replay(path, *, expected):
        calls.append(("replay", path.name))
        item = data[path.name]
        if expected is not None and expected.lower() != item["receipt"]["manifest_sha256"]:
            raise ValueError("SHA-256 mismatch")
        return item

    def paired(first, second, info, *, allow_missing_optional):
        stage = first[0].name.split(".")[0]
        calls.append(("pair", stage))
        assert allow_missing_optional
        fluid = np.array([True, False, True])

        def values(path):
            b = path[0].parts[0] == "b"
            old = stage == "initial"
            different = b and not old
            pressure = [2, np.nan, 0] if different else [0, np.nan, 4]
            if old and b and data.get("bad_initial"):
                pressure[0] = 1
            row = {
                "pressure_pa": pressure,
                "speed_m_s": [int(different), np.nan, 0],
                "temperature_k": [300, 580 if different else 500, 302],
            }
            if info["phases"]:
                row["vapor_fraction"] = [0.15 if different else 0.1, np.nan, 0.5]
                row["liquid_fraction"] = 1 - np.array(row["vapor_fraction"])
                row["prior_vapor_fraction"] = [0.09, np.nan, 0.49]
                row["mass_transfer_raw"] = [0.04, np.nan, 0.01]
                if not different:
                    row["mixture_density_kg_m3"] = [10, np.nan, 5]
            return {k: np.array(v, dtype=float) for k, v in row.items()}

        left, right = values(first), values(second)
        return fluid, ((k, left.get(k), right.get(k)) for k in sorted(left.keys() | right.keys()))

    def measures(path, info):
        calls.append(("measures", path.name))
        return np.array([1.0, 2.0, 3.0])

    monkeypatch.setattr(stepcheck, "replay", replay)
    monkeypatch.setattr(stepcheck, "bound", lambda root, ref: root / ref)
    monkeypatch.setattr(stepcheck.fields, "paired_fields", paired)
    monkeypatch.setattr(stepcheck.fields, "measures", measures)
    data["calls"] = calls
    return data


def compare():
    return stepcheck.compare(Path("a"), Path("b"))


def test_single_phase_matched_endpoint_weighted_fields_and_work(runs):
    result = compare()
    assert result["classification"] == "time_step_sensitivity"
    assert result["comparable"] and not result["review_required"] and not result["solver_started"]
    assert result["compatibility"]["initial_fields"] == "verified_against_shared_data"
    assert result["time_steps"]["relation"] == "second_refines_first"
    assert result["time_steps"]["common_step_ends"] == 2
    assert result["time_steps"]["second"]["actual"] == [{"count": 4, "dt_s": 0.1}]
    assert result["fields"]["weight"] == "planar-area"
    metrics = result["fields"]["metrics"]
    p = metrics["pressure_pa"]
    assert p["cells"] == 2 and p["peak_cell_id"] == 3
    assert p["max_absolute_difference"] == 4
    assert p["mean_delta"] == -2.5 and p["mean_absolute_difference"] == 3.5
    assert p["rms_difference"] == pytest.approx(math.sqrt(13))
    assert p["relative_rms_to_first"] == pytest.approx(math.sqrt(13 / 12))
    assert metrics["speed_m_s"]["relative_rms_to_first"] is None
    assert metrics["temperature_k"]["fluid"]["max_absolute_difference"] == 0
    assert metrics["temperature_k"]["solid"]["max_absolute_difference"] == 80
    assert result["balances"]["delta"]["final_pressure_drop_pa"] == -5
    assert result["balances"]["first"]["storage"] is None
    assert runs["calls"] == [
        ("replay", "a"),
        ("replay", "b"),
        ("measures", "final.cas.h5"),
        ("pair", "final"),
    ]


def test_two_phase_storage_optional_fields_and_review(runs):
    runs["a"] = archive("a", [0.2] * 2, boiling=True)
    runs["b"] = archive("b", [0.1] * 4, boiling=True)
    runs["b"]["receipt"].update(
        status="review_required",
        review="phase_storage_mismatch",
        residual_target_all_steps=False,
        target_time_s=4.0,
    )
    runs["b"]["parts"][-1]["fields"]["phases"]["total_mass_kg"] = 1.6
    result = compare()
    assert result["review_required"] and result["comparable"]
    assert result["source"]["second"]["review"] == "phase_storage_mismatch"
    assert result["source"]["second"]["final"]["time_s"] == pytest.approx(2.4)
    assert any("residual target" in text for text in result["warnings"])
    assert result["fields"]["weight"] == "volume"
    assert result["fields"]["metrics"]["vapor_fraction"]["max_absolute_difference"] == pytest.approx(0.05)
    assert "prior_vapor_fraction" in result["fields"]["omitted"]
    assert "mixture_density_kg_m3" in result["fields"]["omitted"]
    balances = result["balances"]
    assert balances["first"]["final_outlet_mass_quality"] == pytest.approx(0.3)
    assert balances["first"]["storage"]["end_step_net_inflow_kg"] == pytest.approx(0.2)
    assert balances["delta"]["storage"]["domain_storage_change_kg"] == pytest.approx(0.4)
    assert balances["delta"]["final_inventory"]["total_mass_kg"] == pytest.approx(0.4)
    assert balances["second"]["storage"]["storage_minus_inflow_kg"] == pytest.approx(0.4)


def test_nominal_difference_and_retry_do_not_create_artificial_refinement(runs):
    b = runs["b"] = archive("b", [0.2, 0.2], split=(1,))
    b["bundle"]["plan"]["dt"] = 0.4
    b["manifest"]["attempts"].insert(0, {"verdict": "retry", "name": "discarded"})
    for part in b["parts"]:
        part["controls"]["subdivisions"] = 2
    result = compare()
    assert result["classification"] == "reproduction"
    assert result["time_steps"]["same_sequence"] and result["time_steps"]["second"]["count"] == 2
    assert result["compatibility"]["confounders"] == ["restart_schedule"]
    assert result["source"]["second"]["discarded_attempts"] == 1


def test_storage_window_does_not_hide_cancelling_defects(runs):
    runs["a"] = archive("a", [0.2, 0.2], boiling=True)
    b = runs["b"] = archive("b", [0.3, 0.1], split=(1,), boiling=True)
    b["receipt"].update(status="review_required", review="phase_storage_mismatch")
    b["bundle"]["request"]["storage_limit"] = 0.05
    b["parts"][0]["fields"]["phases"]["total_mass_kg"] = 1.168
    result = compare()
    entry = result["balances"]["second"]
    assert entry["storage"]["normalized_difference"] == pytest.approx(0.0)
    worst = entry["worst_storage_window"]
    assert worst["normalized_difference"] == pytest.approx(0.144)
    assert worst["start_s"] == pytest.approx(2.3) and worst["end_s"] == pytest.approx(2.4)
    assert "worst_storage_window" not in result["balances"]["delta"]


def test_control_and_restart_time_changes_are_visible(runs):
    runs["a"] = archive("a", [0.2, 0.2], split=(1,))
    b = runs["b"] = archive("b", [0.1] * 4, split=(2,))
    assert compare()["classification"] == "time_step_sensitivity"
    b["parts"][-1]["controls"]["inner"] = 31
    b["bundle"]["plan"]["cores"] = 1
    b["manifest"]["solver_sha256"] = "f" * 64
    result = compare()
    assert result["classification"] == "mixed_sensitivity"
    assert set(result["compatibility"]["confounders"]) == {"cores", "solver_controls", "solver_sha256"}
    runs["b"] = archive("b", [0.1] * 4, split=(3,))
    assert compare()["compatibility"]["confounders"] == ["restart_schedule"]


def test_variable_steps_non_nested_and_reversed_comparisons(runs):
    reverse = stepcheck.compare(Path("b"), Path("a"))
    assert reverse["time_steps"]["relation"] == "first_refines_second"
    assert reverse["fields"]["metrics"]["pressure_pa"]["mean_delta"] == 2.5
    runs["a"] = archive("a", [0.2, 0.1, 0.1])
    runs["b"] = archive("b", [0.2, 0.15, 0.05])
    result = compare()
    assert result["time_steps"]["relation"] == "non_nested"
    assert result["time_steps"]["common_step_ends"] == 2
    assert result["time_steps"]["first_different_interval"] == 2
    assert result["time_steps"]["first"]["actual"] == [{"dt_s": 0.2, "count": 1}, {"dt_s": 0.1, "count": 2}]


@pytest.mark.parametrize(
    "path,value,reason",
    [
        ("bundle.plan.mode", "steady", "transient_required"),
        ("manifest.geometry_sha256", "f" * 64, "geometry_sha256"),
        ("manifest.boundary_sha256", "f" * 64, "boundary_sha256"),
        ("manifest.physics_sha256", "f" * 64, "physics_sha256"),
        ("bundle.udf", {"model.c": "f" * 64}, "udf_inventory_sha256"),
        ("bundle.source.case.phases", {"mechanism": "eulerian-boiling"}, "phases"),
        ("bundle.source.files", {"source.cas.h5": "c" * 64, "source.dat.h5": "e" * 64}, "source_data_sha256"),
        ("bundle.source.files", {"source.cas.h5": "0" * 64, "source.dat.h5": "d" * 64}, "source_case_sha256"),
        ("receipt.reopened", False, "independent_reopen_required"),
    ],
)
def test_incompatible_archives_never_read_endpoint_fields(runs, path, value, reason):
    node = runs["b"]
    *head, key = path.split(".")
    for k in head:
        node = node[k]
    node[key] = value
    result = compare()
    assert result["classification"] == "incompatible" and not result["comparable"]
    assert reason in result["compatibility"]["reasons"]
    assert result["fields"] == result["balances"] == {}
    assert runs["calls"] == [("replay", "a"), ("replay", "b")]


def test_large_absolute_clock_cannot_mask_endpoint_or_elapsed_errors(runs):
    runs["a"] = archive("a", [0.125] * 4, start=1e9)
    runs["b"] = archive("b", [0.0625] * 7, start=1e9)
    result = compare()
    assert "physical_end_time" in result["compatibility"]["reasons"]
    runs["b"]["parts"][-1]["final"]["time_s"] += 0.0625
    result = compare()
    assert set(result["compatibility"]["reasons"]) == {"unresolved_data_clock", "elapsed_duration"}
    runs["b"] = archive("b", [0.0625] * 8, start=1e9)
    runs["b"]["parts"][0]["initial"]["iteration"] += 1
    assert compare()["compatibility"]["reasons"] == ["initial"]


def test_no_data_needs_equal_initialized_fields(runs):
    for side in ("a", "b"):
        del runs[side]["bundle"]["source"]["files"]["source.dat.h5"]
        runs[side]["bundle"]["plan"]["initialize"] = "standard"
    assert compare()["compatibility"]["initial_fields"] == "pointwise_checked"
    runs["calls"].clear()
    runs["bad_initial"] = True
    result = compare()
    assert result["compatibility"]["initial_mismatches"] == ["pressure_pa"]
    assert result["classification"] == "incompatible"
    assert ("pair", "final") not in runs["calls"]
    runs["b"]["bundle"]["plan"]["initialize"] = "hybrid"
    assert compare()["compatibility"]["reasons"] == ["initialization"]


def test_verification_replays_instead_of_trusting_report(runs):
    report = json.loads(json.dumps(compare(), allow_nan=False))
    args = Path("a"), Path("b"), report
    result = stepcheck.verify(*args, expected_first="a" * 64, expected_second="B" * 64)
    assert result["verified"] and not result["solver_started"]
    assert len(result["canonical_report_sha256"]) == 64
    assert result["integrity"] == {"first": "pinned", "second": "pinned"}
    assert runs["calls"].count(("replay", "a")) == runs["calls"].count(("replay", "b")) == 2
    with pytest.raises(ValueError, match="second Case archive"):
        stepcheck.verify(*args, expected_second="e" * 64)
    report["fields"]["metrics"]["pressure_pa"]["max_absolute_difference"] = 0
    with pytest.raises(ValueError, match="does not reproduce"):
        stepcheck.verify(*args)
    report["extra"] = float("inf")
    with pytest.raises(ValueError, match="Invalid JSON"):
        stepcheck.verify(*args)
    with pytest.raises(ValueError, match="comparison object"):
        stepcheck.verify(Path("a"), Path("b"), {})


def test_shared_source_preserves_second_pin_and_only_replays_once(runs):
    a = Path("a")
    result = stepcheck.compare(a, a, expected_second="a" * 64)
    assert result["classification"] == "reproduction"
    assert runs["calls"].count(("replay", "a")) == 1
    assert any("independent rerun" in warning for warning in result["warnings"])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stepcheck.compare(a, a, expected_second="b" * 64)


def test_unsupported_cell_measures_are_never_reported_as_volume_weighted(runs, monkeypatch):
    def unavailable(*args):
        raise ValueError("unsupported topology")

    monkeypatch.setattr(stepcheck.fields, "measures", unavailable)
    result = compare()
    assert result["fields"]["weight"] == "equal-cell"
    assert result["fields"]["metrics"]["pressure_pa"]["mean_delta"] == -1
    assert any("Equal-cell" in warning for warning in result["warnings"])
    for side in ("a", "b"):
        runs[side] = archive(side, [0.2, 0.2], boiling=True)
    with pytest.raises(ValueError, match="unsupported topology"):
        compare()


@pytest.mark.parametrize("invalid", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_physical_step_fails_before_reading_fields(runs, invalid):
    runs["b"]["parts"][0]["records"][0]["dt"] = invalid
    with pytest.raises(ValueError, match="physical time step"):
        compare()
    assert ("pair", "final") not in runs["calls"]


def test_blockwise_norms_keep_native_peak_ids_and_avoid_square_overflow(monkeypatch):
    monkeypatch.setattr(stepcheck, "_CELL_BLOCK", 2)
    x = np.array([1e180, 0.0, 2e180, 1e180, 1e180])
    y = np.array([1e180, 1e180, 1e180, 1e180, 4e180])
    with np.errstate(over="raise"):
        stats = stepcheck._norms(x, y, np.full(5, 0.2), None)
        sub = stepcheck._norms(x, y, np.full(3, 1 / 3), np.array([0, 2, 4]))
        exact = stepcheck._norms(x, x, np.full(5, 0.2), None)
    assert stats["rms_difference"] == pytest.approx(math.sqrt(11 / 5) * 1e180)
    assert stats["relative_rms_to_first"] == pytest.approx(math.sqrt(11 / 7))
    assert sub["mean_delta"] == pytest.approx(2e180 / 3)
    assert stats["peak_cell_id"] == sub["peak_cell_id"] == 5
    assert exact["peak_cell_id"] is None
