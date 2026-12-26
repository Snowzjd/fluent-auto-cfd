"""Transient boiling evidence checks independent of the commercial solver."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("h5py")

from fluent_cfd.casework import analysis, caseio, fields, phases, runner, support
from fluent_cfd.casework.model import Control, Request


def interaction(kind="evaporation-condensation", model="vof"):
    cfg = f"((sg-mphase? . {model}))"
    # Vapor is deliberately phase 2. Do not assume the last phase is gas.
    values = {
        "domains": f"""(((4 interaction-domain interaction) (mass-transfer (3 2 ({kind}
     (evap-cond-model-option (evap-cond-lee . #f)) (lee-evap-freq (constant . 1.))
     (lee-cond-freq (constant . 2.)) (sat-temperature (constant . 365.)))))
     ((2 phase-domain gas) (material . water-vapor))
     ((3 phase-domain water) (material . water-liquid)))"""
    }
    return cfg, values


def test_active_phase_model_and_ids():
    blocked = []
    data = phases.phases(*interaction(), blocked)
    assert not blocked
    assert data["mechanism"] == "vof-lee" and data["vapor_id"] == 2 and data["liquid_id"] == 3
    assert data["saturation_temperature_k"] == 365.0
    assert data["lee_evaporation_per_s"] == 1.0 and data["lee_condensation_per_s"] == 2.0
    data = phases.phases(*interaction("boiling", "eulerian"), blocked)
    assert not blocked and data["mechanism"] == "eulerian-boiling"
    assert data["lee_evaporation_per_s"] is None


@pytest.mark.parametrize(
    ("kind", "model"),
    [("cavitation", "vof"), ("none", "vof"), ("boiling", "vof"), ("evaporation-condensation", "unknown")],
)
def test_absent_or_incompatible_mechanism_is_not_a_boiling_case(kind, model):
    blocked = []
    phases.phases(*interaction(kind, model), blocked)
    assert blocked


def test_domain_order_does_not_change_fingerprint():
    a = "(64 (\n(2\n(k 3)\n(p 2)\n)\n(3\n(k 4)\n)))"
    b = "(64 (\n(3\n(k 4)\n)\n(2\n(p 2)\n(k 3)\n)))"
    assert caseio._domain_record(a) == caseio._domain_record(b)
    assert caseio._domain_record(a) != caseio._domain_record(b.replace("(p 2)", "(p 4)"))


def test_udf_requires_exact_relative_source_manifest(tmp_path):
    settings = {
        "udf/libname": '("libtest")',
        "udf/use-auto-recompile?": "#t",
        "udf/compile/files": '(("libtest" (source "a.c" "b.c") (header "p.h")))',
        "udf/execute-at-end-fcns": '("monitor::libtest")',
    }
    blocked = []
    udf = phases.udf_settings(settings, "", blocked)
    assert not blocked and udf["files"] == ["a.c", "b.c", "p.h"]
    with pytest.raises(ValueError, match="trusted-udf-dir"):
        phases.udf_hashes({"udf": udf}, None)
    for name in udf["files"]:
        (tmp_path / name).write_bytes(b"/* non-executable test fixture */")
    assert len(phases.udf_hashes({"udf": udf}, tmp_path)) == 3
    for bad in ("../a.c", r"C:\test\a.c", "unsafe.dll", "CON.c", "b.c", "a a.c"):
        x = {**settings, "udf/compile/files": settings["udf/compile/files"].replace("a.c", bad)}
        blocked = []
        phases.udf_settings(x, "", blocked)
        assert blocked


def mixture():
    return {
        "liquid_fraction": np.array([0.75, 0.5, np.nan]),
        "vapor_fraction": np.array([0.25, 0.5, np.nan]),
        "liquid_density_kg_m3": np.array([1000.0, 1000.0, np.nan]),
        "vapor_density_kg_m3": np.array([10.0, 10.0, np.nan]),
        "mixture_density_kg_m3": np.array([752.5, 505.0, np.nan]),
        "prior_vapor_fraction": np.array([0.2, 0.45, np.nan]),
    }


def inventory(v, dim=3):
    return fields.phase_audit(
        {"dimension": dim}, np.array([True, True, False]), v, np.array([1.0, 3.0, 20.0])
    )


def test_weighted_volume_and_phase_masses_exclude_solids():
    q = inventory(mixture())
    assert q["fluid_volume_m3"] == 4.0
    assert q["vapor_fraction_weighted"] == pytest.approx(0.4375)
    assert q["liquid_mass_kg"] == 2250.0
    assert q["vapor_mass_kg"] == 17.5
    assert q["total_mass_kg"] == q["mixture_mass_kg"]
    assert q["alpha_jump_max"] == pytest.approx(0.05)
    assert "total_mass_kg" not in inventory(mixture(), dim=2)


@pytest.mark.parametrize("alpha", [0.26, 1.1, -0.001, float("nan")])
def test_reject_unphysical_or_unclosed_phase_fractions(alpha):
    v = mixture()
    v["vapor_fraction"][0] = alpha
    with pytest.raises(ValueError):
        inventory(v)


def test_storage_guard_detects_restart_jump_even_with_small_residual():
    before = {"phases": {"total_mass_kg": 1.0}}
    after = {"phases": {"total_mass_kg": 1.02}}
    records = [
        {
            "dt": 0.01,
            "mass_kg_s": {"Net": 1.0},
            "mass_scale_kg_s": 0.5,
            "residual_max_ratio": 0.01,
            "residuals": {"continuity": 1e-8},
        }
    ]
    b = analysis.boiling_balance(before["phases"], after["phases"], records)
    assert b["normalized_difference"] == pytest.approx(0.5)
    result = {"records": records, "initial_fields": before, "fields": after}
    assert runner._review(Request(boiling=True), result, None) == "phase_storage_mismatch"
    after["phases"]["total_mass_kg"] = 1.01
    assert runner._review(Request(boiling=True), result, None) is None
    after["phases"].update(mixture_mass_kg=1.51, phase_mass_discrepancy_kg=0.5)
    assert runner._review(Request(boiling=True), result, None) == "mixture_phase_mass_mismatch"


def test_schedule_excludes_rejected_iterations_and_counts_tail():
    checked = {
        "bundle": {"plan": {"mode": "transient", "dt": 0.1}, "request": {"max_steps": 20}},
        "receipt": {"target_time_s": 0.425},
        "manifest": {"attempts": [{"verdict": v} for v in ("retry", "saved", "rollback", "saved")]},
    }
    parts = [{"initial": {"time_s": 0.2}}]
    records = [
        {"dt": dt, "time_s": t, "inner_iterations": n}
        for dt, t, n in [(0.1, 0.3, 5), (0.1, 0.4, 7), (0.025, 0.425, 6)]
    ]
    t = analysis._schedule(checked, parts, records)
    assert t["advanced_time_s"] == pytest.approx(0.225)
    assert t["min_dt_s"] == 0.025 and t["dt_changes"] == 1
    assert t["inner_iterations_mean"] == 6
    assert t["rollback_attempts"] == t["rejected_candidates"] == 1


def test_net_quality_skip_backflow_and_zero_flow():
    info = {"zones": [{"name": "o", "kind": "pressure-outlet"}]}
    row = {"mass_kg_s": {"o": -1.0}, "liquid_kg_s": {"o": -0.8}, "vapor_kg_s": {"o": -0.2}}
    assert analysis.net_quality(row, info) == pytest.approx(0.2)
    row["liquid_kg_s"]["o"] = 0.1
    assert analysis.net_quality(row, info) is None
    row["mass_kg_s"]["o"] = 0.0
    assert analysis.net_quality(row, info) is None


def test_retry_before_admitting_an_underresolved_step():
    req = Request(adaptive=True, retries=1, boiling=True, inner=12)
    plan = {
        "mode": "transient",
        "dt": 0.01,
        "initial_control": {"inner": 12},
        "total": 2,
        "checkpoint": 1,
        "simple": False,
    }
    control = Control(inner=12)
    result = {
        "records": [
            {"residuals": {"continuity": 0.01}, "dt": 0.01, "mass_kg_s": {"Net": 1.0}, "mass_scale_kg_s": 1.0}
        ],
        "initial_fields": {"phases": {"total_mass_kg": 1.0}},
        "fields": {"phases": {"total_mass_kg": 1.01}},
        "controls": control.model_dump(),
    }
    info = {"phases": {"model": "vof"}}
    cause, changed = runner._retry_plan(req, plan, info, control, 0, 0, 0, result, None)
    assert cause == "inner_target_missed" and changed.inner == 18 and changed.subdivisions == 1
    assert runner._retry_plan(req, plan, info, changed, 0, 0, 1, result, None) is None
    result["fields"]["phases"]["total_mass_kg"] = 1.02
    assert runner._retry_plan(req, plan, info, control, 0, 0, 0, result, None) is None


def test_cpu_deltas_use_process_creation_time(tmp_path, monkeypatch):
    monkeypatch.setattr(support.psutil, "cpu_count", lambda: 4)

    def sample(t, key, a, b):
        return json.dumps(
            {
                "phase": "runtime",
                "elapsed_s": t,
                "processes": [
                    {"pid": 1, "creation_time_100ns": 1, "cpu_time_s": a, "rss_bytes": 30},
                    {"pid": 3, "creation_time_100ns": key, "cpu_time_s": b, "rss_bytes": 50},
                ],
            }
        )

    (tmp_path / "resources.jsonl").write_text(
        sample(1, 2, 3, 4) + "\n" + sample(2, 9, 4, 20) + "\n{incomplete", "utf-8"
    )
    result = support._snapshot(tmp_path)
    assert result["sampled_cpu_percent_host"] == 25.0
    assert result["sampled_rss_bytes"] == 80
