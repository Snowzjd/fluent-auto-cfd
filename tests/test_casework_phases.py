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
    if kind == "boiling" and model in ("eulerian", "multi-fluid"):
        values["mp/boiling-model?"] = "#t"
        values["domains"] = values["domains"].replace("(mass-transfer ",
            "(heat-coeff (gas water (two-resistance))) (mass-transfer ")
    return cfg, values


def rpi_case():
    cfg, values = interaction("boiling", "multi-fluid")
    values["mp/boiling/rpi-model?"] = "#t"
    values["domains"] = values["domains"].replace(
        "(evap-cond-model-option (evap-cond-lee . #f))",
        "(bubble-departure-diameter (tolubinski-kostanchuk . #f)) "
        "(bubble-departure-frequency (cole . #f)) "
        "(nucleate-site-density (lemmert-chawla . #f)) "
        "(area-influence-coeff (delvalle-kenning . #f))",
    )
    return cfg, values


def test_active_rpi():
    cfg, values = rpi_case()
    blocked = []
    checked = phases.phases(cfg, values, blocked)
    assert not blocked and checked["rpi"] and checked["liquid"] == "water"
    assert checked["wall_laws"]["bubble-departure-frequency"] == "cole"
    assert checked["wall_heat"] == "two-resistance"
    values["mp/boiling-model?"] = "#f"
    phases.phases(cfg, values, blocked)
    assert "wall-boiling-switch-inactive" in blocked


@pytest.mark.parametrize(("before", "after", "reason"), [
    ("two-resistance", "none", "wall-boiling-needs-interphase-heat-exchange"),
    ("gas water", "gas other", "wall-boiling-needs-interphase-heat-exchange"),
    ("nucleate-site-density", "unrelated", "rpi-missing-nucleate-site-density"),
    ("cole", "none", "rpi-missing-bubble-departure-frequency"),
])
def test_unconfirmed_rpi_input_blocks_the_solver(before, after, reason):
    cfg, values = rpi_case()
    values["domains"] = values["domains"].replace(before, after)
    blocked = []
    phases.phases(cfg, values, blocked)
    assert reason in blocked


def test_rpi_face_sums_match_tui_and_withhold_mismatch(tmp_path):
    import h5py

    case, data = tmp_path / "input.cas.h5", tmp_path / "input.dat.h5"
    with h5py.File(case, "w") as cf, h5py.File(data, "w") as df:
        topo = cf.create_group("meshes/1/faces/zoneTopology")
        topo["id"], topo["minId"], topo["maxId"] = [5, 4, 1], [4, 2, 1], [6, 3, 1]
        group = df.create_group("results/1/phase-1/faces")
        for i, code in enumerate(fields._WALL_RATES.values()):
            for lo,hi in ((2,2),(3,6)):
                ds = group.create_dataset(code+"/"+str(lo), data=np.full(hi-lo+1, float(i+1)))
                ds.attrs["minId"], ds.attrs["maxId"] = lo, hi
    info = {"dimension":3, "faceCount":6, "phases":{"rpi":True},
            "zones":[{"kind":"wall","name":"heater","id":4},{"kind":"wall","name":"side","id":5}]}
    values=fields.rpi_walls(case,data,info,{"heater":20.0,"side":30.0})
    assert values["heater"]["rpi_status"] == "verified"
    assert values["heater"]["rpi_evaporation_w"] == 2
    assert values["side"]["rpi_quenching_w"] == 6
    values=fields.rpi_walls(case,data,info,{"heater":40.0})
    assert values["heater"]["rpi_status"] == "mismatch"
    assert "rpi_evaporation_w" not in values["heater"]
    assert values["side"]["rpi_status"] == "unavailable"
    assert fields.rpi_walls(case,data,{**info,"dimension":2},{})=={}
    with h5py.File(data,"r+") as f:
        f["results/1/phase-1/faces/SV_EVAP_FLUX/3"].attrs["minId"]=2
    with pytest.raises(ValueError, match="face array"):
        fields.rpi_walls(case,data,info,{})


def test_eulerian_ports_verify_phase_heading_and_do_not_report_missing_matter():
    from fluent_cfd.casework import evidence, journal

    cfg, settings = rpi_case()
    info = {"phases": phases.phases(cfg, settings, []),
            "zones": [{"name": "enter", "kind": "velocity-inlet"}]}
    batch = journal._reports(info)
    assert not any("mixture temperature" in command for command in batch)
    assert sum("temperature no" in command for command in batch) == 2
    text = """     mixture
     Area-Weighted Average
     Static Pressure [Pa]
     ----- -----
     enter  1250.3
     water
     Mass-Weighted Average
     Static Temperature [K]
     ----- -----
     enter   372
     gas
     Mass-Weighted Average
     Static Temperature [K]
     ----- -----
     enter   0
"""
    masses = [{"enter":1}, {"enter":1}, {"enter":0}]
    args = info, masses, ["enter"]
    out = evidence._eulerian_ports(text, *args)
    assert out["pressure_pa"]["enter"] == 1250.3
    assert out["liquid_temperature_k"]["enter"] == 372
    assert not out["vapor_temperature_k"]
    with pytest.raises(ValueError, match="surface report"):
        evidence._eulerian_ports(text.replace("gas", "mist"), *args)
    with pytest.raises(ValueError, match="Duplicate surface report"):
        evidence._eulerian_ports(text+text, *args)
    masses[-1]["enter"] = 0.05
    with pytest.raises(ValueError, match="Nonpositive"):
        evidence._eulerian_ports(text, *args)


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
    # A report can be opened on a different host. Only the solver host is a valid denominator.
    monkeypatch.setattr("psutil.cpu_count", lambda: 64)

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
    result = support._snapshot(tmp_path, host_cpus=4)
    assert result["sampled_cpu_cores"] == 1.0
    assert result["sampled_cpu_percent_host"] == 25.0
    unknown = support._snapshot(tmp_path)
    assert unknown["sampled_cpu_cores"] == 1.0
    assert unknown["sampled_cpu_percent_host"] is None
    assert result["sampled_rss_bytes"] == 80
