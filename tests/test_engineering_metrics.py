"""Offline SI benchmarks and V221 short-channel regression measurements."""
import json
from math import log, pi

import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring.quantities import quantities
from fluent_cfd.post.definitions import engineering_metrics
from fluent_cfd.post.thermal import log_mean


@pytest.fixture
def benchmark():
    # Analytic fully developed circular-pipe identities on the two sides.
    # The prescribed thermal test uses a linear bulk profile and uniform flux.
    # It checks definitions, not the coupled field solution of a real exchanger.
    raw = upgrade_v1().model_dump(mode="json")
    raw["materials"]["fluid"].update(density_kg_m3=1000, specific_heat_j_kg_k=4000,
        dynamic_viscosity_pa_s=.001, thermal_conductivity_w_m_k=.5, fluent_name="test-liquid",
        source="Analytic benchmark")
    area, wetted = pi * .01**2 / 4, pi * .01
    for side in ("hot", "cold"):
        raw[side].update(inlet_area_m2=area, hydraulic_diameter_m=.01, flow_length_m=1)
    case = CaseConfig.model_validate(raw)
    geometry = {"passed": True, "inlet_area_m2": {"hot": area, "cold": area},
                "wall_area_m2": {"hot": wetted, "cold": wetted}}
    # Δp = 32 μ L u/D² = 16 Pa.  m = π/800 kg/s.  C = 5π W/K.
    # Nu = 48/11, so Twall - Tbulk has magnitude 55/24 K.
    row = {"solid_t_bulk": 303.15}
    for s, inlet, sign in (("hot", 313.15, -1), ("cold", 293.15, 1)):
        row.update({f"{s}_m_in": pi / 800, f"{s}_m_out": -pi / 800,
                    f"{s}_t_in": inlet, f"{s}_t_out": inlet + sign,
                    f"{s}_p_in": 16., f"{s}_p_out": 0., f"{s}_t_bulk": inlet + .7 * sign,
                    f"{s}_t_wall": inlet + sign * (.5 + 55 / 24),
                    f"{s}_q_wall": sign * 5 * pi, f"{s}_e_in": -sign * 5 * pi, f"{s}_e_out": 0.})
    return case, quantities(row, case), geometry


def test_pipe_poiseuille_and_uniform_heat_flux_definitions(benchmark):
    result = engineering_metrics(*benchmark)
    for side in ("hot", "cold"):
        h = result[side]
        assert h["re"] == pytest.approx(500)
        assert h["pr"] == pytest.approx(8)
        assert h["darcy_apparent"] == pytest.approx(64 / 500)
        assert h["nu_effective"] == pytest.approx(48 / 11)
        assert h["h_effective_w_m2_k"] == pytest.approx(2400 / 11)
        assert h["capacity_rate_w_k"] == pytest.approx(5 * pi)
        assert h["q_adv_w"] == pytest.approx(5 * pi)
        assert h["duty_w"] == pytest.approx(5 * pi)
        assert h["unavailable"] == {}
    assert result["hot"]["q_wall_w"] < 0 < result["cold"]["q_wall_w"]
    assert result["hot"]["t_reference_k"] == pytest.approx(312.65)
    assert result["units"]["ua"] == "W/K"
    ex = result["exchanger"]
    assert ex["lmtd_k"] == pytest.approx(2 / log(20 / 18))
    assert ex["ua_w_k"] == pytest.approx(5 * pi * log(20 / 18) / 2)
    assert ex["q_max_w"] == pytest.approx(100 * pi)
    assert ex["effectiveness"] == pytest.approx(.05)
    assert ex["capacity_ratio"] == 1
    json.dumps(result, allow_nan=False)


def test_equal_counterflow_end_differences_crossflow_and_small_drives(benchmark):
    case, metrics, geometry = benchmark
    raw = case.model_dump(mode="json")
    raw["cold"]["axis"] = "-z"
    raw["physics"]["arrangement"] = "counter-current"
    result = engineering_metrics(CaseConfig.model_validate(raw), metrics, geometry)
    assert result["exchanger"]["lmtd_k"] == pytest.approx(19)
    assert log_mean(19, 19.000000001) == pytest.approx(19.0000000005, abs=1e-12)
    with pytest.raises(ValueError):
        log_mean(1, 0)
    raw["cold"]["axis"] = "+x"
    raw["physics"]["arrangement"] = "cross-flow"
    metrics["hot_t_wall_k"] = 312.649999
    result = engineering_metrics(CaseConfig.model_validate(raw), metrics, geometry)
    assert result["exchanger"]["lmtd_k"] is result["exchanger"]["ua_w_k"] is None
    assert result["exchanger"]["unavailable"]["lmtd_k"].startswith("cross_flow")
    assert result["hot"]["h_effective_w_m2_k"] is result["hot"]["nu_effective"] is None
    assert result["cold"]["nu_effective"] is not None


def test_missing_geometry_scales_never_inferred_from_port_or_wall_area(benchmark):
    case, metrics, geometry = benchmark
    raw = case.model_dump(mode="json")
    raw["hot"].update(hydraulic_diameter_m=None, flow_length_m=None)
    raw["cold"].update(flow_length_m=None)
    result = engineering_metrics(CaseConfig.model_validate(raw), metrics, geometry)
    assert result["hot"]["re"] is result["hot"]["nu_effective"] is result["hot"]["darcy_apparent"] is None
    assert result["hot"]["h_effective_w_m2_k"] > 0
    assert result["cold"]["re"] == pytest.approx(500)
    assert result["cold"]["unavailable"]["darcy_apparent"] == "missing_flow_length"


def test_cold_capacity_limit_and_distinct_wetted_areas(benchmark):
    case, metrics, geometry = benchmark
    raw = case.model_dump(mode="json")
    raw["cold"]["inlet_area_m2"] /= 2
    geometry["inlet_area_m2"]["cold"] /= 2
    geometry["wall_area_m2"]["cold"] *= 2
    metrics["cold_m_in_kg_s"] /= 2
    metrics["cold_m_out_kg_s"] /= 2
    metrics["cold_t_out_k"] += 1
    metrics["cold_t_wall_k"] += .5
    result = engineering_metrics(CaseConfig.model_validate(raw), metrics, geometry)
    ex = result["exchanger"]
    assert ex["capacity_ratio"] == pytest.approx(.5)
    assert ex["effectiveness"] == pytest.approx(.1)
    assert result["cold"]["h_effective_w_m2_k"] == pytest.approx(result["hot"]["h_effective_w_m2_k"] / 2)


def test_short_channel_native_wall_and_port_recovery_remain_separate():
    # Measurements from accepted MC-CHT 400-iteration V221 G3 and its measured areas.
    raw = upgrade_v1().model_dump(mode="json")
    raw["criteria"]["advective_check"] = "diagnostic"
    for side in ("hot", "cold"):
        raw[side].update(inlet_area_m2=1.44e-6, hydraulic_diameter_m=None, flow_length_m=.00024)
    case = CaseConfig.model_validate(raw)
    geometry = {"wall_area_m2": dict.fromkeys(("hot", "cold"), 2.88e-7),
                "inlet_area_m2": dict.fromkeys(("hot", "cold"), 1.44e-6)}
    row = {"hot_t_in": 313.15, "hot_t_out": 312.9947, "hot_t_wall": 303.26125, "hot_t_bulk": 312.9014,
           "hot_p_in": 1.2551652, "hot_p_out": 0, "hot_q_wall": -.050148575,
           "hot_e_in": 4.5119026, "hot_e_out": -4.4617541, "hot_m_in": 7.18704e-5, "hot_m_out": -7.18704e-5,
           "cold_t_in": 293.15, "cold_t_out": 293.3051, "cold_t_wall": 303.10639, "cold_t_bulk": 293.40506,
           "cold_p_in": .61379811, "cold_p_out": 0, "cold_q_wall": .050148575,
           "cold_e_in": -1.5063423, "cold_e_out": 1.4561937, "cold_m_in": 7.18704e-5, "cold_m_out": -7.18704e-5,
           "solid_t_bulk": 303.18382}
    metrics = quantities(row, case)
    result = engineering_metrics(case, metrics, geometry)
    assert result["hot"]["wall_duty_mismatch"] == pytest.approx(.0692202)
    assert result["cold"]["wall_duty_mismatch"] == pytest.approx(.07041889)
    assert result["hot"]["h_effective_w_m2_k"] == pytest.approx(17747.95859)
    assert result["cold"]["h_effective_w_m2_k"] == pytest.approx(17626.25941)
    assert result["exchanger"]["effectiveness"] == pytest.approx(.007765)
    assert result["exchanger"]["wall_duty_over_q_max"] == pytest.approx(.008342467)
    assert result["exchanger"]["ua_w_k"] == pytest.approx(.00252709009)
    raw["criteria"]["advective_check"] = "required"
    with pytest.raises(ValueError, match="advective heat"):
        engineering_metrics(CaseConfig.model_validate(raw), metrics, geometry)


@pytest.mark.parametrize(("field", "bad"), [
    ("hot_q_wall_w", 5 * pi), ("hot_q_adv_w", 4 * pi), ("cold_q_ports_w", 5 * pi),
    ("hot_q_ports_w", 55 * pi),
    ("cold_m_out_kg_s", 1), ("hot_m_in_kg_s", 0), ("cold_dp_pa", -1),
    ("hot_t_wall_k", float("nan")), ("hot_t_out_k", 313.149999), ("hot_t_in_k", True),
])
def test_rejects_wrong_sign_stale_metrics_and_nonfinite_inputs(benchmark, field, bad):
    case, metrics, geometry = benchmark
    with pytest.raises(ValueError):
        engineering_metrics(case, {**metrics, field: bad}, geometry)


@pytest.mark.parametrize(("key", "bad"), [("wall_area_m2", 0), ("inlet_area_m2", 78.54),
                                           ("wall_area_m2", float("inf"))])
def test_measured_si_areas_required(benchmark, key, bad):
    case, metrics, geometry = benchmark
    geometry[key]["hot"] = bad
    with pytest.raises(ValueError):
        engineering_metrics(case, metrics, geometry)
    del geometry[key]
    with pytest.raises(ValueError):
        engineering_metrics(case, metrics, geometry)


def test_no_transient_or_variable_property_substitution(benchmark):
    case, metrics, geometry = benchmark
    raw = case.model_dump(mode="json")
    raw["control"] = {"mode": "transient", "scheme": "first-order-implicit", "time_step_s": .001,
                      "steps": 5, "inner_iterations": 50}
    with pytest.raises(ValueError, match="steady"):
        engineering_metrics(CaseConfig.model_validate(raw), metrics, geometry)
    raw = case.model_dump(mode="json")
    raw["materials"]["fluid"]["specific_heat_j_kg_k"] = {
        "temperature_k": [280, 330], "values": [4200, 4180]}
    with pytest.raises(ValueError, match="temperature-dependent"):
        engineering_metrics(CaseConfig.model_validate(raw), metrics, geometry)
