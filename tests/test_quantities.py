import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring.quantities import quantities


@pytest.fixture
def case():
    return upgrade_v1()


@pytest.fixture
def sample():
    # The signed fluxes and port measurements are from the 1000-iteration
    # double-pipe regression reopen. Wall and bulk temperatures are fixtures.
    return {
        "iteration": 1000,
        "hot_m_in": 0.0025047222,
        "hot_m_out": -0.0025047222,
        "hot_e_in": 157.14301,
        "hot_e_out": -148.28067,
        "hot_p_in": 1.4820805,
        "hot_p_out": 0.0,
        "hot_t_in": 313.15,
        "hot_t_out": 312.30601,
        "hot_q_wall": -8.8623471,
        "hot_t_wall": 305.0,
        "hot_t_bulk": 312.5,
        "cold_m_in": 0.0061052603,
        "cold_m_out": -0.0061052603,
        "cold_e_in": -127.68048,
        "cold_e_out": 118.81813,
        "cold_p_in": 2.1711219,
        "cold_p_out": 0.0,
        "cold_t_in": 293.15,
        "cold_t_out": 293.49634,
        "cold_q_wall": 8.8623471,
        "cold_t_wall": 304.0,
        "cold_t_bulk": 293.4,
        "solid_t_bulk": 304.5,
    }


def test_double_pipe_pressure_flow_temperature_and_heat(case, sample):
    result = quantities(sample, case)
    assert result == pytest.approx({
        "hot_dp_pa": 1.4820805,
        "hot_m_in_kg_s": 0.0025047222,
        "hot_m_out_kg_s": -0.0025047222,
        "hot_mass_error": 0,
        "hot_t_in_k": 313.15,
        "hot_t_out_k": 312.30601,
        "hot_t_wall_k": 305,
        "hot_t_bulk_k": 312.5,
        "hot_q_wall_w": -8.8623471,
        "hot_duty_w": 8.8623471,
        "hot_q_adv_w": 8.840582767414803,
        "hot_q_ports_w": 8.86234,
        "cold_dp_pa": 2.1711219,
        "cold_m_in_kg_s": 0.0061052603,
        "cold_m_out_kg_s": -0.0061052603,
        "cold_mass_error": 0,
        "cold_t_in_k": 293.15,
        "cold_t_out_k": 293.49634,
        "cold_t_wall_k": 304,
        "cold_t_bulk_k": 293.4,
        "cold_q_wall_w": 8.8623471,
        "cold_duty_w": 8.8623471,
        "cold_q_adv_w": 8.84282165432691,
        "cold_q_ports_w": -8.86235,
        "solid_t_bulk_k": 304.5,
    })


def test_uses_enthalpy_change_across_cp_knots(case, sample):
    data = case.model_dump(mode="json")
    data["materials"]["fluid"]["specific_heat_j_kg_k"] = {
        "temperature_k": [280, 300, 330], "values": [500, 700, 400],
    }
    variable_cp = CaseConfig.model_validate(data, strict=True)
    sample.update(
        hot_t_in=320, hot_t_out=290, hot_m_in=2, hot_m_out=-3,
        cold_t_in=290, cold_t_out=320, cold_m_in=3, cold_m_out=-2,
    )
    result = quantities(sample, variable_cp)
    assert result["hot_q_adv_w"] == pytest.approx(37_000)
    assert result["cold_q_adv_w"] == pytest.approx(55_500)
    assert result["hot_mass_error"] == pytest.approx(1 / 3)
    assert result["cold_mass_error"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="outside table range"):
        quantities(dict(sample, hot_t_in=335), variable_cp)


def test_wrong_heat_and_flow_directions_are_visible(case, sample):
    sample.update(
        hot_p_in=-1, hot_q_wall=2, hot_t_in=295, hot_t_out=310,
        cold_m_in=-0.03, cold_m_out=0.02, cold_q_wall=-6,
    )
    result = quantities(sample, case)
    assert result["hot_dp_pa"] == -1
    assert result["hot_duty_w"] == -2
    assert result["hot_q_adv_w"] < 0
    assert result["cold_m_in_kg_s"] == -0.03
    assert result["cold_m_out_kg_s"] == 0.02
    assert result["cold_mass_error"] == pytest.approx(1 / 3)
    assert result["cold_duty_w"] == -6
    assert result["cold_q_adv_w"] is None


def test_zero_flow_is_visible_or_rejected(case, sample):
    one_zero = quantities(dict(sample, hot_m_in=0), case)
    assert one_zero["hot_mass_error"] == 1
    assert one_zero["hot_q_adv_w"] is None
    with pytest.raises(ValueError, match="hot inlet and outlet mass rates are both zero"):
        quantities(dict(sample, hot_m_in=0, hot_m_out=0), case)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hot_p_in", True),
        ("hot_m_in", "0.001"),
        ("hot_t_out", float("nan")),
        ("cold_m_out", float("inf")),
        ("cold_e_in", float("-inf")),
        ("solid_t_bulk", 0),
        ("hot_t_wall", -1),
        ("cold_t_bulk", True),
        ("cold_q_wall", None),
    ],
)
def test_invalid_report_input_is_rejected(case, sample, key, value):
    with pytest.raises(ValueError, match=key):
        quantities({**sample, key: value}, case)


def test_missing_native_field_and_nonfinite_derived_field_fail(case, sample):
    sample.pop("hot_t_wall")
    with pytest.raises(ValueError, match="hot_t_wall"):
        quantities(sample, case)
    sample.update(hot_t_wall=300, hot_p_in=1e308, hot_p_out=-1e308)
    with pytest.raises(ValueError, match="hot_dp_pa"):
        quantities(sample, case)
