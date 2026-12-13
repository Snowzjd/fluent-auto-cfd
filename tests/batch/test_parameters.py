import json

import pytest
from pydantic import ValidationError

from fluent_cfd.batch.parameters import MAX_CASES, Parameter, expand_cases, parse_parameter_table
from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig


VEL = "hot.inlet_velocity_m_s"
TEMP = "cold.inlet_temperature_k"
PRESSURE = "cold.outlet_gauge_pressure_pa"


def _param(field, unit, lower, upper):
    return Parameter(field=field, unit=unit, lower=lower, upper=upper)


def test_json_table_expands_to_frozen_cases_and_changes_only_named_inputs():
    base = upgrade_v1()
    original = base.canonical()
    params, rows = parse_parameter_table(json.dumps({
        "parameters": [
            {"field": VEL, "unit": "m/s", "lower": 0.04, "upper": 0.06},
            {"field": TEMP, "unit": "K", "lower": 288, "upper": 299},
        ],
        "rows": [{VEL: 0.04, TEMP: 288}, {TEMP: 299, VEL: 0.06}],
    }))
    first, second = expand_cases(base, params, rows)
    assert (first.hot.inlet_velocity_m_s, second.cold.inlet_temperature_k) == (0.04, 299)
    assert first.name == second.name == base.name
    assert first.cold.backflow_temperature_k == second.cold.backflow_temperature_k == base.cold.backflow_temperature_k
    assert first.cold.initial_temperature_k == second.cold.initial_temperature_k == base.cold.initial_temperature_k
    assert first.mesh == second.mesh == base.mesh
    assert first.criteria == second.criteria == base.criteria
    assert first.control == second.control == base.control
    assert first.materials == second.materials == base.materials
    assert base.canonical() == original
    with pytest.raises(ValidationError, match="frozen"):
        first.cold.inlet_temperature_k = 300
    with pytest.raises(ValidationError, match="frozen"):
        params[0].lower = 0.01


def test_hash_is_deterministic_and_does_not_depend_on_json_key_order():
    base = upgrade_v1()
    params = [_param(VEL, "m/s", 0.04, 0.07), _param(PRESSURE, "Pa", -10, 20)]
    first, = expand_cases(base, params, [{VEL: 0.05, PRESSURE: -0.0}])
    second, = expand_cases(base, params[::-1], [{PRESSURE: 0, VEL: 0.05}])
    assert first.sha256 == second.sha256 == base.sha256
    assert first.canonical() == second.canonical()


@pytest.mark.parametrize(("field", "unit", "lower", "upper"), [
    ("mesh.sha256", "Pa", -1, 1), ("control.time_step_s", "s", 0.1, 1),
    ("materials.fluid.density_kg_m3", "kg/m^3", 980, 1000),
    ("criteria.energy_imbalance", "1", 0.01, 0.1), ("physics.energy", "1", 0.1, 1),
    ("hot.initial_temperature_k", "K", 300, 310),
    (VEL, "mm/s", 1, 2), (TEMP, "C", 20, 30), (PRESSURE, "kPa", 1, 2),
    (VEL, "m/s", 0, 1), (TEMP, "K", 20, 10),
    (PRESSURE, "Pa", 1, 1), (PRESSURE, "Pa", -1e308, 1e308),
    (PRESSURE, "Pa", 1, float("inf")), (VEL, "m/s", "0.04", 0.06),
    (VEL, "m/s", True, 1),
])
def test_bad_parameter_definitions_fail_strictly(field, unit, lower, upper):
    with pytest.raises(ValidationError):
        _param(field, unit, lower, upper)


@pytest.mark.parametrize("rows", [
    [], [{VEL: True}], [{VEL: "0.05"}], [{VEL: float("nan")}], [{VEL: float("inf")}],
    [{VEL: 10**999}], [{VEL: 0.03}], [{VEL: 0.061}], [{}],
    [{VEL: 0.05, "id": "extra"}], [{VEL: 0.05}, {VEL: 0.05}], [{VEL: 0.05}] * (MAX_CASES + 1),
])
def test_row_types_bounds_and_uniqueness(rows):
    with pytest.raises(ValueError):
        expand_cases(upgrade_v1(), [_param(VEL, "m/s", 0.04, 0.06)], rows)


def test_coupled_thermal_and_pressure_rules_apply_to_every_row():
    cold = _param(TEMP, "K", 300, 320)
    with pytest.raises(ValueError, match="Row 2.*hot inlet must be strictly warmer"):
        expand_cases(upgrade_v1(), [cold], [{TEMP: 302}, {TEMP: 315}])
    pressure = _param(PRESSURE, "Pa", -110000, 1000)
    with pytest.raises(ValueError, match="invalid absolute pressure"):
        expand_cases(upgrade_v1(), [pressure], [{PRESSURE: -101325}])
    with pytest.raises(ValueError, match="duplicates"):
        expand_cases(upgrade_v1(), [pressure], [{PRESSURE: +0.0}, {PRESSURE: -0.0}])


def test_non_v221_base_is_rejected_and_transient_control_is_preserved():
    base = upgrade_v1().model_dump(mode="json")
    param = _param(VEL, "m/s", 0.04, 0.06)
    base["physics"]["gravity"] = True
    with pytest.raises(ValueError, match="gravity off"):
        expand_cases(CaseConfig.model_validate(base), [param], [{VEL: 0.04}])
    base["physics"]["gravity"] = False
    base["control"] = {"mode": "transient", "scheme": "first-order-implicit", "time_step_s": 0.001,
                       "steps": 12, "inner_iterations": 25}
    configured = CaseConfig.model_validate(base)
    case, = expand_cases(configured, [param], [{VEL: 0.04}])
    assert case.control == configured.control


@pytest.mark.parametrize("raw", [
    b"[]", b"{\"parameters\": [], \"rows\": [], \"notes\": 0}", b"parameters: []\nrows: []",
    b'{"parameters":[],"parameters":[],"rows":[]}',
    b'{"parameters":[{"field":"hot.inlet_velocity_m_s","unit":"m/s","lower":0.04,"upper":0.06}],'
    b'"rows":[{"hot.inlet_velocity_m_s":0.04,"hot.inlet_velocity_m_s":0.05}]}',
])
def test_parser_rejects_non_json_unknown_fields_and_duplicate_keys(raw):
    with pytest.raises(ValueError):
        parse_parameter_table(raw)


def test_duplicate_parameter_and_unknown_metadata_are_rejected():
    item = _param(VEL, "m/s", 0.04, 0.06)
    with pytest.raises(ValueError, match="more than once"):
        expand_cases(upgrade_v1(), [item, item], [{VEL: 0.05}])
    with pytest.raises(ValidationError, match="extra"):
        Parameter.model_validate(dict(item.model_dump(), units="mm/s"))
