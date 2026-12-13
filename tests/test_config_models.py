import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from fluent_cfd.config.migrations import differences, upgrade_v1
from fluent_cfd.config.models import CaseConfig

V1 = Path(__file__).parents[1] / "examples" / "double_pipe_cht.json"


def test_verified_legacy_upgrade_and_canonical_identity():
    before = V1.read_bytes()
    upgraded = upgrade_v1(V1)
    assert V1.read_bytes() == before
    assert upgraded == upgrade_v1()
    assert upgraded.sha256 == hashlib.sha256(upgraded.canonical()).hexdigest()
    assert CaseConfig.model_validate_json(upgraded.canonical()) == upgraded
    assert upgraded.control.total == 1000
    assert upgraded.cold.hydraulic_diameter_m == .006
    assert upgraded.zones.insulated == ("walls_annulus_fluid", "exterior:tube_wall")
    assert upgraded.criteria.stability_samples == 6
    assert not differences(upgraded, upgrade_v1())
    assert CaseConfig.model_json_schema()["additionalProperties"] is False
    with pytest.raises(ValidationError):
        upgraded.control.report_every = 1


@pytest.mark.parametrize("path,value", [
    ("units","mm"), ("schema_version","3"), ("name","bad\njournal"), ("purpose","simulate"),
    ("mesh.sha256","x"), ("mesh.cell_count",True), ("mesh.extents_m.x",[1,0]),
    ("mesh.extents_m.z",[0, float("inf")]), ("mesh.min_orthogonal_quality",1.1),
    ("control.mode","other"), ("control.report_every",0), ("control.report_every",4.1),
    ("control.first_order_iterations",-1), ("control.first_order_iterations",101),
    ("control.second_order_iterations","300"), ("control.checkpoint_every",35),
    ("hot.inlet_velocity_m_s",True), ("hot.outlet_gauge_pressure_pa",float("nan")),
    ("hot.inlet_temperature_k",0), ("cold.hydraulic_diameter_m",0), ("cold.axis","X"),
    ("physics.energy","true"), ("physics.gravity",0), ("physics.unwanted",None),
    ("numerics.coupling","?"), ("zones.hot.inlet","inlet ()"), ("criteria.residuals.energy",-1),
    ("criteria.stability_samples",2), ("materials.fluid.density_kg_m3",True),
])
def test_invalid_fields(path,value):
    raw = upgrade_v1().model_dump(mode="json")
    p = raw
    keys = path.split(".")
    for k in keys[:-1]:
        p = p[k]
    p[keys[-1]] = value
    with pytest.raises(ValidationError):
        CaseConfig.model_validate(raw)


def test_time_and_diff():
    case = upgrade_v1()
    raw = case.model_dump(mode="json")
    raw["control"] = {"mode":"transient", "scheme":"first-order-implicit",
                      "time_step_s":.001, "steps":3, "inner_iterations":20}
    t = CaseConfig.model_validate(raw)
    assert t.control.duration_s == pytest.approx(.003)
    assert any(x["field"] == "control.steps" and x["change"] == "added" for x in differences(case,t))
    for key, invalid in [("steps",False), ("time_step_s",0), ("time_step_s",1e308),
                         ("inner_iterations",0), ("report_every",2), ("checkpoint_every",4)]:
        with pytest.raises(ValueError):
            CaseConfig.model_validate(dict(raw, control=dict(raw["control"], **{key:invalid})))


def test_cannot_assign_v1_defaults_to_a_modified_case(tmp_path):
    data = json.loads(V1.read_text())
    data["hot"]["inlet_velocity_m_s"] = .1
    legacy = tmp_path/"case.json"
    legacy.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        upgrade_v1(legacy)
