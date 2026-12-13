from pathlib import Path
import json
import os
import pytest

import auto_cfd
from fluent_cfd.adapters import v221_cht
from fluent_cfd.config.loader import load_config
from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.physics.solution_plan import (bind_inventory, is_second_order, segments)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_fixed_steady_exact_switch():
    c = upgrade_v1()
    z = c.zones.model_dump(mode="json")
    part, = segments(c)
    assert not is_second_order(c, 100) and is_second_order(c, 110)
    jou = v221_cht.solve(c, z, part)
    assert jou.count("/solve/iterate 10") == jou.count("/report/fluxes/heat-transfer") == 100
    assert jou.split("/solve/set/discretization-scheme/mom 1")[0].count("/solve/iterate 10") == 10
    assert "dual-time" not in jou and jou.count("/report/summary no") == 1
    assert "under-relaxation" not in v221_cht.setup(c, z, "fluent_msh")


def test_transient_time_and_order():
    c = load_config(EXAMPLES / "double_pipe_transient.yaml")
    z = c.zones.model_dump(mode="json")
    part, = segments(c)
    assert is_second_order(c, 0)
    jou = v221_cht.solve(c, z, part)
    assert jou.count(f"/solve/dual-time-iterate 1 {c.control.inner_iterations}") == c.control.steps
    assert jou.count("CFD_TIME") == c.control.steps and "/solve/iterate " not in jou
    setup = v221_cht.setup(c, z, "fluent_msh")
    assert f"/solve/set/time-step {c.control.time_step_s}" in setup
    assert "/solve/set/discretization-scheme/mom 1" in setup
    assert "/solve/iterate" not in v221_cht.reopen(c,z)


def test_invalid_zone_never_reaches_tui():
    c = upgrade_v1()
    z = c.zones.model_dump(mode="json")
    z["hot"]["inlet"] = "a\n/exit yes"
    with pytest.raises(ValueError):
        v221_cht.reports(z)
    z["hot"]["inlet"] = {"aliases":["port"]}
    with pytest.raises(ValueError):
        v221_cht.setup(c, z, "fluent_msh")


def test_checkpoint_intervals():
    raw = upgrade_v1().model_dump(mode="json")
    raw["control"]["checkpoint_every"] = 300
    case = CaseConfig.model_validate(raw)
    parts = segments(case)
    assert [(p.start, p.stop) for p in parts] == [(0,300),(300,600),(600,900),(900,1000)]
    assert all(p.target == q.source for p,q in zip(parts,parts[1:]))
    assert parts[-1].target == "results/final"
    assert sum(v221_cht.solve(case,raw["zones"],p).count("scheme/mom 1") for p in parts) == 1


def test_config_roundtrip_cli(tmp_path, capsys):
    source = EXAMPLES / "double_pipe_cht.json"
    original = source.read_bytes()
    dest = tmp_path/"resolved.json"
    assert auto_cfd.main(["config","migrate",str(source),"--output",str(dest)]) == 0
    migrated = json.loads(capsys.readouterr().out)
    assert migrated["case_sha256"] == upgrade_v1().sha256 and original == source.read_bytes()
    assert auto_cfd.main(["config","diff",str(dest),str(source.with_suffix(".yaml"))]) == 0
    assert json.loads(capsys.readouterr().out)["changes"] == []
    assert auto_cfd.main(["config","migrate",str(source),"--output",str(dest)]) == 1
    assert auto_cfd.main(["config","schema","--output",str(tmp_path/"schema.json")]) == 0
    assert "mesh" in json.loads((tmp_path/"schema.json").read_text())["required"]


def test_simulation_blocks_invalid_config_before_native(tmp_path, monkeypatch, capsys):
    from fluent_cfd import simulation
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema_version: v1\n")
    monkeypatch.setattr(simulation, "select_fluent", lambda *a: pytest.fail("must not resolve launcher"))
    assert auto_cfd.main(["simulate", "--case", str(bad), "--mesh", "x", "--out-root", str(tmp_path)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["failed_stage"]=="G0" and out["status"]=="failed" and (Path(out["directory"])/"failure.json").is_file()


@pytest.mark.skipif(not os.getenv("FLUENT_CFD_MC_RUN"), reason="native MC fixture not supplied")
def test_real_inventory_and_wrong_periodicity():
    path = Path(os.environ["FLUENT_CFD_MC_RUN"])
    mesh = json.loads((path / "mesh-audit.json").read_text())["mesh"]
    c = load_config(EXAMPLES / "mc_cht.yaml")
    assert bind_inventory(c,mesh)["periodic"] == ["cold_span_minus"]
    mesh["periodic_readback"]["translation_m"][1] = -.0012
    with pytest.raises(ValueError):
        bind_inventory(c,mesh)
    mesh["cell_count"] = 1
    with pytest.raises(ValueError, match="cell count"):
        bind_inventory(c,mesh)
