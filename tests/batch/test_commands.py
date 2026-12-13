import json
from pathlib import Path

import pytest

import auto_cfd
from fluent_cfd.batch.parameters import parse_parameter_table

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"


def invoke(*args):
    return auto_cfd.invoke(auto_cfd.parser().parse_args(["batch", *map(str,args)]))


def gen(path, method, *opts):
    return invoke("design","--case",EXAMPLES/"mc_cht.yaml","--space",EXAMPLES/"mc_velocity_space.json",
                  "--method",method,"--output",path,*opts)


@pytest.mark.parametrize("method,options,n", [
    ("grid", ["--levels",4,5], 20),
    ("grid", ["--levels",3], 9),
    ("sobol",["--count",16,"--seed",0],16),
    ("lhs",["--count",10,"--seed",7],10),
    ("morris",["--levels",8,"--seed",4,"--count",4],12),
])
def test_cli_design_is_replayable(tmp_path, method, options, n):
    if method in ("lhs","sobol"):
        pytest.importorskip("scipy")
    out = tmp_path/"design"
    first = gen(out,method,*options)
    assert first["count"] == n and first["solver_started"] is False
    pars, rows = parse_parameter_table((out/"table.json").read_bytes())
    assert len(pars)==2 and len(rows)==n
    receipt = json.loads((out/"design-receipt.json").read_bytes())
    assert len(set(receipt["case_sha256"])) == n
    other = tmp_path/"replay"
    gen(other,method,*options)
    for file in out.iterdir():
        assert file.read_bytes() == (other/file.name).read_bytes()
    with pytest.raises(FileExistsError):
        gen(out,method,*options)


@pytest.mark.parametrize("method,options", [
    ("grid", []), ("grid",["--levels",2,"--seed",7]), ("grid",["--levels",1,2,2]),
    ("sobol",["--count",5,"--seed",2]), ("lhs",["--levels",3]), ("lhs",["--count",4]),
    ("morris",["--levels",3,"--seed",4,"--count",3]), ("morris",["--count",2]),
])
def test_cli_design_rejects_invalid_requests_without_solver(tmp_path, method, options):
    path = tmp_path / "reject"
    with pytest.raises(ValueError):
        gen(path,method,*options)
    assert not path.exists()


def test_controlled_stop_is_not_a_failed_command(monkeypatch,capsys):
    monkeypatch.setattr(auto_cfd, "invoke", lambda args:{"status":"paused","counts":{"passed":2}})
    assert auto_cfd.main(["batch","run","queue"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "paused"


def test_blocked_queue_is_not_success(monkeypatch,capsys):
    monkeypatch.setattr(auto_cfd,"invoke",lambda args:{"status":"blocked","reason":"slot_busy"})
    assert auto_cfd.main(["batch","run","queue"]) == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "slot_busy"
