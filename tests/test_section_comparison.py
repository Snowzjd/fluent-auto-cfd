import os
from pathlib import Path

import pytest

from fluent_cfd.post.sections import _commands, _parse, _REPORTS, replay_sections


def record():
    plan = {"name":"cfd-section-hot-001", "cell":"inner_fluid", "axis":"+z", "coordinate_m":.0105,
            "offline":{"area_m2":5.01847765e-5,"t_area_k":311.30839,"p_area_pa":.44338932,
                       "mass_flow_kg_s":.0025046897,"t_mass_forward_k":312.54226}}
    commands = list(_commands(plan))
    rows = ["> " + commands[0].replace(" () 0.0105", " ()range [0, 0.02]\n 0.0105")]
    for cmd, (_, _, label, unit, key) in zip(commands[1:], _REPORTS):
        rows.append(f"> {cmd}\n {label}      [{unit}]\n------ -----\n  {plan['name']}    {plan['offline'][key]}")
    return plan, "\n\n".join(rows) + "\n\n> /exit"


def test_native_command_sequence_and_precision():
    plan, text = record()
    assert _parse(text, [plan])[0]["passed"]
    assert not _parse(text.replace("311.30839","311.32000"), [plan])[0]["passed"]
    assert not _parse(text.replace("0.44338932","0.4444"), [plan])[0]["passed"]


@pytest.mark.parametrize("old,new", [
    ("inner_fluid","annulus_fluid"), ("Static Temperature","Wall Temperature"), ("[kg/s]","[m^3/s]"),
    ("311.30839","nan"), ("0.0105","0.015"), ("0.44338932","0.44\ncfd-section-hot-001 0.44"),
    ("temperature no","pressure no"), ("mass-flow-rate","xxx"), ("0.0025046897","1e999"),
])
def test_reject_incomplete_or_inconsistent_native_echo(old, new):
    plan, text = record()
    assert old in text
    with pytest.raises(ValueError):
        _parse(text.replace(old,new), [plan])


@pytest.mark.parametrize("name,count", [("DP",50),("MC",40)])
def test_live_section_replay(name, count):
    source = os.getenv("FLUENT_CFD_"+name+"_RUN")
    folder = os.getenv("FLUENT_CFD_SECTIONS")
    if not (source and folder):
        pytest.skip("Supply section comparison evidence to replay")
    result = replay_sections(Path(source),Path(folder)/(name.lower()+"-01"))
    assert result["passed"] and result["values_checked"] == count
    assert all(0 <= row["max_fraction_of_tolerance"] <= 1 for row in result["maxima"].values())
