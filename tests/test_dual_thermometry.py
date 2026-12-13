"""Unit and source evidence cannot be interchanged across time intervals."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from fluent_cfd.config.loader import load_config
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitor import _sections
from fluent_cfd.monitoring.collector import _reports
from fluent_cfd.monitoring.thermometry import paired_temperature, storage_reading
from fluent_cfd.monitoring.conservation import _rounding
from fluent_cfd.post.native_reports import native_reports
from fluent_cfd.verification import verified_run
from test_collector import _reports as report_text, setup


def _case(original):
    data=original.model_dump(mode="json")
    data["control"]["bulk_temperature_readback"]="kelvin-celsius"
    return CaseConfig.model_validate(data)


def _both(zones):
    text=report_text(zones)
    origin=text[text.index("> /report/volume-integrals"):]
    origin=origin.replace("[K]\n", "[K]\n----------------- --------------------\n")
    origin+="---------------- --------------------\nNet 302\n"
    celsius=origin.replace("[K]","[C]").replace("Net 302","Net 28.85").replace(" 301\n"," 27.850001\n").replace(" 295\n"," 21.85\n").replace(" 310\n"," 36.85\n")
    return text[:text.index("> /report/volume-integrals")]+"> /define/units temperature c\n"+celsius+"> /define/units temperature k\n"+origin


@pytest.mark.parametrize("k,c",[(293.22661,20.076613),(312.99855,39.84855),(303.03841,29.888413),
                                (268.15,-5.),(273.15,0.)])
def test_paired_native_intervals_and_si_conversion(k,c):
    corrected, bound = paired_temperature(k,c)
    assert abs(corrected-(c+273.15)) <= 1.e-12
    assert _rounding(c)<bound<_rounding(k)
    if c: assert bound==pytest.approx(_rounding(c),abs=3e-13)


@pytest.mark.parametrize("k,c",[(293.22661,20.07662),(313.,313.),(float("inf"),1.),(-1.,-274.15),
                                (290.,float("nan")),(401.,127.85),(True,1.)])
def test_wrong_or_not_more_precise_report_is_not_used(k,c):
    with pytest.raises(ValueError): paired_temperature(k,c)


def test_legacy_canonical_and_new_protocol_are_distinct(setup):
    steady,legacy,zones=setup
    paired=_case(legacy)
    original=json.loads(legacy.canonical())
    assert "bulk_temperature_readback" not in original["control"]
    assert paired.sha256!=legacy.sha256
    assert _reports(_sections(report_text(zones)),zones,legacy.control)["solid_t_bulk"]==301
    sample=_reports(_sections(_both(zones)),zones,paired.control)
    assert sample["solid_t_bulk"]==301 and sample["bulk_c_solid"]==27.850001
    value,uncertainty=storage_reading(sample,"solid",paired.control)
    assert value==301.000001 and uncertainty<5.01e-7
    with pytest.raises(ValueError): storage_reading(sample,"solid",legacy.control)
    with pytest.raises(ValueError): _reports(_sections(_both(zones)),zones,steady.control)
    with pytest.raises(ValueError): _reports(_sections(_both(zones)),zones,legacy.control)
    with pytest.raises(ValueError): _reports(_sections(report_text(zones)),zones,paired.control)


@pytest.mark.parametrize("before,after",[
    ("temperature c\n","temperature k\n"), ("temperature k\n","temperature c\n"),
    ("[C]","[K]"),("27.850001","27.85001"),("36.85","310"),(" 295\n"," 296\n"),
    ("> /define/units temperature k\n",""), ("> /define/units temperature c\n",""),
    ("temperature c\n","temperature c\n> /solve/iterate 1\n"),
    ("temperature k\n","temperature k\nnot a controlled display-unit acknowledgement\n"),
    ("Net 28.85","Net 28.851"), ("Net 302","Net 301"),
    ("Net 302","Net 302\nrenamed-hot 310 extra"), ("Net 302","Net 302\nNet 302"),
    ("[C]\n","[C]\nStatic Temperature [K]\n"), ("[K]\n-----------------", "[K]\nStatic Temperature [C]\n-----------------"),
    ("Net 28.85","Net 28.85 extra"), ("Net 302",""), ("Net 302","renamed-hot 302"),
    (" 21.85\n"," nan\n"),(" 301\n"," 301\nunknown_solid 300\n> /define/units temperature c\n"),
])
def test_dual_temperature_reports_fail_closed_on_mismatch(setup,before,after):
    _,legacy,zones=setup
    sample=_both(zones)
    assert before in sample
    with pytest.raises(ValueError):
        _reports(_sections(sample.replace(before,after,1)),zones,_case(legacy).control)


def test_verified_window_sha_preserved():
    path=Path(__file__).resolve().parents[1]/"examples/double_pipe_transient_window.yaml"
    case=load_config(path)
    assert case.control.bulk_temperature_readback=="kelvin"
    assert case.sha256=="50edd9a8d8ecd5a1b05bce422df7ff684fa65ea131d66f44747d1cb316501188"
    assert json.loads(_case(case).canonical())["control"]["bulk_temperature_readback"]=="kelvin-celsius"


def test_two_unit_native_evidence_replay():
    folder=os.getenv("FLUENT_CFD_PAIRED_12")
    if not folder: pytest.skip("Provide the opt-in 12-step V221 paired-temperature G4")
    run=verified_run(Path(folder))
    assert run.g3["passed"] and run.g4["passed"] and len(run.samples)==12
    for row in [*run.samples,run.g4["sample"]]:
        for domain in ("hot","cold","solid"):
            value,error=storage_reading(row,domain,run.case.control)
            assert 293.<value<314. and 0<error<5.01e-7
    native=native_reports(run)
    assert native["passed"]
    for phase in ("solve","reopen"):
        for domain in ("hot","cold","solid"):
            fields=native[phase]["fields"]
            c,k=fields["bulk_c_"+domain],fields[domain+"_t_bulk"]
            assert c["unit"]=="C" and k["unit"]=="K" and c["line"]<k["line"]
            assert paired_temperature(k["value"],c["value"])[1]<5.01e-7

def test_paired_net_requires_independent_native_zone_volumes(setup):
    _, legacy, zones = setup
    control = _case(legacy).control
    volumes = {k:1.e-6 for k in ("hot","cold","solid")}
    assert _reports(_sections(_both(zones)), zones, control, volumes_m3=volumes)["hot_t_bulk"] == 310
    # The two wrong totals agree across units and are within the component range.
    bad = _both(zones).replace("Net 302", "Net 303").replace("Net 28.85", "Net 29.85")
    with pytest.raises(ValueError, match="volume-weighted Net"):
        _reports(_sections(bad), zones, control, volumes_m3=volumes)
    with pytest.raises(ValueError, match="audited volume"):
        _reports(_sections(_both(zones)), zones, control, volumes_m3={"hot":1.})


def test_external_dual_reference_is_bound_to_both_readbacks(tmp_path, setup):
    from types import SimpleNamespace
    from hashlib import sha256
    from fluent_cfd.post.native_reports import _reference_values
    _, legacy, zones = setup
    case = _case(legacy)
    run = SimpleNamespace(folder=tmp_path/"original", case=case, zones=zones,
             manifest={"evidence":{}}, setup={"geometry":{"volumes_m3":{d:1.e-6 for d in ("hot","cold","solid")}}},
             samples=[{"hot_m_in":.2}], g4={"sample":{"hot_m_in":.2}})
    ref = tmp_path/"native.trn"
    evidence = {"case_sha256":case.sha256, "mesh_sha256":case.mesh.sha256, "method":"native-report",
                "evidence":{"path":str(ref),"description":"Synthetic independent dual readback."}}
    for units, text in ((True,_both(zones)), (False,report_text(zones))):
        ref.write_bytes(text.encode())
        evidence["evidence"]["sha256"] = sha256(ref.read_bytes()).hexdigest()
        if units:
            values = _reference_values(run,evidence)
            assert values["bulk_c_solid"] == {"value":27.850001, "unit":"C"}
            assert values["hot_t_bulk"] == {"value":310., "unit":"K"}
            assert {k for k in values if k.startswith("bulk_c_")} == {"bulk_c_hot","bulk_c_cold","bulk_c_solid"}
        else:
            with pytest.raises(ValueError, match="adjacent Celsius"):
                _reference_values(run,evidence)
