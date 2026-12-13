from pathlib import Path
import hashlib
import json

import pytest

from fluent_cfd.config.loader import expand, load_config, load_source, parse_document
from fluent_cfd.config.migrations import upgrade_v1

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DP = EXAMPLES / "double_pipe_cht.yaml"


def test_template_and_resolved_round_trip(tmp_path):
    case, raw, identity = load_source(DP)
    assert case == upgrade_v1()
    assert identity == hashlib.sha256(DP.read_bytes()).hexdigest()
    assert identity != case.sha256
    for ext, source in ((".yaml", b"\xef\xbb\xbf" + raw + b"\n# ignored\n"), (".json", case.canonical())):
        dest = tmp_path / ("case" + ext)
        dest.write_bytes(source)
        assert load_config(dest).sha256 == case.sha256


def test_template_overrides_are_isolated():
    cfg = parse_document(DP.read_bytes(), DP.suffix)
    raw = json.dumps(cfg)
    cfg["criteria"] = {"residuals": {"energy": 1e-9}}
    fresh = expand(cfg)
    assert fresh.criteria.residuals.continuity == 1e-5
    assert fresh.criteria.residuals.energy == 1e-9
    assert expand(json.loads(raw)) == upgrade_v1()


@pytest.mark.parametrize("body", [
    "x: 1\nx: 2", "a: {x: 1, x: 2}", "3: 42", "extends: self", "include: ../secrets.yml",
    "foo: &foo [1,2]\nx: *foo", "foo: &a {x: abc}\nx: {<<: *a}", "!!python/object:os.system {}",
    "a: !!float '1'", "---\na: 1\n---\nb: 2", "[]", "", "#empty", "a: 1e999",
    "a: " + "["*26 + "0" + "]"*26, pytest.param("a"*1048577, id="too-large"), "a: [1,,2]", "null",
])
def test_refuse_invalid_yaml(body):
    with pytest.raises(ValueError):
        parse_document(body.encode(), ".yaml")


@pytest.mark.parametrize("raw", [b'{"k": 0, "k": 1}', b'{"k": NaN}', b'{"k": Infinity}',
                                 b'{"k": {"x": 2, "x": 3}}', b'{"k": 1e999}', b'{"k": ' + b"["*1000 + b"}"])
def test_refuse_invalid_json(raw):
    with pytest.raises(ValueError):
        parse_document(raw, ".json")


@pytest.mark.parametrize("change", [
    {"template": "../base"}, {"template": ["water-aluminum"]}, {"template": None},
    {"schema_version": "v3"}, {"units": "US"}, {"name": ""}, {"read_journal": "x"},
    {"materials": {"fluid": {"specific_heat_j_kg_k": 1}}}, {"numerics": {"coupling": 99}},
])
def test_reject_unspecified_override(change):
    with pytest.raises(ValueError):
        expand(dict(parse_document(DP.read_bytes(), ".yaml"), **change))


def test_case_sensitive_literals():
    obj = parse_document(b"on: OFF\na: true\nb: 1e-9\nc: 2026-12-13", ".yml")
    assert obj == {"on": "OFF", "a": True, "b": 1e-9, "c": "2026-12-13"}


def test_wrong_file(tmp_path):
    with pytest.raises(ValueError):
        parse_document(b"a: 1", ".txt")
    with pytest.raises(ValueError):
        load_config(tmp_path)
    with pytest.raises(ValueError):
        load_config(tmp_path/"missing.yaml")
