"""Offline native transcript contracts. All numbers and zones are synthetic."""

import pytest

pytest.importorskip("h5py")

from fluent_cfd.casework import evidence, journal, runner
from fluent_cfd.casework.model import Control, Request, resolve

SINGLE = {
    "release": "V221",
    "build": 10213,
    "format": "cff",
    "mode": "steady",
    "energy": False,
    "scheme": 20,
    "pressure_relaxation": 0.3,
    "momentum_relaxation": 0.7,
    "dt": 0.1,
    "inner": 3,
    "dimension": 2,
    "udf": None,
    "phases": None,
    "blocked": [],
    "zones": [
        {"name": "inlet", "kind": "velocity-inlet"},
        {"name": "outlet", "kind": "pressure-outlet"},
        {"name": "inside", "kind": "interior"},
    ],
}
MP = {
    **SINGLE,
    "mode": "transient",
    "energy": True,
    "scheme": 22,
    "phases": {"model": "vof", "liquid_id": 3, "vapor_id": 2, "liquid": "water", "vapor": "steam"},
}


def flow(name="", m=1):
    return f"""
{name}
            Mass Flow Rate         [kg/s]
---------------- --------------------
             inlet       {m}
            outlet       {-m}
            inside       71.00
---------------- --------------------
               Net       0
"""


PRESSURE = """
Area-Weighted Average
Static Pressure [Pa]
-------- ------
inlet  10.2
Area-Weighted Average
Static Pressure [Pa]
-------- ------
outlet 0
"""

HEAT = """
mixture
 Total Heat Transfer Rate [W]
-------- ------
inlet 2.2
outlet -3.3
Net -1.1
"""

TEXT = f"""
CFDW_START 0 0 0.1
CFDW_BEGIN 0 2 1
  iter continuity x-velocity y-velocity time/iter
     5     1e-1       2e-2      5e-5    0:00:01 2
     6     1e-2       2e-3      1e-5    0:00:01 1
     7     1e-3       2e-4      1e-6    0:00:00 0
CFDW_FLUX
{flow()}{PRESSURE}
CFDW_END 0 0 0.1
CFDW_SAVED 0 0 0.1
"""


def parsed(text):
    req = Request(iterations=2, every=2)
    return evidence.parse(
        text,
        SINGLE,
        req,
        resolve(req, SINGLE, has_data=True),
        Control(),
        {"iteration": 5, "time_s": 0.0, "step": 0},
        {"iteration": 7, "time_s": 0.0, "step": 0},
        count=2,
    )


def test_no_duplicate_initial_residual():
    out = parsed(TEXT)
    assert [r["iteration"] for r in out["rows"]] == [6, 7]
    assert out["records"][0]["net_fraction"] == 0
    assert out["records"][0]["pressure_pa"] == {"inlet": 10.2, "outlet": 0.0}


def test_steady_native_short_block_requires_explicit_marker_and_review():
    req = Request(iterations=6, every=3)
    plan = resolve(req, SINGLE, has_data=True)
    first = (
        TEXT.split("CFDW_SAVED")[0]
        .replace("BEGIN 0 2", "BEGIN 0 3")
        .replace("CFDW_FLUX", "!   7 solution is converged\nCFDW_FLUX")
    )
    second = (
        TEXT[TEXT.index("CFDW_BEGIN") :]
        .replace("BEGIN 0 2", "BEGIN 3 3")
        .replace("     7     ", "     9     ")
        .replace("     6     ", "     8     ")
        .replace("CFDW_FLUX", "!  9 solution is converged\nCFDW_FLUX")
    )

    def parse(text):
        return evidence.parse(
            text,
            SINGLE,
            req,
            plan,
            Control(),
            {"iteration": 5, "time_s": 0.0, "step": 0},
            {"iteration": 9, "time_s": 0.0, "step": 0},
            count=6,
        )

    result = parse(first + second)
    assert result["completed"] == 4 and result["native_early_stop"]
    assert runner._review(req, result, None) == "native_early_stop"
    with pytest.raises(ValueError, match="convergence marker"):
        parse(first.replace("!   7", "!   9") + second)
    with pytest.raises(ValueError, match="step order"):
        parse(first + second.replace("BEGIN 3", "BEGIN 2"))


@pytest.mark.parametrize(("delta", "review"), [(1e-12, None), (1e-7, "reconstructed_phase_source")])
def test_rebuilt_phase_source_retains_independent_primary_evidence(monkeypatch, tmp_path, delta, review):
    clock = {"time_s": 1.0, "step": 4, "iteration": 41}
    last = {
        "final": clock,
        "records": [{}],
        "fields": {"ranges": {"mass_transfer_raw": {"min": -0.002, "max": 0.001}}},
    }
    monkeypatch.setattr(evidence, "session", lambda *a, **k: ("", {}))
    monkeypatch.setattr(runner, "_pair", lambda *a, **k: ({}, clock))
    monkeypatch.setattr(evidence, "parse_reopen", lambda *a: {})
    monkeypatch.setattr(runner.fields, "compare", lambda *a: {"mass_transfer_raw": delta, "pressure_pa": 0.0})
    out = runner._readback(
        tmp_path, {"case": MP}, Request(boiling=True), {"release": "V221"}, None, last, tmp_path
    )
    assert out.get("review") == review and out["maximum_absolute_error"]["pressure_pa"] == 0.0
    if review:
        assert out["source_tolerance"] == pytest.approx(1e-10)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("CFDW_BEGIN 0", "CFDW_BEGIN 1"),
        ("CFDW_SAVED 0 0", "CFDW_SAVED 0 1"),
        ("1e-2", "NaN"),
        ("1e-2", "1e14"),
        ("Net       0", "Net       0.1"),
        ("inlet  10.2", "wrong  10.2"),
        ("     6 ", "     9 "),
        ("CFDW_FLUX", "CFDW_PARTIAL"),
        ("CFDW_END 0", "CFDW_END 1"),
    ],
)
def test_malformed_evidence_is_rejected(old, new):
    assert old in TEXT
    with pytest.raises(ValueError):
        parsed(TEXT.replace(old, new))


def test_rollback_requires_verified_cleanup_and_a_numeric_cause(tmp_path):
    receipt = tmp_path / "execution.json"
    receipt.write_text('{"cleanup_verified":true}', "ascii")
    transcript = tmp_path / "fluent.trn"
    transcript.write_text(TEXT.replace("1e-2", "NaN"), "ascii")
    assert runner._retryable(tmp_path, evidence.NumericalError("Nonfinite residual"))
    assert runner._retryable(tmp_path, RuntimeError("replay numerical evidence"))
    assert not runner._retryable(tmp_path, RuntimeError("startup timeout"))
    receipt.write_text('{"cleanup_verified":false}', "ascii")
    assert not runner._retryable(tmp_path, evidence.NumericalError("Nonfinite residual"))
    receipt.write_text('{"cleanup_verified":true}', "ascii")
    transcript.write_text(TEXT, "ascii")
    assert not runner._retryable(tmp_path, evidence.NumericalError("Unsupported claim"))


def test_multiphase_separate_reports_and_closure():
    text = flow("mixture", 1) + flow("water", 0.9) + flow("steam", 0.1) + HEAT
    result = evidence.flux(text, MP)
    assert result["vapor_kg_s"]["outlet"] == -0.1
    assert result["heat_w"]["Net"] == -1.1
    with pytest.raises(ValueError, match="domain identity"):
        evidence.flux(text.replace("steam", "water"), MP)
    with pytest.raises(ValueError, match="sum to mixture"):
        evidence.flux(flow("mixture", 1) + flow("water", 0.8) + flow("steam", 0.1) + HEAT, MP)


def test_journal_never_changes_boundary_or_reinitializes_data():
    req = Request(boiling=True, steps=2, checkpoint=2)
    plan = resolve(req, MP, has_data=True)
    text = journal.solve(MP, plan, Control(inner=4), source="../input/source.cas.h5", count=2)
    assert "/solve/initialize" not in text
    assert "/define/materials" not in text
    assert "/define/models" not in text
    assert [l for l in text.splitlines() if "/define/boundary-conditions/" in l] == [
        "/define/boundary-conditions/list-zones"
    ]
    assert text.count("/solve/dual-time-iterate 1 4") == 2
    assert "/report/fluxes/mass-flow water yes no" in text
    assert "/report/fluxes/mass-flow steam yes no" in text
    with pytest.raises(ValueError):
        journal.solve(MP, plan, Control(), source="../input/evil.cas.h5", count=1)
    with pytest.raises(ValueError):
        journal.solve(
            {**MP, "phases": {**MP["phases"], "vapor": "steam /exit"}},
            plan,
            Control(),
            source="../input/source.cas.h5",
            count=1,
        )
