"""User-directed physical end times and copy-free, pinnable first-journal previews."""

import math
import shutil
from pathlib import Path

import pytest

h5py = pytest.importorskip("h5py")
from auto_cfd import invoke, parser
from auto_cfd_case import parser as console
from fluent_cfd.casework import model, replay, runner
from fluent_cfd.casework.model import Request
from fluent_cfd.casework.storage import signature
from test_casework_archive import _fake_solver, _transient_pair, cas, dat
from test_casework_autotime import CLOCK, source


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize(
    ("goal", "n", "tail"), [(0.048, 16, 0.0), (0.0345, 3, 0.0005), (0.0325, 1, 0.0005)]
)
def test_end_time_is_absolute_and_not_limited_by_stored_count(automatic, goal, n, tail):
    req = Request(end_time_s=goal, auto_time=automatic)
    plan = model.resolve(req, source(1), has_data=True, restart=CLOCK)
    assert plan["total"] == n and plan["tail_s"] == pytest.approx(tail, abs=2e-15)
    assert plan["end_time_s"] == goal and plan["start_time_s"] == CLOCK["time_s"]
    assert req.duration_s is None and req.end_time_s == goal
    assert req.adaptive is automatic
    if automatic:
        decision = plan["auto_time"]
        assert decision["origin"] == "specified_end_time"
        assert decision["purpose"] == "requested" and decision["window_end_s"] == goal
        assert not decision["selector_used"] and not decision["fixed_physical_count"]
    else:
        assert "auto_time" not in plan


@pytest.mark.parametrize("bad", [0, -0.1, math.nan, math.inf, 1e17])
def test_invalid_end_time(bad):
    with pytest.raises(ValueError):
        Request(end_time_s=bad)


@pytest.mark.parametrize(
    "opts",
    [
        dict(mode="steady"),
        dict(steps=2),
        dict(duration_s=0.1),
        dict(iterations=2),
        dict(stop_on_target=True),
    ],
)
def test_incompatible_end_controls(opts):
    with pytest.raises(ValueError, match="end-time"):
        Request(end_time_s=0.3, **opts)


def test_clock_checks_and_conversion_require_explicit_intent():
    with pytest.raises(ValueError, match="matched Data"):
        model.resolve(Request(end_time_s=0.5), source(), has_data=True)
    for clock in (CLOCK, {**CLOCK, "time_s": 0.056}):
        with pytest.raises(ValueError, match="later"):
            model.resolve(Request(end_time_s=0.032), source(), has_data=True, restart=clock)
    with pytest.raises(ValueError, match="later"):
        model.resolve(
            Request(end_time_s=math.nextafter(0.5, 1)),
            source(),
            has_data=True,
            restart={**CLOCK, "time_s": 0.5},
        )
    with pytest.raises(ValueError, match="restart"):
        model.resolve(Request(end_time_s=0.1), source(), has_data=True, restart={**CLOCK, "time_s": -0.01})
    with pytest.raises(ValueError, match="max-steps"):
        model.resolve(
            Request(end_time_s=1, auto_time=True, max_steps=2), source(), has_data=True, restart=CLOCK
        )
    steady = source(mode=0)
    steady["mode"] = "steady"
    with pytest.raises(ValueError, match="transient"):
        model.resolve(Request(end_time_s=0.5), steady, has_data=False)
    plan = model.resolve(Request(mode="transient", end_time_s=0.5, auto_time=True), steady, has_data=False)
    assert plan["convert"] and plan["auto_time"]["dt_source"] == "duration_partition"
    assert plan["start_time_s"] == 0.0 and plan["duration_s"] == 0.5


def test_old_request_identity_is_preserved():
    req = Request(duration_s=0.01)
    assert "end_time_s" not in req.record()
    assert Request(**req.record()).record() == req.record()


def test_preview_never_stages_or_starts_a_process_and_matches_staged_plan(tmp_path, monkeypatch):
    case, data = _transient_pair(
        tmp_path, "sample", {"time": 0.032, "dt": 0.001, "step": 32, "iteration": 62}
    )
    args = ["case", "plan", "--case", str(case), "--data", str(data), "--end-time", "0.0375", "--auto-time"]
    before = {p.name: signature(p) for p in tmp_path.iterdir()}

    def deny(*a, **kw):
        pytest.fail("dry preview attempted to stage or run")

    with monkeypatch.context() as dry:
        for name in ("_stage", "snapshot", "select_fluent", "run_fluent"):
            dry.setattr(runner, name, deny)
        dry.chdir(tmp_path)
        a = invoke(console().parse_args([*args, "--dry-run", "--show-journal"]))
        b = invoke(parser().parse_args([*args, "--dry-run"]))
        assert a["status"] == "previewed" and not a["inputs_copied"] and not a["launched"]
        assert a["journal"] is None and "journal_text" not in b
        assert {p.name: signature(p) for p in tmp_path.iterdir()} == before
    c = invoke(parser().parse_args([*args, "--output", str(tmp_path / "new"), "--show-journal"]))
    assert c["inputs_copied"] and a["plan"] == b["plan"] == c["plan"]
    assert a["plan_sha256"] == b["plan_sha256"] == c["plan_sha256"]
    assert a["journal_sha256"] == signature(Path(c["journal"]))
    assert a["journal_text"] == Path(c["journal"]).read_text("ascii")
    assert c["first_segment"] == a["first_segment"]
    assert a["first_segment"]["dt_s"] == 0.001
    scale = invoke(parser().parse_args([*args, "--dry-run", "--cores", "2"]))
    assert scale["plan_sha256"] != a["plan_sha256"] and scale["journal_sha256"] == a["journal_sha256"]


@pytest.mark.parametrize("change", ["case", "data", "settings", "invalid_pin", "blank_pin"])
def test_mismatch_stops_before_writing_or_selecting_a_solver(tmp_path, monkeypatch, change):
    case, data = cas(tmp_path), dat(tmp_path)
    req = Request(iterations=2)
    pin = runner.preview(case, data=data, req=req, dry_run=True)["plan_sha256"]
    if change in ("case", "data"):
        with h5py.File(case if change == "case" else data, "r+") as f:
            f.attrs["material_marker"] = 1
    elif change == "settings":
        req = Request(iterations=3)
    else:
        pin = "z" * 64 if change == "invalid_pin" else ""
    monkeypatch.setattr(runner, "select_fluent", lambda *a: pytest.fail("solver lookup"))
    target = tmp_path / "run"
    with pytest.raises(ValueError, match="plan SHA-256"):
        runner.run(case, target, data=data, req=req, plan_sha256=pin)
    assert not target.exists()


def test_plan_pin_is_portable_through_run_and_verified_replay(tmp_path, monkeypatch):
    case = cas(tmp_path)
    req = Request(iterations=2)
    pin = runner.preview(case, req=req, dry_run=True)["plan_sha256"]
    exe = tmp_path / "fluent.exe"
    exe.write_text("fixture")
    monkeypatch.setattr(runner, "select_fluent", lambda path, version: exe)
    monkeypatch.setattr(runner, "run_fluent", _fake_solver)
    moved = tmp_path / "migrated"
    moved.mkdir()
    target = moved / case.name
    shutil.copyfile(case, target)
    run = tmp_path / "run"
    runner.run(target, run, req=req, plan_sha256=pin.upper())
    result = invoke(console().parse_args(["case", "verify", str(run), "--plan-sha256", pin]))
    assert result["verified"] and result["plan_sha256"] == pin
    with pytest.raises(ValueError, match="plan SHA-256"):
        replay.replay(run, plan_expected="0" * 64)


def test_preview_mode_is_exclusive(tmp_path):
    for args in ([], ["--dry-run", "--output", str(tmp_path / "new")]):
        with pytest.raises(SystemExit):
            parser().parse_args(["case", "plan", "--case", "c.cas", *args])
    with pytest.raises(ValueError, match="dry-run"):
        runner.preview(tmp_path / "c.cas", tmp_path / "folder", dry_run=True)
