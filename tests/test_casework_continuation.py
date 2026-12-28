"""Controlled changes to paused time plans and cross-archive replay."""

import copy

import pytest

pytest.importorskip("h5py")
from auto_cfd_case import parser
from fluent_cfd.casework.commands import invoke
from fluent_cfd.casework.replay import replay, resume, verify_parent
from test_casework_archive import _install_clock_solver


def cli(*args):
    return invoke(parser().parse_args(["case", *map(str, args)]))


def make_pause(tmp_path, monkeypatch, auto=True):
    case, data, clock = _install_clock_solver(tmp_path, monkeypatch, total_mode=True, pause=True)
    root = tmp_path / "parent"
    opts = ["--auto-time"] if auto else ["--dt", 0.001, "--steps", 4]
    result = cli(
        "solve",
        "--case",
        case,
        "--data",
        data,
        *opts,
        "--inner",
        1,
        "--checkpoint",
        2,
        "--min-dt",
        0.0001,
        "--max-dt",
        0.001,
        "--max-steps",
        12,
        "--output",
        root,
    )
    assert result["status"] == "paused" and clock["time"] == pytest.approx(0.034)
    return root, clock, result["manifest_sha256"]


@pytest.mark.parametrize(
    "auto,overrides,end,first_dt,steps",
    [
        (True, [], 0.0345, 0.0005, 1),
        (True, ["--dt", 0.00025], 0.0345, 0.00025, 2),
        (True, ["--end-time", 0.0355, "--dt", 0.0005], 0.0355, 0.0005, 3),
        (True, ["--duration", 0.0015], 0.0355, 0.001, 2),
        (False, ["--dt", 0.0005], 0.036, 0.0005, 4),
        (False, ["--duration", 0.0007, "--dt", 0.0003], 0.0347, 0.0003, 3),
        (False, ["--end-time", 0.035], 0.035, 0.001, 1),
    ],
)
def test_retargeted_time_plan_can_be_pinned_replayed_and_bound_to_parent(
    tmp_path, monkeypatch, auto, overrides, end, first_dt, steps
):
    parent, clock, pin = make_pause(tmp_path, monkeypatch, auto)
    before = clock.copy()
    child = tmp_path / "child"
    start = ["resume", parent, "--manifest-sha256", pin, *overrides]
    preview = cli(*start, "--dry-run", "--show-journal")
    assert not preview["launched"] and not preview["inputs_copied"]
    assert before == clock and not child.exists()
    assert "/solve/set/time-step" in preview["journal_text"]
    assert preview["parent_integrity"] == "pinned"
    window = preview["time_window"]
    assert window["remaining_step_budget"] == 10
    assert window["from_time_s"] == pytest.approx(0.034)
    assert window["end_time_s"] == pytest.approx(end)
    assert window["first_dt_s"] == pytest.approx(first_dt)
    assert window["previous_end_time_s"] == pytest.approx(0.0345 if auto else 0.036)
    assert preview["plan"]["total"] == steps
    digest = preview["plan_sha256"]
    result = cli(*start, "--plan-sha256", digest, "--output", child)
    assert result["status"] == "completed" and result["physical_steps"] == steps
    assert clock["time"] == pytest.approx(end)
    assert clock["step"] == 34 + steps
    verified = cli(
        "verify",
        child,
        "--parent",
        parent,
        "--plan-sha256",
        digest,
        "--manifest-sha256",
        result["manifest_sha256"],
    )
    assert verified["parent_verified"] and verified["parent_manifest_sha256"] == pin
    assert verified["verified"] and not verified["solver_started"]
    assert verified["continuation"] == preview["continuation"]
    assert verified["target_time_s"] == pytest.approx(end)
    if auto:
        assert result["auto_time"]["parent_manifest_sha256"] == pin
        assert result["auto_time"]["purpose"] == (
            "requested" if "--end-time" in overrides or "--duration" in overrides else "inherited"
        )
    assert replay(parent, expected=pin)["receipt"]["status"] == "paused"


def test_invalid_edits_and_wrong_digest_never_stage_or_consume_steps(tmp_path, monkeypatch):
    parent, clock, pin = make_pause(tmp_path, monkeypatch)
    before = clock.copy()
    start = ["resume", parent, "--manifest-sha256", pin]
    for args in [
        ["--end-time", 0.034],
        ["--duration", 0],
        ["--dt", 0.00001],
        ["--dt", 0.0011],
        ["--dt", "nan"],
        ["--duration", 1],
        ["--plan-sha256", "f" * 64],
        ["--fluent-exe", "none"],
    ]:
        with pytest.raises(ValueError):
            cli(*start, "--dry-run", *args)
    plan = cli(*start, "--dry-run", "--dt", 0.0002)
    out = tmp_path / "unused"
    with pytest.raises(ValueError, match="plan SHA-256 mismatch"):
        cli(*start, "--output", out, "--plan-sha256", plan["plan_sha256"])
    with pytest.raises(ValueError, match="requires --dry-run"):
        cli(*start, "--output", out, "--show-journal")
    assert before == clock and not out.exists()


def test_parent_verification_checks_more_than_a_matching_digest(tmp_path, monkeypatch):
    parent, _, _ = make_pause(tmp_path, monkeypatch)
    child = tmp_path / "child"
    cli("resume", parent, "--output", child)
    checked = replay(child)
    with pytest.raises(ValueError, match="No continuation"):
        cli("verify", parent, "--parent", child)
    with pytest.raises(ValueError, match="SHA-256"):
        cli("verify", child, "--parent", child)
    for what in ("files", "controls", "udf"):
        snapshot = copy.deepcopy(checked)
        data = snapshot["bundle"]
        if what == "files":
            data["source"]["files"]["source.dat.h5"] = "0" * 64
        elif what == "controls":
            data["request"]["inner"] += 1
        else:
            data["udf"] = {"unseen.c": "3" * 64}
        with pytest.raises(ValueError, match="continuation"):
            verify_parent(snapshot, parent)


def test_native_count_requires_new_time_when_replacing_step(tmp_path, monkeypatch):
    parent, _, _ = make_pause(tmp_path, monkeypatch)
    checked = replay(parent)
    checked["bundle"]["plan"]["auto_time"]["fixed_physical_count"] = True
    with pytest.raises(ValueError, match="physical step count"):
        resume(checked, dt=0.0005, dry_run=True)
    assert resume(checked, dt=0.0005, duration_s=0.001, dry_run=True)["plan"]["total"] == 2


def test_udf_is_rechecked_between_pause_replay_and_staging(tmp_path, monkeypatch):
    from fluent_cfd.casework import runner

    parent, _, _ = make_pause(tmp_path, monkeypatch)
    checked = replay(parent)
    checked["bundle"]["udf"] = {"heat.c": "2" * 64}
    monkeypatch.setattr(runner, "udf_hashes", lambda *args: {"heat.c": "1" * 64})
    with pytest.raises(ValueError, match="UDF sources changed"):
        resume(checked, dry_run=True)
    out = tmp_path / "no"
    with pytest.raises(ValueError, match="--trust-archived-udf"):
        resume(checked, out)
    with pytest.raises(ValueError, match="UDF sources changed"):
        resume(checked, out, trust_udf=True)
    assert not out.exists()
