"""Observe only complete native log lines. This is not a solver controller."""

from __future__ import annotations

import json
import math

import pytest
from auto_cfd import main
from fluent_cfd.casework import runner, support, telemetry, watch
from fluent_cfd.casework.storage import atomic, signature

_UNCOMMITTED = """CFDW_START 2.5 51 0.05
CFDW_BEGIN 0 1 1
 iter continuity x-velocity energy time/iter
 301 1e-5 0.05 1e-9 0:00:12 11
 302 2e-6 0.04 7e-10 0:00:11 10
Flow time = 2.55s, time step = 52
CFDW_FLUX
CFDW_END 2.55 52 0.05
"""
_NEXT = """CFDW_BEGIN 1 1 1
 iter continuity x-velocity energy time/iter
 303 1e-6 0.03 5e-10 0:00:10 9
"""


def state(root, **kw):
    data = {
        "phase": "solving",
        "session": "part-0002",
        "mode": "transient",
        "status": "running",
        "start_time_s": 2.0,
        "target_time_s": 3.0,
        "start_iteration": 100,
        "completed": 4,
        "total": 10,
        "physical_steps": 7,
        "last_clock": {"time_s": 2.5, "step": 51, "iteration": 300},
        "last_dt_s": 0.025,
        "effective_dt_s": 0.05,
        "checkpoint": "part-0001",
        "host_logical_cpus": 8,
    }
    data.update(kw)
    root.mkdir(exist_ok=True)
    folder = root / "part-0002"
    folder.mkdir(exist_ok=True)
    if not (folder / "fluent.trn").exists():
        (folder / "fluent.trn").write_text(_UNCOMMITTED, encoding="ascii")
    atomic(root, data)
    return data, folder


def test_complete_lines_only_no_false_progress_from_echo_or_partial_input(tmp_path):
    log = tmp_path / "fluent.trn"
    log.write_bytes(b'(format #t "CFDW_BEGIN 0 1 1~%")\r\nCFDW_END 0.5 3 0.1')
    assert telemetry.observe(log, transient=True) == {}
    log.write_text(_UNCOMMITTED + "CFDW_END 99 999 0.2")
    first = telemetry.observe(log, transient=True)
    assert first["latest"]["iteration"] == 302 and first["clock"] == {
        "marker": "CFDW_END",
        "time_s": 2.55,
        "step": 52,
        "dt_s": 0.05,
    }
    log.write_text(_UNCOMMITTED + _NEXT.rstrip())
    second = telemetry.observe(log, transient=True)
    assert "latest" not in second and second["clock"] == first["clock"]
    log.write_text(_UNCOMMITTED + _NEXT + "Flow time = 2.6s, time step = 53\n")
    third = telemetry.observe(log, transient=True)
    assert third["clock"] == {"marker": "flow_time", "time_s": 2.6, "step": 53, "dt_s": None}
    assert third["latest"]["residuals"]["energy"] == 5e-10
    assert "clock" not in telemetry.observe(log, transient=False)
    log.write_text(_UNCOMMITTED + _NEXT.replace("5e-10", "NaN"))
    failed = telemetry.observe(log, transient=True)
    assert failed["residual_warning"] == "unreadable_window" and "latest" not in failed


def test_never_reads_unbounded_or_truncated_lines(tmp_path, monkeypatch):
    p = tmp_path / "data"
    monkeypatch.setattr(telemetry, "_LIMIT", 48)
    p.write_text("anything CFDW_SAVED 0.1 1 0.1\n".rstrip().ljust(120) + "\nCFDW_END 1 5 0.1\n")
    assert telemetry.observe(p, transient=True)["clock"]["marker"] == "CFDW_END"
    p.write_bytes(b"noise" + b"CFDW_SAVED 999 999 9\n".ljust(48))
    assert telemetry.observe(p, transient=True) == {}
    p.write_bytes(b"\n" + b"CFDW_SAVED 0.3 3 0.1\n".ljust(48))
    assert telemetry.observe(p, transient=True)["clock"]["step"] == 3
    assert telemetry.observe(tmp_path / "absent", transient=True) == {}


def test_monitor_keeps_separate_saved_and_observed_time_and_resets_retry(tmp_path):
    s, folder = state(tmp_path)
    runner._poll_state(tmp_path, folder, s, force=True)
    current = support.status(tmp_path)
    assert current["latest"]["iteration"] == 302 and not current["observed"]["verified"]
    p = current["progress"]
    assert p["saved"]["time_s"] == 2.5 and p["saved"]["iteration"] == 300
    assert p["saved_fraction"] == 0.5 and p["nominal_completed"] == 4
    assert p["observed_fraction"] == pytest.approx(0.55)
    assert p["planned_dt_s"] == 0.05 and p["saved"]["dt_s"] == 0.025
    s["phase"] = "reopening"
    runner._poll_state(tmp_path, folder, s, force=True)
    r = support.status(tmp_path)
    assert not {"observed", "latest"} & r.keys()
    assert r["progress"]["saved"] == p["saved"] and r["progress"]["planned_dt_s"] is None
    s["phase"] = "solving"
    (folder / "fluent.trn").write_bytes(b"")
    runner._poll_state(tmp_path, folder, s, force=True)
    assert "latest" not in support.status(tmp_path)


def test_steady_progress_uses_iterations_only_and_no_old_residual_in_reopening(tmp_path):
    s, folder = state(tmp_path, mode="steady", total=100, start_iteration=250)
    runner._poll_state(tmp_path, folder, s, force=True)
    current = support.status(tmp_path)
    assert "clock" not in current["observed"] and "time_s" not in current["progress"]["saved"]
    assert current["progress"]["observed_fraction"] == pytest.approx(0.52)
    assert current["progress"]["saved_fraction"] == 0.04
    assert "planned_dt_s" not in current["progress"]


def test_resource_intervals_bind_pid_creation_and_use_solver_host_count(tmp_path):
    _, folder = state(tmp_path)

    def sample(at, cpu, created):
        return {
            "phase": "runtime",
            "elapsed_s": at,
            "processes": [
                {"pid": 1, "creation_time_100ns": 1, "cpu_time_s": cpu, "rss_bytes": 4000},
                {"pid": 2, "creation_time_100ns": created, "cpu_time_s": cpu * 100, "rss_bytes": 2000},
            ],
        }

    data = [sample(0, 1, 9), sample(2, 4, 10)]
    p = folder / "resources.jsonl"
    p.write_text("\n".join(json.dumps(v) for v in data) + "\n" + '{"phase":"runtime"')
    r = support.status(tmp_path)["resources"]
    assert r["sampled_cpu_cores"] == 1.5 and r["sampled_cpu_percent_host"] == 18.75
    assert r["sampled_rss_bytes"] == 6000 and r["observed_processes"] == 2 and r["session"] == "part-0002"
    assert support._snapshot(folder)["sampled_cpu_percent_host"] is None
    (folder / "execution.json").write_text('{"returncode":')
    assert support._snapshot(folder)["cleanup_verified"] is None


def test_archive_legacy_clock_source_must_match_saved_marker(tmp_path):
    s, folder = state(tmp_path)
    s.pop("mode")
    s.pop("start_time_s")
    s.pop("last_dt_s")
    s.update(
        status="completed",
        phase="finished",
        checkpoint="part-0002",
        final={"iteration": 302, "step": 52, "time_s": 2.5500000000000003},
        target_time_s=2.55,
    )
    atomic(tmp_path, s)
    req = {"plan": {"mode": "transient", "total": 5}, "source": {"restart": {"time_s": 2.0}}}
    (tmp_path / "case-request.json").write_text(json.dumps(req))
    (folder / "fluent.trn").write_text("CFDW_SAVED 2.55 52 0.05\n")
    p = support.status(tmp_path)["progress"]
    assert (
        p["saved_fraction"] == 1
        and p["saved"]["dt_s"] == 0.05
        and p["saved"]["dt_source"] == "matching_save_marker"
    )
    (folder / "fluent.trn").write_text("CFDW_SAVED 2.55 51 0.025\n")
    assert support.status(tmp_path)["progress"]["saved"]["dt_s"] is None


def test_watch_jsonl_stops_after_samples_without_signalling_run(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    dash = tmp_path / "观测 run"
    data, folder = state(run)
    runner._poll_state(run, folder, data, force=True)

    def files():
        return {str(p.relative_to(run)): signature(p) for p in run.rglob("*") if p.is_file()}

    before = files()
    monkeypatch.setattr(watch.time, "sleep", lambda _: None)
    opts = [
        "case",
        "status",
        str(run),
        "--watch",
        "--samples",
        "3",
        "--interval",
        "0.2",
        "--dashboard",
        str(dash),
    ]
    assert main(opts) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows == [
        json.loads(line) for line in (dash / "observations.jsonl").read_text("utf-8").splitlines()
    ]
    assert [r["sequence"] for r in rows] == [1, 2, 3] and rows[-1]["watch_stop_reason"] == "sample_limit"
    assert files() == before and not (run / "stop.req").exists() and not (run / "pause.req").exists()
    html = (dash / "index.html").read_text("utf-8")
    assert "达到监测次数" in html and 'http-equiv="refresh"' not in html and "continuity" in html
    assert "1 条不同迭代记录" in html
    assert main(["case", "status", str(run), "--interval", "2"]) == 1
    assert "--watch" in capsys.readouterr().err


def test_watch_preserves_only_final_saved_session_after_retry(tmp_path, monkeypatch):
    root = tmp_path / "run"
    dash = tmp_path / "monitor"
    s, folder = state(root)
    runner._poll_state(root, folder, s, force=True)
    monkeypatch.setattr(watch.time, "sleep", lambda _: None)
    follow = watch.stream(root, dashboard=dash)
    assert next(follow)["latest"]["iteration"] == 302
    page = dash / "index.html"
    assert 'http-equiv="refresh"' in page.read_text("utf-8")
    telemetry.clear(s)
    s.update(phase="retrying", retry_reason="<script>alert(1)</script>")
    atomic(root, s)
    next(follow)
    assert "&lt;script&gt;" in page.read_text("utf-8") and "continuity" not in page.read_text("utf-8")
    s.update(session="part-0003", phase="solving")
    f = root / "part-0003"
    f.mkdir()
    (f / "fluent.trn").write_text(_NEXT.replace("303", "301"))
    runner._poll_state(root, f, s, force=True)
    assert next(follow)["latest"]["iteration"] == 301
    telemetry.clear(s)
    s.update(
        status="paused",
        phase="finished",
        checkpoint="part-0003",
        final={"iteration": 301, "time_s": 2.51, "step": 52},
    )
    atomic(root, s)
    last = next(follow)
    assert last["watch_stop_reason"] == "terminal"
    with pytest.raises(StopIteration):
        next(follow)
    final = page.read_text("utf-8")
    assert "已暂停" in final and "最后保存段的观测残差" in final and "302 ·" not in final
    assert 'http-equiv="refresh"' not in final


def test_watch_ends_on_stale_heartbeat_and_leaves_input_unchanged(tmp_path, monkeypatch):
    s, _ = state(tmp_path)
    start = watch.time.time()
    monkeypatch.setattr(watch.time, "time", lambda: start + 200)
    (row,) = list(watch.stream(tmp_path))
    assert (
        row["heartbeat_stale"]
        and row["watch_stop_reason"] == "stale_heartbeat"
        and row["status"] == "running"
    )
    assert s["status"] == "running" and not (tmp_path / "stop.req").exists()


@pytest.mark.parametrize("interval,samples", [(0.01, 5), (math.inf, 1), (math.nan, 2), (1, 0), (1, -1)])
def test_invalid_watch_parameters(tmp_path, interval, samples):
    with pytest.raises(ValueError):
        next(watch.stream(tmp_path, interval=interval, samples=samples))


def test_watch_cannot_write_inside_run_and_stops_on_close(tmp_path):
    root = tmp_path / "run"
    state(root)
    with pytest.raises(ValueError, match="outside"):
        next(watch.stream(root, dashboard=root / "subfolder"))
    target = tmp_path / "outside"
    gen = watch.stream(root, dashboard=target)
    next(gen)
    gen.close()
    assert "观察已停止" in (target / "index.html").read_text("utf-8")
    assert not (root / "stop.req").exists()


def test_restart_and_interblock_echo_are_not_new_iterations(tmp_path):
    log = tmp_path / "log"
    log.write_text(_UNCOMMITTED)
    assert "latest" not in telemetry.observe(log, transient=True, after=302)
    log.write_text(_UNCOMMITTED + _NEXT.replace("303", "302"))
    assert "latest" not in telemetry.observe(log, transient=True)
    log.write_text(_UNCOMMITTED + _NEXT.replace("303", "302") + " 303 1e-6 0.03 5e-10 0:00:10 9\n")
    assert telemetry.observe(log, transient=True)["latest"]["iteration"] == 303
