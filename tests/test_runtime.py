import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace
from uuid import uuid4

import psutil
import pytest

from fluent_cfd import environment, runtime


WINDOWS = pytest.mark.skipif(os.name != "nt", reason="Windows native process containment")
EXE = Path(sys.executable)
_NATIVE_RESOURCE_SNAPSHOT = runtime._resource_snapshot


_GIB = 1024 ** 3


def _capacity(physical=8, commit=8, disk=20):
    return {
        "available_physical_bytes": int(physical * _GIB),
        "available_commit_bytes": int(commit * _GIB),
        "free_disk_bytes": int(disk * _GIB),
    }


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch):
    # Isolate dummy jobs from any live run and from host memory pressure.
    monkeypatch.setattr(runtime, "_SLOT_NAME", rf"Global\FluentAutoCFD.Test.{uuid4()}")
    monkeypatch.setattr(runtime, "_resource_snapshot", lambda directory: _capacity())


def _fake_run(tmp_path, script):
    directory = tmp_path / "run with spaces"
    directory.mkdir()
    (directory / "3ddp").write_text(textwrap.dedent(script), encoding="utf-8")
    journal = directory / "input with spaces.jou"
    journal.write_text("; benign fixture", encoding="utf-8")
    return directory, journal


def _read_receipt(directory):
    return json.loads((directory / "execution.json").read_text(encoding="utf-8"))


def _wait_for_file(path):
    deadline = time.monotonic() + 8
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.03)
    assert path.exists()


def _child_code(*, transcript=True):
    marker = "Path('fluent.trn').write_text('ready')" if transcript else "pass"
    return f"""
        from pathlib import Path
        import subprocess
        import sys
        import time
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        Path('child.pid').write_text(str(child.pid))
        {marker}
        time.sleep(30)
    """


@WINDOWS
def test_journal_command_logging_resources_and_private_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_reject_external_sessions", lambda: None)
    monkeypatch.setattr(runtime, "_RESOURCE_INTERVAL_S", 0.15)
    directory, journal = _fake_run(tmp_path, """
        import os
        from pathlib import Path
        import sys
        import time

        assert sys.argv[1:] == ['-g', '-t1', '-i', 'input with spaces.jou']
        assert Path(sys.argv[-1]).is_file()
        temp = Path(os.environ['TEMP'])
        assert os.environ['TMP'] == str(temp) and temp.parent == Path.cwd()
        assert temp.is_dir() and os.environ['ANSYSCL_BIND_TO_LOOPBACK'] == '1'
        print('console', flush=True)
        Path('fluent.trn').write_text('transcript')
        time.sleep(0.5)
    """)
    result = runtime.run_fluent(EXE, directory, journal, timeout_s=8)
    assert result == _read_receipt(directory)
    assert result["returncode"] == 0
    assert result["cleanup_verified"] is True
    assert result["root_identity"] in result["observed_processes"]
    assert result["root_identity"]["pid"] == result["root_pid"]
    assert result["root_identity"]["creation_time_100ns"] > 0
    assert result["elapsed_s"] > 0
    assert (directory / "console.log").read_text().strip() == "console"
    assert (directory / "fluent.trn").read_text() == "transcript"
    rows = [json.loads(line) for line in (directory / "resources.jsonl").read_text().splitlines()]
    assert len(rows) >= 3
    assert rows[0]["phase"] == "preflight" and rows[0]["ok"] is True
    assert rows[-1]["phase"] == "exit"
    assert all(row[key] == value for row in rows for key, value in _capacity().items())
    assert any(sample.get("rss_bytes", 0) > 0 for row in rows for sample in row["processes"])
    assert any("cpu_time_s" in sample for row in rows for sample in row["processes"])


@WINDOWS
@pytest.mark.parametrize(
    ("timeouts", "transcript", "message"),
    [
        ({"timeout_s": 1}, True, "total timeout"),
        ({"startup_s": 1}, False, "startup timeout"),
        ({"stall_s": 0.5}, True, "progress timeout"),
    ],
)
def test_timeout_terminates_only_owned_tree(tmp_path, monkeypatch, timeouts, transcript, message):
    monkeypatch.setattr(runtime, "_reject_external_sessions", lambda: None)
    directory, journal = _fake_run(tmp_path, _child_code(transcript=transcript))
    # This test specifically needs a *tree*. A busy host may take longer
    # than the one-second test deadline to bootstrap the fixture interpreter.
    # Arm that short deadline after the tree exists. The separate supervisor
    # test below checks a timeout reached before any child has started.
    supervise = runtime._supervise

    def after_child_started(job, console, trn, resources, started, *args, **kwargs):
        _wait_for_file(directory / "child.pid")
        if transcript:
            _wait_for_file(trn)
        return supervise(job, console, trn, resources, time.monotonic(), *args, **kwargs)

    monkeypatch.setattr(runtime, "_supervise", after_child_started)
    # On Windows the venv launcher and CreateProcess can contend while starting two
    # interpreters concurrently. Start the unrelated process before the timed job.
    external_ready = tmp_path / "external.ready"
    ready = "from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); time.sleep(30)"
    with subprocess.Popen([str(EXE), "-c", ready, str(external_ready)]) as external:
        try:
            _wait_for_file(external_ready)
            with pytest.raises(RuntimeError, match=message):
                runtime.run_fluent(EXE, directory, journal, **timeouts)
            receipt = _read_receipt(directory)
            child_pid = int((directory / "child.pid").read_text())
            observed = {row["pid"] for row in receipt["observed_processes"]}
            assert receipt["cleanup_verified"] is True
            assert {receipt["root_pid"], child_pid} <= observed
            assert not psutil.pid_exists(receipt["root_pid"])
            assert not psutil.pid_exists(child_pid)
            assert external.poll() is None
        finally:
            external.terminate()


@pytest.mark.parametrize(("total", "startup", "reason"), [
    (1, 10, "total timeout"), (10, 1, "startup timeout")
])
def test_supervisor_counts_initial_launch_time(tmp_path, total, startup, reason):
    from io import StringIO
    job = SimpleNamespace(member_pids=lambda: (), members=lambda pids: (), returncode=lambda: None)
    with pytest.raises(RuntimeError, match=reason):
        runtime._supervise(job, tmp_path / "console.log", tmp_path / "fluent.trn", StringIO(),
                           time.monotonic() - 2, total, startup, 10)


@WINDOWS
def test_interrupt_terminates_owned_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_reject_external_sessions", lambda: None)
    directory, journal = _fake_run(tmp_path, _child_code())
    original = runtime._progress_marker

    def interrupt(console, transcript):
        marker = original(console, transcript)
        if marker[1] > 0:
            raise KeyboardInterrupt
        return marker

    monkeypatch.setattr(runtime, "_progress_marker", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        runtime.run_fluent(EXE, directory, journal, timeout_s=8)
    receipt = _read_receipt(directory)
    assert receipt["cleanup_verified"] is True
    assert not psutil.pid_exists(receipt["root_pid"])
    assert not psutil.pid_exists(int((directory / "child.pid").read_text()))


@WINDOWS
def test_nonzero_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_reject_external_sessions", lambda: None)
    directory, journal = _fake_run(tmp_path, "raise SystemExit(7)")
    with pytest.raises(RuntimeError, match="return code 7"):
        runtime.run_fluent(EXE, directory, journal, timeout_s=8)
    receipt = _read_receipt(directory)
    assert receipt["cleanup_verified"] is True
    assert receipt["returncode"] == 7


@pytest.mark.parametrize("options", [
    {"cores": True}, {"cores": 0}, {"cores": 1025}, {"cores": 2.5}, {"mode": "3ddp -i other.jou"},
    {"poll": "stop"}, {"as_invoker": 1},
])
def test_runtime_rejects_untrusted_flags(tmp_path, options):
    with pytest.raises(ValueError, match="Invalid"):
        runtime.run_fluent(EXE, tmp_path, tmp_path / "not-created.jou", **options)


@WINDOWS
def test_poll_cancel_records_verified_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_reject_external_sessions", lambda: None)
    directory, journal = _fake_run(tmp_path, _child_code())
    (directory / "3ddp").rename(directory / "2ddp")

    def poll():
        if (directory / "fluent.trn").exists():
            raise RuntimeError("Stopped by request")

    with pytest.raises(RuntimeError, match="Stopped by request"):
        runtime.run_fluent(EXE, directory, journal, timeout_s=10, mode="2ddp", cores=4, poll=poll)
    receipt = _read_receipt(directory)
    assert receipt["cleanup_verified"] and receipt["argv"][1:4] == ["2ddp", "-g", "-t4"]
    assert not psutil.pid_exists(receipt["root_pid"])
    assert not psutil.pid_exists(int((directory / "child.pid").read_text()))


def test_private_bundle_environment_does_not_leak(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.sys, "_MEIPASS", str(tmp_path), raising=False)
    outside = str(tmp_path) + "-other"
    env = {"PATH": os.pathsep.join([str(tmp_path), outside, str(tmp_path / "Qt")]),
           "QT_PLUGIN_PATH": "internal", "_PYI_FROZEN": "yes", "PYTHONHOME": "internal",
           "ANSYSCL_BIND_TO_LOOPBACK": "1"}
    assert runtime._external_environment(env) == {"PATH": outside, "ANSYSCL_BIND_TO_LOOPBACK": "1"}
    assert "PYTHONHOME" in env


@WINDOWS
def test_native_mutex_blocks_another_python_process(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_reject_external_sessions", lambda: None)
    directory, journal = _fake_run(tmp_path, "raise AssertionError('must not launch')")
    ready = tmp_path / "slot-ready"
    scripts = Path(runtime.__file__).parent.parent
    env = dict(
        os.environ, PYTHONPATH=str(scripts), PYTHONDONTWRITEBYTECODE="1",
        FLUENT_CFD_TEST_SLOT=runtime._SLOT_NAME,
    )
    hold = textwrap.dedent("""
        from pathlib import Path
        import os
        import sys
        import time
        from fluent_cfd import runtime
        runtime._SLOT_NAME = os.environ["FLUENT_CFD_TEST_SLOT"]
        with runtime._native_slot():
            Path(sys.argv[1]).touch()
            time.sleep(15)
    """)
    with subprocess.Popen([str(EXE), "-c", hold, str(ready)], env=env) as holder:
        try:
            _wait_for_file(ready)
            with pytest.raises(RuntimeError, match="machine slot"):
                runtime.run_fluent(EXE, directory, journal, timeout_s=8)
            assert holder.poll() is None
            assert not (directory / "execution.json").exists()
        finally:
            holder.terminate()


@WINDOWS
def test_external_fluent_blocks_launch_and_stays_alive(tmp_path, monkeypatch):
    directory, journal = _fake_run(tmp_path, "raise AssertionError('must not launch')")
    with subprocess.Popen([str(EXE), "-c", "import time; time.sleep(30)"]) as external:
        try:
            process = SimpleNamespace(info={"pid": external.pid, "name": "fl_mpi2210.exe"})
            monkeypatch.setattr(runtime.psutil, "process_iter", lambda *args, **kwargs: [process])
            with pytest.raises(RuntimeError, match=f"External Fluent session.*{external.pid}"):
                runtime.run_fluent(EXE, directory, journal, timeout_s=8)
            assert not (directory / "console.log").exists()
            assert external.poll() is None
        finally:
            external.terminate()


@WINDOWS
def test_hard_supervisor_exit_enforces_job_kill_on_close(tmp_path):
    directory, journal = _fake_run(tmp_path, _child_code())
    scripts = Path(runtime.__file__).parent.parent
    env = dict(
        os.environ, PYTHONPATH=str(scripts), PYTHONDONTWRITEBYTECODE="1",
        FLUENT_CFD_TEST_SLOT=runtime._SLOT_NAME,
    )
    run = textwrap.dedent("""
        from pathlib import Path
        import os
        import sys
        from fluent_cfd import runtime
        runtime._SLOT_NAME = os.environ["FLUENT_CFD_TEST_SLOT"]
        runtime._reject_external_sessions = lambda: None
        runtime._resource_snapshot = lambda directory: {
            "available_physical_bytes": 8 << 30,
            "available_commit_bytes": 8 << 30,
            "free_disk_bytes": 20 << 30,
        }
        runtime.run_fluent(Path(sys.executable), Path(sys.argv[1]), Path(sys.argv[2]))
    """)
    with subprocess.Popen([str(EXE), "-c", run, str(directory), str(journal)], env=env) as supervisor:
        owned = []
        try:
            _wait_for_file(directory / "fluent.trn")
            owned = psutil.Process(supervisor.pid).children(recursive=True)
            child_pid = int((directory / "child.pid").read_text())
            assert child_pid in {process.pid for process in owned}
            supervisor.terminate()
            supervisor.wait(timeout=4)
            _, live = psutil.wait_procs(owned, timeout=4)
            assert not live
        finally:
            if supervisor.poll() is None:
                supervisor.terminate()
            for process in owned:
                if process.is_running():
                    process.terminate()


def test_discover_and_select_verified_releases(tmp_path, monkeypatch):
    older = tmp_path / "v221" / "fluent.exe"
    later = tmp_path / "v251" / "fluent.exe"
    for path in (older, later):
        path.parent.mkdir()
        path.touch()
    missing = tmp_path / "missing" / "fluent.exe"
    monkeypatch.setattr(environment, "_candidates", lambda: iter((later, older, older, missing)))
    monkeypatch.setattr(environment, "_version_from_file", lambda path: path.parent.name.upper())
    assert environment.discover() == [
        {"executable": str(older), "version": "V221"},
        {"executable": str(later), "version": "V251"},
    ]
    assert environment.select_fluent() == older
    assert environment.select_fluent(later, version="v251") == later
    with pytest.raises(RuntimeError, match="Incompatible Fluent release V251"):
        environment.select_fluent(later)
    with pytest.raises(RuntimeError, match="path does not exist"):
        environment.select_fluent(missing)


def test_preflight_accepts_limits_and_detects_each_insufficiency(tmp_path, monkeypatch):
    target = tmp_path / "not created" / "case"
    monkeypatch.setattr(runtime, "_resource_snapshot", lambda directory: _capacity(6, 6, 12))
    result = runtime.check_resources(target)
    assert result["ok"] is True
    assert result["failed"] == []
    assert result["minimum_bytes"] == _capacity(6, 6, 12)

    lower = {key: value - 1 for key, value in _capacity(6, 6, 12).items()}
    monkeypatch.setattr(runtime, "_resource_snapshot", lambda directory: lower)
    result = runtime.check_resources(target)
    assert result["ok"] is False
    assert set(result["failed"]) == set(lower)
    assert all(result[key] == value for key, value in lower.items())


@WINDOWS
def test_windows_resource_snapshot_can_measure_uncreated_directory(tmp_path):
    physical, commit = runtime._memory_available()
    assert 0 <= physical <= psutil.virtual_memory().total
    assert commit >= 0
    snapshot = _NATIVE_RESOURCE_SNAPSHOT(tmp_path / "not created" / "case")
    assert set(snapshot) == set(_capacity())
    assert all(type(value) is int and value >= 0 for value in snapshot.values())


@WINDOWS
def test_native_runner_blocks_low_preflight_and_keeps_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_reject_external_sessions", lambda: None)
    monkeypatch.setattr(runtime, "_resource_snapshot", lambda directory: _capacity(7, 5, 11))
    directory, journal = _fake_run(tmp_path, "raise AssertionError('must not launch')")
    with pytest.raises(RuntimeError, match="resource preflight failed.*available commit.*free disk"):
        runtime.run_fluent(EXE, directory, journal)
    assert not (directory / "console.log").exists()
    assert _read_receipt(directory)["root_pid"] is None
    preflight = json.loads((directory / "resources.jsonl").read_text(encoding="utf-8"))
    assert preflight["phase"] == "preflight"
    assert preflight["ok"] is False
    assert preflight["failed"] == ["available_commit_bytes", "free_disk_bytes"]


@pytest.mark.parametrize(
    ("snapshot", "reason"),
    [
        (_capacity(0.99, 7, 10), "physical memory"),
        (_capacity(7, 0.99, 10), "available commit"),
        (_capacity(7, 7, 3.99), "free disk space"),
    ],
)
def test_hard_runtime_limit_stops_on_first_sample(snapshot, reason):
    _, error = runtime._runtime_resource_check(snapshot, 0)
    assert reason in error


def test_runtime_soft_limit_resets_on_recovery_and_accepts_equal_thresholds():
    streak, error = runtime._runtime_resource_check(_capacity(1, 3, 4), 0)
    assert streak == 1 and error is None
    streak, error = runtime._runtime_resource_check(_capacity(2.5, 2.5, 4), streak)
    assert streak == 0 and error is None
    streak, error = runtime._runtime_resource_check(_capacity(3, 2, 4), streak)
    assert streak == 1 and error is None
    streak, error = runtime._runtime_resource_check(_capacity(2, 3, 4), streak)
    assert streak == 2 and "two consecutive samples" in error


@WINDOWS
def test_runtime_resource_stop_logs_samples_then_cleans_owned_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_reject_external_sessions", lambda: None)
    monkeypatch.setattr(runtime, "_RESOURCE_INTERVAL_S", 0.1)
    directory, journal = _fake_run(tmp_path, _child_code())
    child = directory / "child.pid"

    def capacity(directory):
        return _capacity(commit=2) if child.exists() else _capacity()

    monkeypatch.setattr(runtime, "_resource_snapshot", capacity)
    with pytest.raises(RuntimeError, match="resource stop.*two consecutive samples"):
        runtime.run_fluent(EXE, directory, journal, timeout_s=8)
    rows = [json.loads(line) for line in (directory / "resources.jsonl").read_text().splitlines()]
    assert rows[-2]["low_memory_streak"] == 1 and not rows[-2]["resource_stop"]
    assert rows[-1]["low_memory_streak"] == 2 and rows[-1]["resource_stop"]
    receipt = _read_receipt(directory)
    assert receipt["cleanup_verified"] is True
    assert not psutil.pid_exists(receipt["root_pid"])
    assert not psutil.pid_exists(int(child.read_text()))
