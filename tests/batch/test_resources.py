from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pytest

from fluent_cfd.batch import resources


def test_resource_policy_can_only_raise_runtime_minimum(tmp_path, monkeypatch):
    monkeypatch.setattr(resources.runtime, "check_resources", lambda path, **kw: {
        "available_physical_bytes": 8, "available_commit_bytes": 7, "free_disk_bytes": 11,
        "minimum_bytes": {"available_physical_bytes": 6, "available_commit_bytes": 6, "free_disk_bytes": 12},
        "ok": False, "failed": ["free_disk_bytes"],
    })
    lower = resources.resource_report(tmp_path, double_pipe=False, options={"min_free_disk_bytes": 1})
    assert not lower["ok"] and lower["minimums"]["free_disk_bytes"] == 12
    high = resources.resource_report(tmp_path, double_pipe=False, options={"min_available_memory_bytes": 9})
    assert "available_physical_bytes" in high["failed"]
    assert resources.thresholds({"min_available_commit_bytes": 2}) == {"available_commit_bytes": 2}
    with pytest.raises(ValueError):
        resources.thresholds({"min_logical_cpus": True})


def test_license_failure_is_recognized_without_mistaking_success(tmp_path):
    stage = tmp_path / "solve"
    stage.mkdir()
    log = stage / "console.log"
    log.write_text("License checkout successful\n")
    assert resources.stop_reason("Fluent exited with return code 1", tmp_path) is None
    log.write_text("FLEXnet Licensing error:-96,7. License server unavailable\n")
    assert resources.stop_reason("Fluent exited with return code 1", tmp_path) == "license"
    assert resources.stop_reason("Fluent resource stop: low memory") == "resource"


def test_native_admission_interruption_and_cleanup_markers_have_distinct_policies():
    assert resources.stop_reason("Fluent resource preflight failed: low disk") == "resource"
    assert resources.stop_reason("Fluent execution interrupted") == "interrupted"
    assert resources.stop_reason(
        "Fluent execution interrupted. Fluent cleanup could not be verified (remaining process)"
    ) == "cleanup_unverified"


def test_single_batch_slot_is_shared_across_processes(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "fluent-auto-cfd/scripts"
    namespace = "fluent-cfd-test-" + uuid4().hex
    monkeypatch.setattr(resources, "_BATCH_MUTEX", "Local\\" + namespace)
    monkeypatch.setattr(resources, "_POSIX_LOCK_PREFIX", namespace)
    program = (
        "import sys\n"
        "from fluent_cfd.batch import resources\n"
        "resources._BATCH_MUTEX = 'Local\\\\' + sys.argv[1]\n"
        "resources._POSIX_LOCK_PREFIX = sys.argv[1]\n"
        "try:\n"
        "    with resources.batch_slot(): print('entered')\n"
        "except resources.BatchBusy: print('busy')\n"
    )
    with resources.batch_slot():
        with pytest.raises(resources.BatchBusy):
            with resources.batch_slot():
                pytest.fail("Duplicate slot")
        child = subprocess.run(
            [sys.executable, "-B", "-c", program, namespace], cwd=scripts,
            capture_output=True, text=True, timeout=10, check=True,
        )
        assert child.stdout.strip() == "busy"
    child = subprocess.run(
        [sys.executable, "-B", "-c", program, namespace], cwd=scripts,
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert child.stdout.strip() == "entered"
