"""Fail closed when a retry would change the physical request or its provenance."""
import json
from pathlib import Path

import pytest

from fluent_cfd.config.loader import load_config
from fluent_cfd.monitoring import retry
from fluent_cfd.results import digest, document

SOURCE = Path(__file__).resolve().parents[2] / "examples/mc_cht.yaml"


@pytest.fixture
def run(tmp_path, monkeypatch):
    launcher = tmp_path / "test_launcher"
    launcher.write_bytes(b"verified-serial")
    source = tmp_path / "input.yaml"
    source.write_bytes(SOURCE.read_bytes())
    monkeypatch.setattr(retry, "select_fluent", lambda *a: launcher)
    def execute(sequence, *, attempts=2, mutate=None, **kwargs):
        calls = []

        def simulator(mesh, root, *, case, exe, expected_solver_sha256, expected_case_sha256):
            config = load_config(case)
            assert expected_solver_sha256 == digest(exe)
            assert expected_case_sha256 == config.sha256
            assert config.hot == load_config(SOURCE).hot
            calls.append(config)
            event = sequence[len(calls)-1]
            dest = root / f"run-{len(calls)}"
            (dest / "results").mkdir(parents=True)
            result = dict(directory=str(dest), run_id=dest.name, status="failed", failed_stage="G3",
                          case_sha256=config.sha256, solver_sha256=digest(exe), mesh_sha256=config.mesh.sha256,
                          diagnostic_codes=["residual_stagnation"], outcome="acceptance_failed")
            if event == "ok":
                result.update(status="passed", failed_stage=None)
            elif event in ("G0", "G1", "G2", "G4"):
                result.update(failed_stage=event)
                if event == "G0":
                    result.pop("solver_sha256")
            elif event == "native":
                result.pop("outcome")
            elif event == "interrupt":
                raise KeyboardInterrupt
            else:
                checks = {"residual_x": event == "balance", "hot_mass": False}
                if event in ("hot_flow_direction", "cold_inlet_mass", "clock", "temperature_envelope"):
                    checks[event] = False
                document(dest / "results/g3.json", {"passed": False, "checks": checks})
                findings = [{"severity": "error"}] if event == "error" else []
                document(dest / "results/diagnosis.json", {"findings": findings})
            if mutate:
                mutate(result, launcher, source)
            return result

        monkeypatch.setattr("fluent_cfd.simulation.simulate", simulator)
        result = retry.run_with_retries("grid", tmp_path, case=source, attempts=attempts, **kwargs)
        plan = json.loads(Path(result["recovery_log"]).read_text(encoding="utf-8"))
        assert len(calls) == len(plan["runs"])
        assert plan["rollback_sha256"] == load_config(source).sha256
        assert not plan["applied_to_source"]
        assert result["original_preserved"] and source.read_bytes() == SOURCE.read_bytes()
        return result, plan, calls
    return execute


@pytest.mark.parametrize("event", ["native", "balance", "G0", "G1", "G2", "G4", "error",
                                   "hot_flow_direction", "cold_inlet_mass", "clock", "temperature_envelope"])
def test_no_automatic_response_to_nonnumerical_failure(run, event):
    result, plan, calls = run([event])
    assert len(calls) == 1 and not plan["changes"] and result["status"] == "failed"
    assert plan["selected_run"] is None


@pytest.mark.parametrize("sequence", [["ok"], ["stalled", "ok"], ["stalled", "stalled", "ok"],
                                      ["stalled"] * 3])
def test_limited_attempts_and_unmodified_rollback(run, sequence):
    result, plan, calls = run(sequence)
    assert result["attempts_used"] == len(sequence)-1 == len(plan["changes"])
    assert plan["selected_run"] == (f"run-{len(calls)}" if sequence[-1] == "ok" else None)
    for before, after, change in zip(calls, calls[1:], plan["changes"]):
        assert before.sha256 == change["before_sha256"] and after.sha256 == change["after_sha256"]
        assert after.numerics.momentum_relaxation < before.numerics.momentum_relaxation
        assert after.numerics.pressure_relaxation < before.numerics.pressure_relaxation
        assert change["reason"] == "stagnation"


@pytest.mark.parametrize("attempts", [0, 3, -1, True, 1.5])
def test_bad_attempt_limit(run, attempts):
    with pytest.raises(ValueError, match="one or two"):
        run([], attempts=attempts)


@pytest.mark.parametrize("key", ["pause_after", "resume_from"])
def test_retry_excludes_checkpoint_actions(run, key):
    with pytest.raises(ValueError, match="checkpoint"):
        run([], **{key: 10})


@pytest.mark.parametrize("which", ["source", "binary", "receipt"])
def test_stale_sources_prevent_second_execution(run, which, tmp_path):
    def replace(result, launcher, source):
        if which == "binary":
            launcher.write_bytes(b"swapped")
        elif which == "receipt":
            result["mesh_sha256"] = "0" * 64
        else:
            source.write_bytes(source.read_bytes().replace(b"313.15", b"314.15"))
    with pytest.raises(ValueError):
        run(["stalled"], mutate=replace)
    interrupted = json.loads(next((tmp_path / "recovery").glob("*/recovery.json")).read_text(encoding="utf-8"))
    assert interrupted["status"] == "interrupted" and not (tmp_path / "run-2").exists()


def test_interrupt_retains_audit(run, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run(["interrupt"])
    audit = next((tmp_path / "recovery").glob("*/recovery.json"))
    assert json.loads(audit.read_text(encoding="utf-8"))["stop_reason"] == "KeyboardInterrupt"
