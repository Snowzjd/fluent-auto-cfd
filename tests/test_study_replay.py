"""Offline replay saves no new artifacts and does not confer Solver authority."""

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import shutil

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from fluent_cfd.batch import ledger
from fluent_cfd.config.loader import load_config
from fluent_cfd.optimization import study, verification
from fluent_cfd.optimization.dataset import _split
from fluent_cfd.results import digest, document


_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    batch = tmp_path / "private-batch"
    batch.mkdir()
    base = load_config(_EXAMPLES / "mc_cht.yaml")
    document(batch / "batch.json", {"base": base.model_dump(mode="json")})
    plan_hash = digest(batch / "batch.json")
    t = iter(["2026-12-10T08:00:00.001+00:00", "2026-12-10T08:00:01.002+00:00",
              "2026-12-10T08:00:02.003+00:00", "2026-12-10T08:00:03.004+00:00"])
    with monkeypatch.context() as scope:
        scope.setattr(ledger, "now", lambda: next(t))
        with ledger.open_ledger(batch, plan_hash, create=True) as store:
            store.event("created")
            attempt = store.start("test-case", 1)
            store.finish(attempt, "passed", 1.0, {})
            store.event("passed", new_attempts=1)

    space = json.loads((_EXAMPLES / "mc_velocity_space.json").read_bytes())["parameters"]
    columns = [p["field"] for p in space]
    bounds = [[p["lower"], p["upper"]] for p in space]
    samples = []
    for i in range(4):
        for j in range(5):
            index = len(samples)
            samples.append({
                "row": index + 1, "x": [.04 + .005 * i, .04 + .005 * j],
                "y": [float(i + j + 1)], "status": "passed", "split": "excluded", "group": None,
                "run_id": f"20261210T080001Z-{index:012x}", "case_sha256": f"{index:064x}",
                "native_files": {"final.cas.h5": "a" * 64, "final.dat.h5": "b" * 64},
                "manifest_sha256": "c" * 64, "sensible_heat_passed": False,
            })
    samples.append({
        "row": 21, "x": [.042, .044], "y": None, "split": "excluded", "status": "failed", "group": None,
        "run_id": None, "case_sha256": "d" * 64, "manifest_sha256": None, "failed_stage": "G3",
    })

    def dataset(folder, *, objectives, holdout_fraction, separation, seed):
        assert folder == batch and objectives == ["hot.dp_pa"]
        rows = deepcopy(samples)
        split = _split(rows, bounds, holdout_fraction, separation, seed)
        return {
            "schema": "fluent-auto-cfd/dataset-v1", "units": "SI", "purpose": "regression",
            "plan_sha256": plan_hash, "mesh_sha256": base.mesh.sha256, "solver_sha256": "e" * 64,
            "objectives": objectives, "objective_units": {"hot.dp_pa": "Pa"},
            "parameters": space, "input_columns": columns, "bounds": bounds, "samples": rows, "split": split,
            "limitations": ["Fixture is a synthetic software regression."],
        }

    monkeypatch.setattr(study, "prepare_dataset", dataset)
    monkeypatch.setattr(verification, "prepare_dataset", dataset)
    pool = tmp_path / "private-pool.json"
    document(pool, {"parameters": space, "feasible": [True, False, True],
                    "rows": [dict(zip(columns, row)) for row in [(0.048, 0.043), (0.045, 0.052), (0.052, 0.056)]]})
    return batch, pool


def _record(fixture, tmp_path, *, recommendations):
    batch, pool = fixture
    out = tmp_path / "private-study"
    options = {"candidates": pool, "budget": 2, "directions": ["min"]} if recommendations else {}
    result = study.study(batch, out, objectives=["hot.dp_pa"], **options)
    return out, result["study_sha256"]


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, payload):
    path.unlink()
    document(path, payload)


def _reseal(out, name=None, update=None):
    manifest_path = out / "study.json"
    manifest = _read(manifest_path)
    if name == "report.html":
        manifest["report_sha256"] = digest(out / name)
    elif name:
        artifact = _read(out / name)
        update(artifact)
        _write(out / name, artifact)
        manifest["files"][name] = digest(out / name)
    elif update:
        update(manifest)
    _write(manifest_path, manifest)
    return digest(manifest_path)


@pytest.mark.parametrize("recommendations", [False, True])
def test_replay_existing_study_fit_and_candidate_modes(fixture, tmp_path, recommendations):
    batch, pool = fixture
    out, signature = _record(fixture, tmp_path, recommendations=recommendations)
    files = {path.name: digest(path) for path in out.iterdir()}
    ledger_sha256 = digest(batch / "ledger.sqlite3")

    report = verification.verify_study(batch, out, study_sha256=signature,
                                       candidates=pool if recommendations else None)

    assert report["passed"] is True
    assert (report["train"], report["holdout"], report["excluded"], report["group_count"]) == (16, 4, 1, 20)
    assert report["metrics"]["hot.dp_pa"]["unit"] == "Pa"
    assert report["metrics"]["hot.dp_pa"]["rmse"] > 0
    assert report["purpose"] == "regression"
    assert report["candidate_pool"] == (3 if recommendations else 0)
    assert report["eligible_candidates"] == (2 if recommendations else 0)
    assert report["recommendations"] == (2 if recommendations else 0)
    assert report["pool_sha256"] == (digest(pool) if recommendations else None)
    assert report["files"]["report.html"] == files["report.html"]
    assert report["batch_closed_utc"].startswith("2026-12-10T08:00:03.004")
    assert not any(report[key] for key in ("solver_started", "execution_authorized", "approved_for_design",
                                           "independent_timestamp"))
    assert "private-" not in json.dumps(report)
    assert {path.name: digest(path) for path in out.iterdir()} == files
    assert digest(batch / "ledger.sqlite3") == ledger_sha256


@pytest.mark.parametrize(("name", "update", "message"), [
    ("dataset.json", lambda d: d["samples"][0].update(row=True), "grouped holdout"),
    ("dataset.json", lambda d: d["split"]["train"].reverse(), "grouped holdout"),
    ("assessment.json", lambda a: a.update(approved_for_design=0), "evaluation or fit"),
    ("assessment.json", lambda a: a["models"]["hot.dp_pa"].update(rmse=9.), "evaluation or fit"),
    ("recommendations.json", lambda r: r["recommendations"][0].update(predicted_only=1), "Candidate selection"),
    ("recommendations.json", lambda r: r["recommendations"].reverse(), "Candidate selection"),
])
def test_replay_rejects_forged_artifacts_even_when_resealed(fixture, tmp_path, name, update, message):
    batch, pool = fixture
    out, _ = _record(fixture, tmp_path, recommendations=True)
    signature = _reseal(out, name, update)
    with pytest.raises(ValueError, match=message):
        verification.verify_study(batch, out, study_sha256=signature, candidates=pool)


def test_verifies_study_hash_pool_hash_and_original_html_bytes(fixture, tmp_path):
    batch, pool = fixture
    out, signature = _record(fixture, tmp_path, recommendations=True)
    with pytest.raises(ValueError, match="study.json"):
        verification.verify_study(batch, out, study_sha256="f" * 64, candidates=pool)
    with pytest.raises(ValueError, match="original candidate pool"):
        verification.verify_study(batch, out, study_sha256=signature)
    alternative = tmp_path / "candidate-copy.json"
    shutil.copyfile(pool, alternative)
    with alternative.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="pool does not match"):
        verification.verify_study(batch, out, study_sha256=signature, candidates=alternative)
    with (out / "report.html").open("ab") as stream:
        stream.write(b"<!-- changed -->")
    with pytest.raises(ValueError, match="report.html"):
        verification.verify_study(batch, out, study_sha256=signature, candidates=pool)
    signature = _reseal(out, "report.html")
    with pytest.raises(ValueError, match="Regenerated HTML"):
        verification.verify_study(batch, out, study_sha256=signature, candidates=pool)


@pytest.mark.parametrize(("change", "message"), [
    (lambda m: m.update(recorded_utc="2026-12-10T07:00:00+00:00"), "after the source batch completed"),
    (lambda m: m.update(recorded_utc="2026-12-10T08:00:03.000+00:00"), "after the source batch completed"),
    (lambda m: m.update(recorded_utc="2026-12-10T09:00:00+01:00"), "UTC study timestamp"),
    (lambda m: m.update(execution_authorized=0), "non-executing study"),
    (lambda m: m.pop("report_sha256"), "HTML report SHA-256"),
])
def test_requires_local_chronology_and_nonexecuting_seal(fixture, tmp_path, change, message):
    batch, _ = fixture
    out, _ = _record(fixture, tmp_path, recommendations=False)
    signature = _reseal(out, update=change)
    with pytest.raises(ValueError, match=message):
        verification.verify_study(batch, out, study_sha256=signature)


def test_replay_rejects_batch_plan_substitution(fixture, tmp_path):
    batch, _ = fixture
    out, signature = _record(fixture, tmp_path, recommendations=False)
    with (batch / "batch.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="batch.json"):
        verification.verify_study(batch, out, study_sha256=signature)



def test_pool_parameter_declaration_rejects_boolean_numeric_alias(tmp_path):
    pool = tmp_path / "typed-pool.json"
    document(pool, {
        "parameters": [{"field": "hot.outlet_gauge_pressure_pa", "unit": "Pa", "lower": False, "upper": 1}],
        "rows": [{"hot.outlet_gauge_pressure_pa": .5}],
        "feasible": [True],
    })
    with pytest.raises(ValueError, match="valid number"):
        verification._check_pool(pool, digest(pool))



def _legacy_record(fixture, tmp_path, *, recorded_utc=None):
    out, _ = _record(fixture, tmp_path, recommendations=True)

    def no_html(manifest):
        manifest.pop("report_sha256")
        manifest.pop("report_revision", None)
        if recorded_utc is not None:
            manifest["recorded_utc"] = recorded_utc

    (out / "report.html").unlink()
    return out, _reseal(out, update=no_html)


def test_legacy_reconcile_cannot_bypass_original_batch_chronology(fixture, tmp_path):
    batch, pool = fixture
    out, seal = _legacy_record(fixture, tmp_path, recorded_utc="2026-12-10T08:00:02+00:00")
    with pytest.raises(ValueError, match="after the source batch completed"):
        verification._restore(batch, out, pool, seal)


def test_legacy_reconcile_cannot_bypass_original_candidate_pool(fixture, tmp_path):
    batch, pool = fixture
    out, seal = _legacy_record(fixture, tmp_path)
    with pool.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="pool does not match the frozen"):
        verification._restore(batch, out, pool, seal)


@pytest.mark.parametrize("which", ["plan", "pool", "ledger"])
def test_legacy_reconcile_checks_source_hashes_after_fitting(fixture, tmp_path, monkeypatch, which):
    batch, pool = fixture
    out, seal = _legacy_record(fixture, tmp_path)
    original = verification._predict

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        if which == "ledger":
            with ledger.open_ledger(batch, digest(batch / "batch.json")) as store:
                store.event("passed", new_attempts=0)
        else:
            target = batch / "batch.json" if which == "plan" else pool
            with target.open("ab") as stream:
                stream.write(b" ")
        return result

    monkeypatch.setattr(verification, "_predict", mutate)
    with pytest.raises(ValueError, match="changed during study replay"):
        verification._restore(batch, out, pool, seal)


def test_retained_mc_review_has_verified_batch_chronology_and_replay():
    root = _EXAMPLES.parent
    batch = root / "runs/batches/mc-grid-20"
    out = root / "runs/reports/mc-study-review"
    pool = _EXAMPLES / "mc_midpoint_pool.json"
    paths = [batch / "batch.json", batch / "ledger.sqlite3", out / "study.json", out / "report.html", pool]
    if not all(path.is_file() for path in paths):
        pytest.skip("Retained MC study and source batch are local verification fixtures")
    frozen = "e2e507dfec5bae27ae12d062f86ce4b206eb79487346306448e62932c8ebd198"
    before = [digest(path) for path in paths]
    result = verification.verify_study(batch, out, study_sha256=frozen, candidates=pool)
    assert result["passed"] and (result["train"], result["holdout"], result["excluded"]) == (16, 4, 0)
    assert result["recommendations"] == 3 and result["candidate_pool"] == 12
    assert result["batch_closed_utc"] == "2026-12-12T20:41:10.934000+00:00"
    assert result["recorded_utc"] == "2026-12-12T21:35:26+00:00"
    samples = _read(out / "dataset.json")["samples"]
    issued = verification._filetime(datetime.fromisoformat(result["recorded_utc"]))
    times = [
        tick
        for sample in samples if sample["split"] in ("train", "holdout")
        for tick in verification._process_times(
            verification.verified_run(batch / "runs" / sample["run_id"]).identities
        )
    ]
    assert len(times) == 60 and len(set(times)) == 60 and max(times) < issued
    assert [digest(path) for path in paths] == before

