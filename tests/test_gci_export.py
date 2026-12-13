"""Constructed AM-09 adapter tests. No physical grid or Solver claims."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from fluent_cfd import verification
from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.integrations.gci import export_gci, verify_gci


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    triad = {"schema": "am09-triad-manifest/v1", "status": "pass", "dimension": 3, "grids": {}}
    paths, records, calls = {}, {}, []
    for level, count in (("fine", 8000), ("medium", 3000), ("coarse", 1000)):
        folder = tmp_path / level
        folder.mkdir()
        mesh = folder / "input.msh.h5"
        mesh.write_bytes(b"fixture-" + level.encode())
        identity = _hash(mesh)
        triad["grids"][level] = {
            "status": "pass", "label": level, "cell_count": count, "first_cell_height_m": 1e-5,
            "mesh_file": mesh.relative_to(tmp_path).as_posix(), "mesh_sha256": identity,
            "contract_sha256": "c" * 64, "domain_volume_m3": 1e-6,
        }
        data = upgrade_v1().model_dump(mode="json")
        data.update(name="test-" + level)
        data["mesh"].update(sha256=identity, cell_count=count)
        case = CaseConfig.model_validate(data)
        metrics = {"hot_dp_pa": 1 + 100 / count, "cold_dp_pa": 2 + 200 / count,
                   "hot_duty_w": 8.8, "cold_duty_w": 8.8, "hot_t_out_k": 312.,
                   "cold_t_out_k": 293.4, "hot_q_wall_w": -8.8}
        evidence = {f"results/{key}": sha256((level + key).encode()).hexdigest()
                    for key in ("final.cas.h5", "final.dat.h5", "g3.json", "g4.json")}
        manifest = {"run_id": folder.name, "case_sha256": case.sha256, "mesh_sha256": identity,
                    "solver_sha256": "f" * 64, "version": "V221", "evidence": evidence}
        (folder / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        paths[level] = folder
        records[level] = verification.Verified(
            folder, manifest, case, {"cell_count": count, "extents_m": data["mesh"]["extents_m"]},
            data["zones"], {}, [], [],
            {"status": "steady_converged", "passed": True, "metrics": metrics, "iteration": 1000},
            {"passed": True}, [])
    path = tmp_path / "triad-manifest.json"
    path.write_text(json.dumps(triad), encoding="utf-8")

    def fake_replay(folder):
        calls.append(folder)
        return records[folder.name]

    monkeypatch.setattr(verification, "verified_run", fake_replay)
    return SimpleNamespace(path=path, triad=triad, records=records, runs=paths, calls=calls,
                           output=tmp_path / "out")


def _export(b, **kwargs):
    return export_gci(b.path, b.runs, b.output, **kwargs)


def test_adapter_observation_shape_and_exact_raw_byte_bindings(bundle):
    result = _export(bundle)
    assert result["status"] == "exported" and result["gci_calculated"] is False
    assert bundle.calls == list(bundle.runs.values())
    observations = Path(result["observations_file"])
    assert result["observations_sha256"] == _hash(observations)
    data = json.loads(observations.read_bytes())
    assert data["metric_origin"] == "solver_verified"
    assert data["schema"] == "am09-gci-observations/v1"
    assert data["grids"].keys() == bundle.runs.keys()
    for level, row in data["grids"].items():
        assert set(row) == {"mesh_sha256", "solver_receipt"}
        ref = row["solver_receipt"]
        assert set(ref) == {"path", "sha256"}
        path = observations.parent / ref["path"]
        assert path.parent == observations.parent and ref["sha256"] == _hash(path)
        receipt = json.loads(path.read_bytes())
        assert receipt["schema"] == "am09-solver-metrics/v1" and receipt["status"] == "pass"
        record = bundle.records[level]
        assert receipt["mesh_sha256"] == row["mesh_sha256"] == record.case.mesh.sha256
        assert receipt["metrics"] == {k: record.g3["metrics"][k] for k in result["metric_names"]}
        assert receipt["units"]["hot_dp_pa"] == "Pa"
        proof = receipt["provenance"]
        assert proof["run_manifest_sha256"] == _hash(record.folder / "run-manifest.json")
        assert proof["triad_manifest_sha256"] == _hash(bundle.path)
        assert proof["evidence_sha256"] == record.manifest["evidence"]
        assert proof["configuration"]["numerics"]["inlet_pressure_extrapolation"] is True
    with pytest.raises(FileExistsError):
        _export(bundle)


def test_selection_preserves_signed_native_wall_rate(bundle):
    _export(bundle, metrics=["hot_q_wall_w"])
    receipt = json.loads((bundle.output / "solver-fine.json").read_bytes())
    assert receipt["metrics"] == {"hot_q_wall_w": -8.8}


@pytest.mark.parametrize("metrics", [[], ["bad"], ["hot_dp_pa"] * 2, ["mass_error"], [True]])
def test_reject_invalid_metric_selection(bundle, metrics):
    with pytest.raises(ValueError):
        _export(bundle, metrics=metrics)
    assert not bundle.output.exists()


@pytest.mark.parametrize("bad", [float("nan"), None, True, "1"])
def test_invalid_observations_leave_no_partial_export(bundle, bad):
    bundle.records["coarse"].g3["metrics"]["cold_duty_w"] = bad
    with pytest.raises(ValueError, match="cold_duty_w"):
        _export(bundle)
    assert not bundle.output.exists()


def test_real_verification_refuses_only_a_fabricated_manifest(bundle, monkeypatch):
    monkeypatch.undo()
    with pytest.raises((ValueError, KeyError)):
        _export(bundle)
    assert not bundle.output.exists()


@pytest.mark.parametrize("damage", [
    "mesh_bytes", "same_mesh", "level", "sha", "cells", "g3", "g4", "solver", "extent",
    "zone", "missing_run", "missing_row", "rejected", "bad_height", "geometry", "units",
    "different_volume", "inconsistent_contract", "escape", "bad_dimension", "duplicate_key",
])
def test_no_mixed_or_incomplete_triad(bundle, damage):
    row = bundle.triad["grids"]["medium"]
    run = bundle.records["medium"]
    if damage == "mesh_bytes":
        (run.folder / "input.msh.h5").write_bytes(b"modified")
    elif damage == "same_mesh":
        for key in ("mesh_file", "mesh_sha256"):
            row[key] = bundle.triad["grids"]["fine"][key]
    elif damage == "level":
        bundle.runs["fine"] = bundle.runs["coarse"]
    elif damage == "sha":
        row["mesh_sha256"] = "0" * 64
    elif damage == "cells":
        row["cell_count"] += 1
    elif damage in ("g3", "g4"):
        getattr(run, damage)["passed"] = False
    elif damage == "solver":
        run.manifest["solver_sha256"] = "1" * 64
    elif damage == "extent":
        run.mesh["extents_m"]["x"][1] += .01
    elif damage == "zone":
        run.zones["cold"]["inlet"] = "other"
    elif damage == "missing_run":
        del bundle.runs["coarse"]
    elif damage == "missing_row":
        del bundle.triad["grids"]["coarse"]
    elif damage == "rejected":
        bundle.triad["status"] = "fail"
    elif damage == "bad_height":
        row["first_cell_height_m"] *= 1.02
    elif damage == "geometry":
        row["domain_volume_m3"] = -1
    elif damage == "units":
        row["first_cell_height_m"] = "10um"
    elif damage == "different_volume":
        row["domain_volume_m3"] *= 2
    elif damage == "inconsistent_contract":
        row["contract_sha256"] = "0" * 64
    elif damage == "escape":
        row["mesh_file"] = "../input.msh"
    elif damage == "bad_dimension":
        row["dimension"] = 2
    text = json.dumps(bundle.triad)
    if damage == "duplicate_key":
        text = '{"status":"pass",' + text[1:]
    bundle.path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        _export(bundle)
    assert not bundle.output.exists()


@pytest.mark.parametrize("damage", ["physics", "temperature", "solver", "residuals", "extent",
                                     "transient", "variable_cp", "iterations"])
def test_reject_settings_changes_across_runs(bundle, damage):
    run = bundle.records["coarse"]
    raw = run.case.model_dump(mode="json")
    if damage == "physics":
        raw["physics"]["operating_pressure_pa"] = 200000
    elif damage == "temperature":
        raw["cold"]["inlet_temperature_k"] += 1
    elif damage == "solver":
        raw["numerics"]["inlet_pressure_extrapolation"] = False
    elif damage == "residuals":
        raw["criteria"]["residuals"]["continuity"] *= 5
    elif damage == "extent":
        raw["mesh"]["extents_m"]["z"][1] += .002
    elif damage == "transient":
        raw["control"] = {"mode": "transient", "scheme": "first-order-implicit", "steps": 2,
                          "time_step_s": .001, "inner_iterations": 80}
    elif damage == "variable_cp":
        raw["materials"]["fluid"]["specific_heat_j_kg_k"] = {
            "temperature_k": [280, 330], "values": [4200, 4180]}
    elif damage == "iterations":
        raw["control"]["second_order_iterations"] += 10
    bundle.records["coarse"] = replace(run, case=CaseConfig.model_validate(raw))
    with pytest.raises(ValueError):
        _export(bundle)
    assert not bundle.output.exists()


def _verify(bundle, signature):
    return verify_gci(bundle.path, bundle.runs, bundle.output, expected_sha256=signature)


def _change_receipt(bundle, level, edit):
    receipt_path = bundle.output / f"solver-{level}.json"
    receipt = json.loads(receipt_path.read_bytes())
    edit(receipt)
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    path = bundle.output / "observations.json"
    observations = json.loads(path.read_bytes())
    observations["grids"][level]["solver_receipt"]["sha256"] = _hash(receipt_path)
    path.write_text(json.dumps(observations), encoding="utf-8")
    return _hash(path)


def test_export_round_trip_uses_external_pin_and_keeps_explicit_metric_order(bundle):
    selected = ["cold_dp_pa", "hot_q_wall_w", "hot_t_out_k"]
    exported = _export(bundle, metrics=selected)
    before = {path.name: path.read_bytes() for path in bundle.output.iterdir()}
    verified = _verify(bundle, exported["observations_sha256"].upper())
    assert verified == {"status":"verified", "verified":True, "observations_sha256":exported["observations_sha256"],
                        "triad_manifest_sha256":exported["triad_manifest_sha256"], "metric_names":selected,
                        "grids":exported["grids"], "gci_calculated":False, "solver_started":False}
    assert bundle.calls == list(bundle.runs.values()) * 2
    assert before == {path.name: path.read_bytes() for path in bundle.output.iterdir()}


def test_resigned_forgery_fails_both_external_pin_and_independent_replay(bundle):
    exported = _export(bundle)
    forged = _change_receipt(bundle, "medium", lambda row: row["metrics"].update(hot_duty_w=9.))
    with pytest.raises(ValueError, match="observations.json differs from the bound"):
        _verify(bundle, exported["observations_sha256"])
    with pytest.raises(ValueError, match="medium: .* differ from independent replay"):
        _verify(bundle, forged)


def test_conflicting_order_between_receipts_is_rejected(bundle):
    _export(bundle)
    def reorder(receipt):
        for field in ("metrics", "units"):
            receipt[field] = dict(reversed(receipt[field].items()))
    signature = _change_receipt(bundle, "coarse", reorder)
    with pytest.raises(ValueError, match="coarse: inconsistent solver receipt metric order"):
        _verify(bundle, signature)


@pytest.mark.parametrize(("flag", "message"), [
    ("escape", "invalid solver receipt path"), ("wrong_receipt", "invalid solver receipt path"),
    ("legacy", "sealed AM-09 v1"), ("extra", "exactly three GCI solver receipts"),
    ("missing", "exactly three GCI solver receipts"), ("duplicate", "Duplicate GCI evidence key"),
])
def test_archive_rejects_invalid_envelopes_and_receipt_filenames(bundle, flag, message):
    _export(bundle)
    manifest = bundle.output / "observations.json"
    record = json.loads(manifest.read_bytes())
    if flag in ("escape", "wrong_receipt"):
        record["grids"]["fine"]["solver_receipt"]["path"] = (
            "../solver-fine.json" if flag == "escape" else "solver-coarse.json")
    elif flag == "legacy":
        record["schema"] = "am09-gci-observations/v0"
    elif flag == "extra":
        (bundle.output / "unexpected.json").touch()
    elif flag == "missing":
        (bundle.output / "solver-fine.json").unlink()
    text = json.dumps(record)
    if flag == "duplicate":
        text = '{"schema":"am09-gci-observations/v1",' + text[1:]
    manifest.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _verify(bundle, _hash(manifest))


def test_refuses_legacy_receipt_even_if_all_layers_are_rehashed(bundle):
    _export(bundle)
    signature = _change_receipt(bundle, "fine", lambda row: row.update(schema="am09-solver-metrics/v0"))
    with pytest.raises(ValueError, match="invalid v1 solver receipt"):
        _verify(bundle, signature)


def test_output_receipts_cannot_be_hardlinks_with_same_sha(bundle):
    result = _export(bundle)
    receipt = bundle.output / "solver-fine.json"
    outside = bundle.output.parent / "same-solver-fine.json"
    receipt.replace(outside)
    try:
        os.link(outside, receipt)
    except OSError as exc:
        pytest.skip(f"Hard links unavailable: {exc}")
    with pytest.raises(ValueError, match="unlinked GCI evidence file"):
        _verify(bundle, result["observations_sha256"])


def test_replay_rejects_export_copied_inside_a_native_source_directory(bundle):
    result = _export(bundle)
    nested = bundle.runs["fine"] / "nested-gci"
    shutil.copytree(bundle.output, nested)
    with pytest.raises(ValueError, match="outside the source runs"):
        verify_gci(bundle.path, bundle.runs, nested, expected_sha256=result["observations_sha256"])


def test_replay_rejects_receipt_from_another_grid_even_if_hash_is_rebound(bundle):
    _export(bundle)
    source = json.loads((bundle.output / "solver-fine.json").read_bytes())

    def replace_receipt(receipt):
        receipt.clear()
        receipt.update(source)

    signature = _change_receipt(bundle, "coarse", replace_receipt)
    with pytest.raises(ValueError, match="coarse: .* differ from independent replay"):
        _verify(bundle, signature)


@pytest.mark.parametrize(("mutation", "message"), [
    ("swap_runs", "solver mesh identity"), ("g4_failed", "accepted G4"),
    ("modified_triad", "differ from independent replay"), ("modified_mesh", "mesh bytes disagree"),
])
def test_saved_observations_cannot_substitute_for_native_inputs(bundle, mutation, message):
    result = _export(bundle)
    if mutation == "swap_runs":
        bundle.runs["fine"], bundle.runs["coarse"] = bundle.runs["coarse"], bundle.runs["fine"]
    elif mutation == "g4_failed":
        bundle.records["medium"].g4["passed"] = False
    elif mutation == "modified_triad":
        bundle.triad["grids"]["fine"]["label"] = "Different triad"
        bundle.path.write_text(json.dumps(bundle.triad), encoding="utf-8")
    elif mutation == "modified_mesh":
        (bundle.runs["coarse"] / "input.msh.h5").write_bytes(b"changed")
    with pytest.raises(ValueError, match=message):
        _verify(bundle, result["observations_sha256"])


def _set_sensible_status(record, *, reopened="pass"):
    balance = {"advective_status":"pass", "wall_mismatch_status":{"hot":"pass", "cold":"pass"}}
    record.g3.update(balance=balance, window=[{"balance":balance}])
    record.g4["balance"] = {**balance, "advective_status":reopened}
    record.g3["metrics"].update(hot_q_adv_w=8.8, cold_q_adv_w=8.8)


def test_sensible_heat_export_and_replay_require_qualification_on_all_grids(bundle):
    for run in bundle.records.values():
        _set_sensible_status(run)
    result = _export(bundle, metrics=["hot_q_adv_w", "cold_q_adv_w"])
    assert _verify(bundle, result["observations_sha256"])["verified"] is True
    _set_sensible_status(bundle.records["medium"], reopened="unresolved")
    with pytest.raises(ValueError, match="medium: sensible heat is not qualified"):
        _verify(bundle, result["observations_sha256"])
    bundle.output = bundle.output.with_name("second-export")
    with pytest.raises(ValueError, match="medium: sensible heat is not qualified"):
        _export(bundle, metrics=["hot_q_adv_w"])
    assert not bundle.output.exists()
    assert _export(bundle, metrics=["hot_q_wall_w"])["status"] == "exported"


def test_detects_change_to_previous_manifest_during_later_grid_replay(bundle, monkeypatch):
    result = _export(bundle)
    previous = verification.verified_run

    def replay(path):
        if path == bundle.runs["medium"]:
            manifest = bundle.runs["fine"] / "run-manifest.json"
            manifest.write_bytes(manifest.read_bytes() + b"\n")
        return previous(path)

    monkeypatch.setattr(verification, "verified_run", replay)
    with pytest.raises(ValueError, match="manifest changed during triad replay"):
        _verify(bundle, result["observations_sha256"])
