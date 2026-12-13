from hashlib import sha256
import json
import os

import pytest

from fluent_cfd.batch import analysis_verify, commands
from fluent_cfd.batch.parameters import Parameter
from fluent_cfd.batch.sensitivity import morris_design


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def analysis(tmp_path, monkeypatch):
    source = tmp_path / "sealed-batch"
    source.mkdir()
    plan = b'{"schema":"fluent-auto-cfd/batch-v1"}'
    (source / "batch.json").write_bytes(plan)
    plan_sha = sha256(plan).hexdigest()
    report = tmp_path / "report"
    calls = []
    design_path = tmp_path / "design.json"
    params = [Parameter(field="hot.inlet_velocity_m_s", unit="m/s", lower=0.04, upper=0.06)]
    design = morris_design(params, trajectories=2, levels=4, seed=11)
    _write_json(design_path, design)
    expected_design = design_path.read_bytes()

    def emit(output, kind, *, reference_row=2, metric="hot.duty_w"):
        output.mkdir()
        (output / "report.html").write_bytes(b"<html>Portable analysis</html>")
        if kind == "compare":
            (output / "comparison.csv").write_bytes(b"row,status\r\n1,failed\r\n2,passed\r\n3,passed\r\n")
            _write_json(output / "comparison.json", {"plan_sha256":plan_sha, "reference_row":reference_row,
                        "runs":[{"row":2,"sample":1.0,"published":True},{"row":3}],
                        "excluded":[{"row":1,"status":"failed"}]})
            return {"count":2,"excluded":1}
        _write_json(output / "sensitivity.json", {"plan_sha256":plan_sha, "metric":metric,
                    "design_sha256":design["design_sha256"], "trajectories":2})
        return {"count":4}

    def build(kind):
        emit(report, kind)

        def replay(args):
            calls.append(args)
            assert args.directory == source and args.output.parent not in (source, report)
            if args.batch_action == "compare":
                return emit(args.output, kind, reference_row=args.reference_row)
            assert args.design.parent == args.output.parent and args.design.read_bytes() == expected_design
            return emit(args.output, kind, metric=args.metric)

        monkeypatch.setattr(commands, "_analysis", replay)
        return source, report, design_path, calls

    return build


def test_replays_compare_and_keeps_failed_rows_excluded(analysis):
    source, report, _, calls = analysis("compare")
    files = {path.name: sha256(path.read_bytes()).hexdigest() for path in report.iterdir()}
    result = analysis_verify.verify_analysis(source, report, expected_sha256=files["comparison.json"])
    assert result == {"verified":True, "kind":"compare", "files":files, "count":2, "excluded":1,
                      "plan_sha256":sha256((source / "batch.json").read_bytes()).hexdigest(),
                      "reference_row":2, "solver_started":False}
    (call,) = calls
    assert not call.output.exists()


def test_replays_sensitivity_with_caller_supplied_design(analysis):
    source, report, design, calls = analysis("sensitivity")
    with pytest.raises(ValueError, match="requires the original Morris design"):
        analysis_verify.verify_analysis(source, report)
    result = analysis_verify.verify_analysis(source, report, design=design)
    assert result["kind"] == "sensitivity" and result["metric"] == "hot.duty_w"
    assert result["count"] == 4 and result["trajectories"] == 2 and result["solver_started"] is False
    assert result["design_sha256"] == json.loads(design.read_bytes())["design_sha256"]
    (call,) = calls
    assert not call.design.exists()


def test_json_key_order_may_change_but_pin_covers_exact_bytes(analysis):
    source, report, _, _ = analysis("compare")
    primary = report / "comparison.json"
    pinned = sha256(primary.read_bytes()).hexdigest()
    primary.write_text(json.dumps(json.loads(primary.read_bytes()), sort_keys=True, indent=2), encoding="utf-8")
    result = analysis_verify.verify_analysis(source, report)
    assert result["files"][primary.name] == sha256(primary.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="expected value"):
        analysis_verify.verify_analysis(source, report, expected_sha256=pinned)


@pytest.mark.parametrize("name", ["comparison.json", "comparison.csv", "report.html"])
def test_rejects_truncated_report(analysis, name):
    source, report, _, _ = analysis("compare")
    path = report / name
    path.write_bytes(path.read_bytes()[:-3])
    with pytest.raises(ValueError, match="Invalid JSON|differs from independent replay"):
        analysis_verify.verify_analysis(source, report)


@pytest.mark.parametrize(("member", "value", "reason"), [
    ("reference_row", True, "Invalid comparison reference row"),
    ("plan_sha256", "0" * 64, "frozen batch plan"),
    ("runs", [{"row":2,"sample":True,"published":1},{"row":3}], "differs from independent replay"),
    ("excluded", [{"row":1,"status":"passed"}], "differs from independent replay"),
    ("directory", "../untrusted-source", "differs from independent replay"),
])
def test_rejects_manipulated_primary_json(analysis, member, value, reason):
    source, report, _, _ = analysis("compare")
    primary = report / "comparison.json"
    changed = json.loads(primary.read_bytes())
    changed[member] = value
    _write_json(primary, changed)
    with pytest.raises(ValueError, match=reason):
        analysis_verify.verify_analysis(source, report)


def test_rejects_duplicate_nested_keys(analysis):
    source, report, _, calls = analysis("compare")
    primary = report / "comparison.json"
    primary.write_bytes(primary.read_bytes().replace(b'"row": 1', b'"row": 1, "row": 1'))
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        analysis_verify.verify_analysis(source, report)
    assert not calls


def test_rejects_unlisted_artifact_and_linked_artifact(analysis, tmp_path):
    source, report, _, calls = analysis("compare")
    extra = report / "private.txt"
    extra.touch()
    with pytest.raises(ValueError, match="artifact inventory"):
        analysis_verify.verify_analysis(source, report)
    extra.unlink()
    html = report / "report.html"
    outside = tmp_path / "unrelated.html"
    html.replace(outside)
    try:
        os.link(outside, html)
    except OSError as exc:
        pytest.skip(f"Hard links unavailable: {exc}")
    with pytest.raises(ValueError, match="unlinked regular evidence file"):
        analysis_verify.verify_analysis(source, report)
    assert not calls


def test_rejects_wrong_morris_design_before_replay(analysis):
    source, report, design, calls = analysis("sensitivity")
    wrong = morris_design([Parameter(field="hot.inlet_velocity_m_s", unit="m/s", lower=0.04, upper=0.06)],
                          trajectories=2, levels=4, seed=12)
    _write_json(design, wrong)
    with pytest.raises(ValueError, match="design identity"):
        analysis_verify.verify_analysis(source, report, design=design)
    assert not calls
