"""History reduction must use actual saved clocks, identities and fields."""

from __future__ import annotations

import csv
import json
import math
import shutil

import pytest

h5py = pytest.importorskip("h5py")

from auto_cfd import main, parser
from auto_cfd_case import parser as case_parser
from fluent_cfd.casework import history, replay
from fluent_cfd.casework.storage import signature
from test_casework_archive import _string
from test_casework_probe import pair


def _replace(p, field, *replacements):
    with h5py.File(p, "r+") as f:
        g = f["settings"]
        text = g[field][0].decode()
        for before, after in replacements:
            assert before in text
            text = text.replace(before, after)
        del g[field]
        _string(g, field, text)


def fixture(base, name, iteration, *, step=None, time=None, value=1.0):
    folder = base / name
    folder.mkdir()
    c, d = pair(folder)
    if step is not None:
        _replace(c, "Rampant Variables", ("(rp-unsteady? . #f)", "(rp-unsteady? . #t)"))
    changes = [("solution-points ((0 ", f"solution-points (({iteration} ")]
    if step is not None:
        changes.extend(
            [
                ("(unsteady? . #f)", "(unsteady? . #t)"),
                ("(flow-time 0)", f"(flow-time {time})"),
                ("(time-step 0)", f"(time-step {step})"),
                ("(flow-time . 0)", f"(flow-time . {time})"),
                ("(time-step . 0)", f"(time-step . {step})"),
            ]
        )
    _replace(d, "Data Variables", *changes)
    with h5py.File(d, "r+") as f:
        f["results/1/phase-1/faces/SV_P/1"][1] = value
    return c, d


def raw(*pairs):
    result = []
    for c, d in pairs:
        result.extend(["--pair", str(c), str(d)])
    return result


def parsed(sources, out, options=(), *, check=False, extra=()):
    args = [
        "case",
        "history",
        *sources,
        "--zone",
        "outlet",
        "--field",
        "pressure",
        *options,
        "--verify" if check else "--output",
        str(out),
        *extra,
    ]
    a = parser(case_only=True).parse_args(args)
    b = case_parser().parse_args(args)
    assert vars(a) == vars(b)
    return a


def exported(out):
    with (out / "history.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_transient_one_step_gap_and_nonuniform_tail(tmp_path):
    frames = [
        fixture(tmp_path, "a", 20, step=2, time=0.002, value=8),
        fixture(tmp_path, "b", 57, step=6, time=0.006, value=-3),
        fixture(tmp_path, "c", 66, step=7, time=0.0062, value=4),
    ]
    out = tmp_path / "数据 01"
    hashes = [signature(p) for files in frames for p in files]
    sources = raw(*frames)
    result = history.run(parsed(sources, out, ["--zone", "inlet", "--metric", "mass"]))
    assert result["status"] == "recorded" and not result["verified"] and not result["solver_started"]
    assert result["axis"] == "time_s" and result["series"] == 2 and result["frames"] == 3
    assert result["source_status"] == "snapshots_only"
    rows = exported(out)
    outlet = [r for r in rows if r["zone"] == "outlet"]
    assert [r["step"] for r in outlet] == ["2", "6", "7"]
    assert [float(r["value"]) for r in outlet] == [8, -3, 4]
    assert outlet[0]["interval_s"] == outlet[0]["observed_dt_s"] == ""
    assert float(outlet[1]["interval_s"]) == 0.004 and outlet[1]["observed_dt_s"] == ""
    assert float(outlet[2]["observed_dt_s"]) == pytest.approx(0.0002)
    assert all(r["metric"] == "mass_weighted_mean" and r["unit"] == "Pa" for r in outlet)
    assert all(r["flow_direction"] == "inward_positive" and float(r["flow_net"]) < 0 for r in outlet)
    report = json.loads((out / "history.json").read_bytes())
    assert not report["engineering_acceptance"] and report["frames"][2]["step"] == 7
    assert str(tmp_path) not in repr(report)
    assert set(report["files"]) == {"history.csv", "index.html"}
    html = (out / "index.html").read_text(encoding="utf8")
    assert "流动时间" in html and "<svg" in html and "质量加权平均" in html
    checked = history.run(
        parsed(
            sources,
            out,
            ["--zone", "inlet", "--metric", "mass"],
            check=True,
            extra=["--history-sha256", result["history_sha256"]],
        )
    )
    assert checked["verified"] and checked["integrity"] == "pinned"
    assert hashes == [signature(p) for files in frames for p in files]
    with pytest.raises(ValueError, match="new output"):
        history.run(parsed(sources, out))


def test_steady_uses_iterations_and_auto_rates_are_sums(tmp_path):
    pairs = [fixture(tmp_path, "first", 12), fixture(tmp_path, "last", 28)]
    out = tmp_path / "steady"
    r = history.run(parsed(raw(*pairs), out, ["--field", "mass_flow", "--zone", "outlet"]))
    assert r["axis"] == "iteration" and r["series"] == 2
    rows = exported(out)
    assert len(rows) == 4
    assert [row["iteration"] for row in rows] == ["12", "12", "28", "28"]
    assert all(row["time_s"] == row["observed_dt_s"] == row["step"] == "" for row in rows)
    assert rows[0]["metric"] == "length_weighted_mean"
    assert rows[1]["metric"] == "sum" and float(rows[1]["value"]) == -0.125


@pytest.mark.parametrize("metric", ["mass", "positive-mass", "negative-mass"])
def test_zero_flow_does_not_get_a_replacement_statistic(tmp_path, metric):
    pairs = [fixture(tmp_path, "one", 2), fixture(tmp_path, "two", 3)]
    out = tmp_path / "history"
    result = history.run(parsed(raw(*pairs), out, ["--zone", "walls", "--metric", metric]))
    assert result["status"] == "review_required" and result["missing_values"] >= 2
    assert all(r["value"] == "" for r in exported(out) if r["zone"] == "walls")
    assert "无有效权重" in (out / "index.html").read_text(encoding="utf8")
    assert "NaN" not in (out / "history.json").read_text(encoding="utf8")


@pytest.mark.parametrize(
    "change", ["same", "reverse", "time", "step", "steady", "mesh", "boundary", "physics"]
)
def test_incompatible_input_never_publishes_a_partial_report(tmp_path, change):
    first = fixture(tmp_path, "a", 1, step=1, time=0.001)
    second = fixture(tmp_path, "b", 2, step=2, time=0.002)
    if change == "same":
        second = first
    elif change == "reverse":
        first, second = second, first
    elif change == "time":
        second = fixture(tmp_path, "c", 3, step=3, time=0.001)
    elif change == "step":
        second = fixture(tmp_path, "c", 3, step=1, time=0.003)
    elif change == "steady":
        second = fixture(tmp_path, "c", 4)
    elif change == "mesh":
        with h5py.File(second[0], "r+") as f:
            f["meshes/1/nodes/coords/1"][0, 0] = -0.2
    elif change == "boundary":
        _replace(second[0], "Thread Variables", ("(speed (constant . 1.0))", "(speed (constant . 2.0))"))
    elif change == "physics":
        _replace(second[0], "Rampant Variables", ("operating-pressure 101325", "operating-pressure 121325"))
    out = tmp_path / "new"
    with pytest.raises(ValueError, match="increase|incompatible"):
        history.run(parsed(raw(first, second), out))
    assert not out.exists()


@pytest.mark.parametrize("change", ["more", "hash", "zone", "field", "csv", "html", "inputs", "rehashed"])
def test_verification_recomputes_all_derivatives_and_checks_file_inventory(tmp_path, change):
    x, y = fixture(tmp_path, "a", 1), fixture(tmp_path, "b", 2)
    out = tmp_path / "result"
    src = raw(x, y)
    history.run(parsed(src, out))
    extra = []
    if change == "more":
        (out / "other").write_text("unlisted")
    elif change == "hash":
        extra = ["--history-sha256", "0" * 64]
    elif change == "zone":
        extra = ["--zone", "inlet"]
    elif change == "field":
        extra = ["--field", "mass_flow"]
    elif change == "inputs":
        with h5py.File(y[1], "r+") as f:
            f["results/1/phase-1/faces/SV_P/1"][1] = 9
    else:
        p = out / ("index.html" if change == "html" else "history.csv")
        p.write_bytes(p.read_bytes() + b" ")
        if change == "rehashed":
            doc = out / "history.json"
            report = json.loads(doc.read_bytes())
            report["files"]["history.csv"] = signature(p)
            doc.write_text(json.dumps(report), encoding="utf8")
    with pytest.raises(ValueError, match="mismatch|cannot be reproduced|Unexpected"):
        history.run(parsed(src, out, check=True, extra=extra))


def test_saved_archive_excludes_abandoned_attempts_and_retains_review(tmp_path, monkeypatch):
    archive = tmp_path / "case"
    archive.mkdir()
    files = {}
    for index, iteration in [(2, 15), (4, 38)]:
        folder = archive / f"part-{index:04d}"
        folder.mkdir()
        for stage, it in [("initial", 10), ("final", iteration)] if index == 2 else [("final", iteration)]:
            pair_data = fixture(tmp_path, f"{stage}-{index}", it)
            _replace(pair_data[1], "Case File", ("source.cas.h5", f"{stage}.cas.h5"))
            for f in pair_data:
                dest = folder / f.name.replace("source", stage)
                shutil.copyfile(f, dest)
                files[dest.relative_to(archive).as_posix()] = signature(dest)
    digest = signature(next(archive.glob("*/initial.cas.h5")))
    manifest = {
        "files": files,
        "attempts": [
            {"name": f"part-{index:04d}", "verdict": name}
            for index, name in enumerate(["rollback", "saved", "retry", "saved"], 1)
        ],
        **{k: digest for k in history._IDENTITY},
    }
    path = archive / "case-manifest.json"
    path.write_text(json.dumps(manifest))

    def fake_replay(path_in, *, expected):
        assert path_in == archive and expected == signature(path)
        return {
            "receipt": {"status": "review_required", "review": "diagnostic", "manifest_sha256": expected},
            "root": archive,
            "parts": [{}, {}],
            "manifest": manifest,
        }

    monkeypatch.setattr(replay, "replay", fake_replay)
    out = tmp_path / "out"
    src = [str(archive), "--manifest-sha256", signature(path)]
    r = history.run(parsed(src, out))
    assert r["source_pinned"] and r["status"] == "review_required"
    assert [x["iteration"] for x in exported(out)] == ["10", "15", "38"]
    doc = json.loads((out / "history.json").read_bytes())
    assert doc["source"]["skipped_attempts"] == 2 and doc["source"]["review"] == "diagnostic"
    assert history.run(parsed(src, tmp_path / "short", ["--saved-only"]))["frames"] == 2
    manifest["files"]["part-0002/initial.dat.h5"] = "7" * 64
    with pytest.raises(ValueError, match="mismatch"):
        history.run(parsed(src, tmp_path / "fail"))


def test_bad_requests_and_unknown_metric_are_explicit(tmp_path):
    a, b = fixture(tmp_path, "a", 1), fixture(tmp_path, "b", 2)
    out = tmp_path / "new"
    for source, options in [
        ([], []),
        (raw(a), []),
        (raw(a, b), ["--saved-only"]),
        (raw(a, b), ["--manifest-sha256", "f" * 64]),
        (raw(a, b), ["--metric", "sum"]),
        (raw(a, b), ["--history-sha256", "f" * 64]),
        ([str(tmp_path / "archive"), *raw(a, b)], []),
        ([str(tmp_path / "archive")], ["--allow-renamed-pair"]),
    ]:
        with pytest.raises(ValueError):
            history.run(parsed(source, out, options))
        assert not out.exists()
    assert (
        main(
            ["case", "history", *raw(a, b), "--zone", "outlet", "--field", "pressure", "--output", str(out)]
        )
        == 0
    )


def test_fixed_case_is_fingerprinted_once_then_rehashed_before_acceptance(tmp_path, monkeypatch):
    from fluent_cfd.casework import caseio

    first = fixture(tmp_path, "first", 1)
    other = fixture(tmp_path, "second", 2, value=3)
    final = fixture(tmp_path, "third", 4, value=7)
    visits = []
    signatures = []
    original = caseio._geometry

    def trace(*a, **kw):
        visits.append(True)
        return original(*a, **kw)

    def observe(path, expected=None):
        signatures.append((path, expected))
        return signature(path, expected)

    monkeypatch.setattr(caseio, "_geometry", trace)
    monkeypatch.setattr(history, "signature", observe)
    out = tmp_path / "three"
    args = parsed(raw(first, (first[0], other[1]), (first[0], final[1])), out, ["--strict"])
    response = history.run(args)
    assert response["passed"] and visits == [True]
    assert (first[0], signature(first[0])) in signatures
    assert [float(r["value"]) for r in exported(out)] == [1, 3, 7]
    book = json.loads((out / "history.json").read_bytes())
    assert [e["data_sha256"] for e in book["frames"]] == [signature(d) for _, d in (first, other, final)]


def test_overwrite_of_an_earlier_frame_aborts_multi_pair_export(tmp_path, monkeypatch):
    x, y = fixture(tmp_path, "a", 1), fixture(tmp_path, "b", 3)
    original = history.probe.query

    def change(c, d, **kwargs):
        r = original(c, d, **kwargs)
        if d == y[1]:
            with h5py.File(x[1], "r+") as f:
                f["test"] = 1
        return r

    monkeypatch.setattr(history.probe, "query", change)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="changed during sampling"):
        history.run(parsed(raw(x, y), out))
    assert not out.exists()


def test_strict_returns_nonzero_without_suppressing_missing_weight_evidence(tmp_path, capsys):
    a, b = fixture(tmp_path, "a", 5), fixture(tmp_path, "b", 7)
    out = tmp_path / "report"
    args = [
        "case",
        "history",
        *raw(a, b),
        "--zone",
        "walls",
        "--field",
        "pressure",
        "--metric",
        "mass",
        "--strict",
    ]
    assert main([*args, "--output", str(out)]) == 1
    assert not json.loads(capsys.readouterr().out)["passed"]
    assert main([*args, "--verify", str(out)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] and not result["passed"]


def test_nearly_stationary_chart_displays_offset_and_real_range():
    text = history._graph([1, 2, 3], [300, 300.000000002, 300.000000001], "K")
    assert "纵轴放大" in text and "极差" in text and "300 K" in text
    assert "纵轴放大" not in history._graph([1, 2], [300, 301], "K")
    assert "横轴为相对" in history._graph([1.0000000000001, 1.0000000000002], [2, 3])


def test_graph_breaks_missing_weights_and_never_emits_special_numbers():
    text = history._graph([1, 3, 8], [1e308, math.nan, -1e308])
    assert text.count("M100.000") == 1 and "M650.000" in text
    assert "nan" not in text and "inf" not in text
    assert "365.000" in history._graph([0], [3.14])


def test_output_and_source_locations_must_be_separate(tmp_path):
    a, b = fixture(tmp_path, "a", 1), fixture(tmp_path, "b", 2)
    archive = tmp_path / "run"
    archive.mkdir()
    with pytest.raises(ValueError, match="inside"):
        history.run(parsed([str(archive)], archive / "view"))
    (archive / "case-manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="inside"):
        history.run(parsed(raw(a, b), archive / "view"))
