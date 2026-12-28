"""Directory discovery must never guess clock order, pull unrelated paths, or admit a partial selection."""

import csv
import json
import shutil

import pytest

h5py = pytest.importorskip("h5py")
from auto_cfd_case import parser
from fluent_cfd.casework import catalog, commands
from test_casework_history import _replace, fixture


def cli(*args):
    return commands.invoke(parser().parse_args(["case", *map(str, args)]))


def series(tmp_path, *, transient=True):
    folder = tmp_path / "场 文件"
    folder.mkdir()
    for i, n in enumerate([7, 1, 21]):
        c, d = fixture(
            tmp_path,
            f"step{n}",
            n * 10,
            step=n if transient else None,
            time=0.01 * n if transient else None,
            value=n * 2,
        )
        if not i:
            shutil.copyfile(c, folder / c.name)
        shutil.copyfile(d, folder / f"run-{50 - n}.dat.h5")
    return folder


@pytest.mark.parametrize("transient", [True, False])
def test_discovery_orders_by_native_clocks_and_reuses_case_metadata(tmp_path, monkeypatch, transient):
    folder = series(tmp_path, transient=transient)
    (folder / "unrelated.cas.h5").write_bytes(b"unopened")
    original = catalog.caseio.case_info
    calls = []

    def counted(p, **opts):
        calls.append(p)
        assert opts["metadata_only"]
        return original(p, **opts)

    monkeypatch.setattr(catalog.caseio, "case_info", counted)
    r = cli("catalog", folder, "--strict")
    assert r["passed"] and r["series_candidate"] and len(calls) == 1
    assert not r["checksums_computed"] and not r["geometry_verified"] and not r["solver_started"]
    assert r["unreferenced_cases"] == ["unrelated.cas.h5"]
    assert [x["data"] for x in r["pairs"]] == ["run-49.dat.h5", "run-43.dat.h5", "run-29.dat.h5"]
    assert r["axis"] == ("time_s" if transient else "iteration")
    assert [x["iteration"] for x in r["pairs"]] == [10, 70, 210]
    assert [x["step"] for x in r["pairs"]] == ([1, 7, 21] if transient else [None] * 3)


def test_history_and_frames_share_a_selection_but_check_full_inputs(tmp_path):
    pytest.importorskip("matplotlib")
    folder = series(tmp_path)
    (folder / "broken.dat.h5").write_bytes(b"unfinished")
    r = cli("catalog", folder, "--strict")
    assert r["status"] == "review_required" and not r["passed"] and r["matched_files"] == 4
    assert r["issues"][0]["data"] == "broken.dat.h5"
    with pytest.raises(ValueError, match="broken.dat.h5"):
        cli("frames", "--series-dir", folder, "--field", "pressure", "--output", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    for cmd, extra in [("frames", ["--dpi", 96]), ("history", ["--zone", "outlet"])]:
        out = tmp_path / cmd
        opts = [
            cmd,
            "--series-dir",
            folder,
            "--data-pattern",
            "RUN-*.DAT.H5",
            "--field",
            "pressure",
            *extra,
        ]
        r = cli(*opts, "--output", out)
        assert r["status"] == "recorded" and r["source_status"] == "snapshots_only"
        meta = json.loads((out / f"{cmd}.json").read_bytes())
        assert meta["source"]["type"] == "directory" and meta["source"]["ordered_by"] == "time_s"
        assert [e["step"] for e in meta["frames"]] == [1, 7, 21]
        assert all("data_sha256" in e for e in meta.get("inventory", meta["frames"]))
        assert cli(*opts, "--verify", out)["verified"]
    with (tmp_path / "history" / "history.csv").open(encoding="utf-8-sig") as f:
        assert [float(r["value"]) for r in csv.DictReader(f)] == [2, 14, 42]


@pytest.mark.parametrize(
    "issue", ["duplicate", "conflict", "missing", "ambiguous", "header", "corrupt", "empty"]
)
def test_selection_conflicts_are_explained_and_never_dropped(tmp_path, issue):
    folder = series(tmp_path)
    data = folder / "run-43.dat.h5"
    case = folder / "source.cas.h5"
    if issue == "duplicate":
        shutil.copyfile(data, folder / "backup.dat.h5")
    if issue == "conflict":
        _replace(
            data,
            "Data Variables",
            ("flow-time 0.07", "flow-time 3.0"),
            ("flow-time . 0.07", "flow-time . 3.0"),
        )
    if issue == "missing":
        case.rename(folder / "renamed.cas.h5")
    if issue == "ambiguous":
        shutil.copyfile(case, folder / "source.cas.h5.cas.h5")
    if issue == "header":
        _replace(data, "Case File", ("source.cas.h5", "../step7/external.cas.h5"))
        shutil.copyfile(case, tmp_path / "step7" / "external.cas.h5")
    if issue == "corrupt":
        with h5py.File(data, "r+") as f:
            del f["results/1/phase-1/cells/SV_P"]
    if issue == "empty":
        data.write_bytes(b"")
    r = cli("catalog", folder, "--strict")
    assert not r["passed"] and r["issues"] and not r["series_candidate"]
    with pytest.raises(ValueError, match="case catalog"):
        catalog.selection(folder, None)


def test_directory_membership_is_checked_at_both_ends(tmp_path):
    folder = series(tmp_path)
    _, source, _ = catalog.selection(folder, None)
    catalog.check_selection(folder, source)
    shutil.copyfile(folder / "source.cas.h5", folder / "source.cas.h5.cas.h5")
    with pytest.raises(ValueError, match="Case reference changed"):
        catalog.check_selection(folder, source)
    shutil.copyfile(folder / "run-43.dat.h5", folder / "copy.dat.h5")
    with pytest.raises(ValueError, match="series changed"):
        catalog.check_selection(folder, source)


@pytest.mark.parametrize("pattern", ["*/*.dat.h5", "..\\*.dat.h5", "", ":*.dat.h5"])
def test_filter_is_a_basename_only(tmp_path, pattern):
    with pytest.raises(ValueError, match="local filenames"):
        catalog.scan(tmp_path, pattern)


def test_no_selection_is_inferred_across_different_input_types(tmp_path):
    folder = series(tmp_path)
    assert not cli("catalog", tmp_path, "--strict")["passed"]
    assert not cli("catalog", folder, "--data-pattern", "run-29.*")["series_candidate"]
    for extra in [
        ["--data-pattern", "run-29.*"],
        ["--allow-renamed-pair"],
        ["--saved-only"],
        ["--pair", "a", "b"],
        ["--manifest-sha256", "a" * 64],
        [folder],
    ]:
        with pytest.raises(ValueError):
            cli(
                "history",
                "--series-dir",
                folder,
                "--field",
                "pressure",
                "--zone",
                "outlet",
                *extra,
                "--output",
                tmp_path / "no",
            )
    with pytest.raises(ValueError, match="requires --series-dir"):
        cli(
            "history",
            folder,
            "--data-pattern",
            "*.dat.h5",
            "--field",
            "pressure",
            "--zone",
            "outlet",
            "--output",
            tmp_path / "no",
        )
