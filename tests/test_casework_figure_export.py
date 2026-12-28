"""Portable, replayable figures with editable labels and bounded raster layers."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from xml.etree import ElementTree

import pytest

mpl = pytest.importorskip("matplotlib")

import numpy as np
from fluent_cfd.casework.figure_export import (
    DEFAULT_DPI,
    ExportError,
    export_options,
    normalize_options,
    save_figure,
    settings,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from PIL import Image


def _plot(rows=0):
    fig = Figure(figsize=(3.2, 2.1), dpi=97)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    if rows:
        origin = np.indices((51, rows)).reshape(2, -1).T
        cells = (origin[:, None] + [[0, 0], [1, 0], [1, 1], [0, 1]]) / (51, rows)
        mesh = PolyCollection(cells, array=origin[:, 0], cmap="viridis", antialiaseds=False)
        ax.add_collection(mesh)
    ax.plot([0, 0.5, 1], [0, 1, 0], color="k", gid="native-curve")
    ax.set_title("Pressure [Pa]")
    return fig


def _dpi(path):
    with Image.open(path) as im:
        im.load()
        assert im.format == "PNG" and im.info["Software"] == "Fluent Auto CFD"
        assert im.info["dpi"][0] == im.info["dpi"][1]
        assert im.convert("L").getextrema()[0] < 32
        return round(im.info["dpi"][0])


@pytest.mark.parametrize("dpi", [0, 95, 601, False, 160.0, None, "300"])
def test_invalid_dpi(dpi):
    with pytest.raises(ValueError, match="96.*600"):
        normalize_options(dpi)


@pytest.mark.parametrize("formats", [None, ["pdf", "png"], ["svg", 42], "svg,pdf", "eps", "../pdf"])
def test_invalid_extra_formats(formats):
    with pytest.raises(ValueError, match="svg.*pdf"):
        normalize_options(300, formats)


def test_cli_settings_are_replayable_and_reject_ignored_options(tmp_path):
    assert settings(False) is None
    assert settings(True) == {"dpi": 160, "formats": []}
    with pytest.raises(ValueError, match="require plotting"):
        settings(False, dpi=160)
    with pytest.raises(ValueError, match="require plotting"):
        settings(False, formats=["svg"])
    replay = json.loads(json.dumps(settings(True, dpi=240, formats=["SVG", "svg"])))
    assert replay == {"dpi": 240, "formats": ["svg"]}
    with export_options(**replay):
        save_figure(_plot(), tmp_path / "data.png")
    assert _dpi(tmp_path / "data.png") == 240
    assert {p.name for p in tmp_path.iterdir()} == {"data.png", "data.svg"}


def test_canonical_options_nested_restoration_and_isolation(tmp_path):
    assert normalize_options() == (DEFAULT_DPI, ())
    assert normalize_options(96, ["PDF", "svg", "pdf"]) == (96, ("svg", "pdf"))
    meeting = Barrier(2)

    def worker(fig, dpi, fmt):
        with export_options(dpi, fmt):
            with pytest.raises(RuntimeError), export_options(120, ("svg", "pdf")):
                raise RuntimeError("Cancelled")
            meeting.wait(timeout=30)
            save_figure(fig, tmp_path / f"{fmt}.png")

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(worker, _plot(), dpi, fmt) for dpi, fmt in ((96, "svg"), (600, "pdf"))]
        for future in jobs:
            future.result()
    save_figure(_plot(), tmp_path / "default.png")
    assert {p.name for p in tmp_path.iterdir()} == {
        "svg.png",
        "svg.svg",
        "pdf.png",
        "pdf.pdf",
        "default.png",
    }
    assert [_dpi(tmp_path / f"{name}.png") for name in ("svg", "pdf", "default")] == [96, 600, 160]


@pytest.mark.parametrize("rows", [1, 100])
def test_output_replays_and_dense_mesh_only_rasterizes_cells(tmp_path, rows):
    opts = {"svg.hashsalt": None, "svg.fonttype": "path", "svg.image_inline": False, "pdf.fonttype": 3}
    with mpl.rc_context(opts):
        save_figure(_plot(rows), tmp_path / "base.png")
        for name in ("截面 甲", "data B"):
            folder = tmp_path / name
            folder.mkdir()
            with export_options(formats=("svg", "pdf")):
                assert save_figure(_plot(rows), folder / "view.png") == "view.png"
            assert {p.name for p in folder.iterdir()} == {"view.png", "view.pdf", "view.svg"}
        assert all(mpl.rcParams[k] == v for k, v in opts.items())

    for ext in ("png", "pdf", "svg"):
        content = (tmp_path / "截面 甲" / f"view.{ext}").read_bytes()
        assert content == (tmp_path / "data B" / f"view.{ext}").read_bytes()
        assert str(tmp_path).encode() not in content
    assert (tmp_path / "base.png").read_bytes() == (folder / "view.png").read_bytes()

    svg = ElementTree.parse(folder / "view.svg")
    assert any(node.text == "Pressure [Pa]" for node in svg.findall(".//{*}text"))
    assert svg.find(".//*[@id='native-curve']/{*}path") is not None
    assert svg.find(".//{*}date") is None
    images = svg.findall(".//{*}image")
    assert bool(images) == (rows == 100)
    assert all(i.attrib["{http://www.w3.org/1999/xlink}href"].startswith("data:image/png;") for i in images)

    pdf = (folder / "view.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert b"/CreationDate" not in pdf and b"/ModDate" not in pdf
    assert b"/FontFile2" in pdf and b"/CIDFontType2" in pdf
    assert (b"/Subtype /Image" in pdf) == bool(images)


@pytest.mark.parametrize("existing", ["view.png", "view.svg", "view.pdf"])
def test_collision_preserves_all_existing_data_and_leaves_no_partial_files(existing, tmp_path):
    original = tmp_path / existing
    original.write_bytes(b"keep")
    with export_options(formats=("svg", "pdf")), pytest.raises(ExportError) as caught:
        save_figure(_plot(), tmp_path / "view.png")
    assert isinstance(caught.value.__cause__, FileExistsError)
    assert list(tmp_path.iterdir()) == [original] and original.read_bytes() == b"keep"


def test_failed_vector_save_rolls_back_partial_set(tmp_path, monkeypatch):
    fig = _plot()

    def fail(handle, *, format, **_):
        handle.write(b"partial")
        if format == "pdf":
            raise OSError("out of space")

    monkeypatch.setattr(fig, "savefig", fail)
    with export_options(formats=("svg", "pdf")), pytest.raises(ExportError, match="out of space") as caught:
        save_figure(fig, tmp_path / "view.png")
    assert isinstance(caught.value.__cause__, OSError)
    assert not list(tmp_path.iterdir())


def test_completed_figure_releases_the_agg_canvas(tmp_path):
    fig = _plot()
    save_figure(fig, tmp_path / "view.png")
    assert not fig.axes and not hasattr(fig.canvas, "renderer")


def test_primary_filename_always_matches_png_encoding(tmp_path):
    with pytest.raises(ValueError, match=r"\.png"):
        save_figure(_plot(), tmp_path / "view.jpg")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("size,x", [((100, 1), 0), ((14, 14), 0), ((3, 3), 200)])
def test_oversized_canvas_or_external_labels_fail_before_render(tmp_path, monkeypatch, size, x):
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    fig.text(0, 0, "Axis")
    fig.text(x, 0, "Outside")

    def no_save(*args, **kwargs):
        pytest.fail("Attempted to allocate an oversized image")

    monkeypatch.setattr(fig, "savefig", no_save)
    with export_options(600), pytest.raises(ExportError, match="Reduce DPI"):
        save_figure(fig, tmp_path / "huge.png")
    assert not list(tmp_path.iterdir())
