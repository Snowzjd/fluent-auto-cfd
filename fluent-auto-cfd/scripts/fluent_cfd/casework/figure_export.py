"""Bounded, reproducible PNG previews and optional publication figures."""

from __future__ import annotations

import math
import os
import threading
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure


DEFAULT_DPI = 160
_VECTOR = ("svg", "pdf")
_MAX_PIXELS = 48_000_000
_MAX_EDGE = 32_768
_MAX_VECTOR_CELLS = 5_000
_OPTIONS = ContextVar("case_figure_export", default=(DEFAULT_DPI, ()))
_RENDER_LOCK = threading.RLock()
_CREATOR = "Fluent Auto CFD"
_METADATA = {
    "png": {"Software": _CREATOR},
    "svg": {"Creator": _CREATOR, "Date": None},
    "pdf": {"Creator": _CREATOR, "Producer": _CREATOR, "CreationDate": None, "ModDate": None},
}


class ExportError(ValueError):
    """The selected plot could not be saved, including all requested formats."""


def normalize_options(dpi=DEFAULT_DPI, formats=()) -> tuple[int, tuple[str, ...]]:
    """Canonical form for the CLI and replay receipts. PNG is always present."""
    if not isinstance(dpi, int) or isinstance(dpi, bool) or not 96 <= dpi <= 600:
        raise ValueError("Figure DPI must be an integer between 96 and 600")
    if isinstance(formats, str):
        formats = (formats,)
    try:
        selected = {item.lower() for item in formats}
    except (TypeError, AttributeError) as exc:
        raise ValueError("Additional figure formats must be svg or pdf") from exc
    if not selected.issubset(_VECTOR):
        raise ValueError("Additional figure formats must be svg or pdf")
    return dpi, tuple(fmt for fmt in _VECTOR if fmt in selected)


def settings(enabled, dpi=None, formats=()):
    """Resolve optional CLI settings to a JSON value suitable for export_options."""
    if not enabled:
        if dpi is not None or formats:
            raise ValueError("Figure DPI and extra formats require plotting")
        return None
    dpi, formats = normalize_options(DEFAULT_DPI if dpi is None else dpi, formats)
    return {"dpi": dpi, "formats": list(formats)}


@contextmanager
def export_options(dpi=DEFAULT_DPI, formats=()):
    """Set the output options only within this task, restoring them on errors."""
    token = _OPTIONS.set(normalize_options(dpi, formats))
    try:
        yield
    finally:
        _OPTIONS.reset(token)


def _check_size(width, height, dpi):
    pixels = [value * dpi for value in (width, height)]
    if not all(math.isfinite(v) and 1 <= v <= _MAX_EDGE for v in pixels) or (
        math.ceil(pixels[0]) * math.ceil(pixels[1]) > _MAX_PIXELS
    ):
        raise ValueError(
            f"Figure exceeds safe image dimensions at {dpi} DPI "
            f"(maximum {_MAX_EDGE} per side, {_MAX_PIXELS:,} pixels). Reduce DPI or split the plot."
        )


def _bounds(fig, dpi):
    from matplotlib.backends.backend_agg import RendererAgg

    # Check the nominal canvas and the actual crop, including legends and notes
    # outside the axes. Use one physical page box for PNG, SVG and PDF.
    _check_size(*fig.get_size_inches(), dpi)
    fig.set_dpi(dpi)
    if fig.get_layout_engine() is not None:
        fig.draw_without_rendering()
    box = fig.get_tightbbox(RendererAgg(1, 1, dpi)).padded(0.18).frozen()
    _check_size(box.width, box.height, dpi)
    return box


@contextmanager
def _outputs(path, formats):
    """Reserve every sibling exclusively before rendering, rolling back partial sets."""
    created = {}
    try:
        with ExitStack() as stack:
            files = {}
            for fmt in ("png", *formats):
                dest = path.with_suffix("." + fmt)
                handle = stack.enter_context(dest.open("xb"))
                created[dest] = os.fstat(handle.fileno())
                files[fmt] = handle
            yield files
    except BaseException:
        for dest, original in created.items():
            try:
                if os.path.samestat(dest.lstat(), original):
                    dest.unlink()
            except FileNotFoundError:
                pass
        raise


@contextmanager
def plain_text_fonts(families):
    """Match text measurement to export and keep table content as literal labels."""
    import matplotlib as mpl

    style = {"font.family": families, "text.usetex": False, "text.parse_math": False}
    with _RENDER_LOCK, mpl.rc_context(style):
        yield


def save_figure(fig: Figure, path: Path) -> str:
    """Save this owned figure once, returning the primary PNG's file name."""
    import matplotlib as mpl
    from matplotlib.backend_bases import FigureCanvasBase
    from matplotlib.collections import PolyCollection

    path = Path(path)
    if path.suffix != ".png":
        raise ExportError("Primary figure must have a .png extension")
    dpi, formats = _OPTIONS.get()
    style = {
        "svg.hashsalt": "fluent-auto-cfd",
        "svg.fonttype": "none",
        "svg.image_inline": True,
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "savefig.transparent": False,
    }
    # Matplotlib's rcParams and typography caches are process-global.
    with _RENDER_LOCK, mpl.rc_context(style):
        try:
            with _outputs(path, formats) as files:
                box = _bounds(fig, dpi)
                if formats:
                    for artist in fig.findobj(PolyCollection):
                        if len(artist.get_paths()) > _MAX_VECTOR_CELLS:
                            artist.set_rasterized(True)
                for fmt, handle in files.items():
                    fig.savefig(
                        handle, format=fmt, dpi=dpi, bbox_inches=box, metadata=_METADATA[fmt].copy()
                    )
        except Exception as exc:
            cause = str(exc) or type(exc).__name__
            raise ExportError(f"Cannot export figure {path.name} ({cause})") from exc
        finally:
            fig.clear()
            # A cleared Agg canvas still owns its entire RGBA buffer. Detach
            # it now to release high-DPI frames promptly during batch exports.
            FigureCanvasBase(fig)
    return path.name
