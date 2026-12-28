"""Build single-file offline viewer pages without writing source text as HTML."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np


def encode(data, dtype="<f8"):
    raw = np.ascontiguousarray(data, dtype=dtype)
    return base64.b64encode(raw).decode("ascii")


def write(path, template, marker, payload):
    page = Path(__file__).with_name(template).read_text(encoding="utf8")
    if page.count(marker) != 1:
        raise ValueError(f"Incomplete viewer template: {template}")
    text = (
        json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    path.write_text(page.replace(marker, text), encoding="utf8", newline="\n")
