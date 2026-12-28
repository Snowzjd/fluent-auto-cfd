"""Read selected numeric columns from a single completed, named table."""

from __future__ import annotations

import codecs
import csv
import math
import re
from array import array

import numpy as np

_SEPARATORS = {"comma": ",", "tab": "\t", "semicolon": ";", "space": " "}
_NUMERIC = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?")
_MISSING = {"", "na", "n/a", "nan", "--", "null"}
_MAX_LINE = 2**20
_MAX_COLUMNS = 4096


def _records(stream):
    number = 0
    while line := stream.readline(_MAX_LINE + 1):
        number += 1
        if len(line) > _MAX_LINE or "\0" in line:
            raise ValueError(f"Invalid or oversized table line {number}. Check the encoding and delimiter.")
        text = line.strip(" \r\n")
        if text and not text.startswith("#"):
            yield number, text


def _unpack(line, separator, number):
    if separator == "space":
        text = line.strip()
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
        if '"' not in text:
            return text.split()
        # Separate whitespace outside quoted report names only.
        line = re.sub(r'"(?:[^"]|"")*"|[ \t]+', lambda m: m[0] if m[0][0] == '"' else " ", text)
    try:
        row = next(csv.reader([line], delimiter=_SEPARATORS[separator], strict=True, skipinitialspace=True))
    except csv.Error as exc:
        raise ValueError(f"Invalid quoted field at line {number}") from exc
    return [x.strip() for x in row]


def _header(records, delimiter):
    for number, text in records:
        if number > 128:
            break
        sep = delimiter
        if sep == "auto":
            bare = re.sub(r'"(?:[^"]|"")*"', "", text)
            sep = next((k for k in ("tab", "comma", "semicolon") if _SEPARATORS[k] in bare), "space")
            if text.strip().startswith('("'):
                sep = "space"
        fields = _unpack(text, sep, number)
        if len(fields) == 1 and text.startswith('"') and text.endswith('"'):
            # A quoted title can precede a Fluent report definition header.
            continue
        if (
            not 2 <= len(fields) <= _MAX_COLUMNS
            or len(set(fields)) != len(fields)
            or any(not s or len(s) > 256 or not s.isprintable() for s in fields)
            or all(_NUMERIC.fullmatch(s) for s in fields)
        ):
            raise ValueError(f"Expected a single row of distinct, nonempty column names at line {number}")
        return {"columns": fields, "header_line": number, "delimiter": sep}
    raise ValueError("No table header found. Use named CSV, TSV or a quoted monitor report table.")


def _value(cell, number, name, missing):
    if missing and cell.lower() in _MISSING:
        return math.nan
    if _NUMERIC.fullmatch(cell):
        x = float(cell.replace("D", "e").replace("d", "e"))
        if math.isfinite(x):
            return x
    raise ValueError(f"Expected a finite number at line {number}, column {name!r}")


def _select(records, meta, options):
    names = [options["x"], *options["y"]]
    cols = meta["columns"]
    filters = options["where"]
    for key in [*names, *filters]:
        if key not in cols:
            raise ValueError(f"Unknown column {key!r}. Use --list-columns for exact names.")
    pick = [(cols.index(k), k) for k in names]
    match = [(cols.index(key), val) for key, val in filters.items()]
    line_numbers = array("q")
    values = [array("d") for _ in names]
    sep = meta["delimiter"]
    count = 0
    for number, text in records:
        row = _unpack(text, sep, number)
        if len(row) != len(cols):
            raise ValueError(f"Row width mismatch at line {number}. Use one table per file.")
        count += 1
        if any(row[i] != v for i, v in match):
            continue
        for j, (i, name) in enumerate(pick):
            v = _value(row[i], number, name, j > 0)
            if j == 0:
                if values[0] and v <= values[0][-1]:
                    raise ValueError(
                        f"X must increase strictly at line {number}. "
                        "Filter a single series with --where or separate restarts first."
                    )
                if options["time_s"] and v < 0:
                    raise ValueError(f"Negative clock at line {number}")
            elif options["log_y"] and v < 0:
                raise ValueError(f"Negative value on logarithmic axis at line {number}, column {name!r}")
            values[j].append(v)
        line_numbers.append(number)
    if not line_numbers:
        raise ValueError("No observations match the selected table and --where filters")
    meta.update(total_rows=count, selected_rows=len(line_numbers))
    return np.frombuffer(line_numbers, dtype=np.int64), {
        k: np.frombuffer(a, dtype=np.float64) for k, a in zip(names, values, strict=True)
    }


def read(path, encoding, delimiter, options=None):
    if encoding == "auto":
        with path.open("rb") as data:
            bom = data.read(2)
        encoding = "utf-16" if bom in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else "utf-8"
    try:
        with path.open("r", encoding="utf-8-sig" if encoding == "utf-8" else encoding) as src:
            rows = _records(src)
            meta = _header(rows, delimiter)
            meta["encoding"] = encoding
            result = _select(rows, meta, options) if options is not None else None
            return meta, result
    except UnicodeError as exc:
        raise ValueError(
            "Cannot decode this table. Choose the matching --encoding or export UTF-8."
        ) from exc
