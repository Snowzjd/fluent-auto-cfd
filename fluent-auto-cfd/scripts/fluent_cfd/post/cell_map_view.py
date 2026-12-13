"""Dependency-free interactive view. The only dynamic insertion is escaped JSON."""
from __future__ import annotations

import json
from pathlib import Path
import re


_SCN2 = re.compile(r"<!-- SCN2_BEGIN -->(.*?)<!-- SCN2_END -->|"
                  r"^[ \t]*/\* SCN2_BEGIN \*/(.*?)^[ \t]*/\* SCN2_END \*/\n", re.DOTALL | re.MULTILINE)


def render_map(data,fields):
    template=Path(__file__).with_name("cell_map.html").read_text(encoding="utf-8")
    marker="__CFD_MAP_DATA__"
    if template.count(marker)!=1:
        raise ValueError("Inconsistent map view template")
    nitrogen = "scn2_material_readback" in data
    template = _SCN2.sub(lambda match: (match[1] or match[2]) if nitrogen else "", template)
    if "SCN2_BEGIN" in template or "SCN2_END" in template:
        raise ValueError("Unbalanced SCN2 map view fragments")
    payload=json.dumps({"metadata":data,"values":fields},ensure_ascii=True,
                       separators=(",",":"),allow_nan=False)
    payload=payload.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    return template.replace(marker,payload)
