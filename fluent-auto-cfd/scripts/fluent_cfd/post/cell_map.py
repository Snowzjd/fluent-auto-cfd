"""Closed-cell sections in native coordinates. No interpolation or automatic re-solve."""
from __future__ import annotations

import csv
from hashlib import sha256
from io import StringIO
import json
from math import fsum
from pathlib import Path

from .cell_audit import _audited_cells
from .field_reader import _verified_files
from ..results import digest, document, hashes, read_bound

_ROLES = ("hot","cold","solid")
_RECEIPT = "map-manifest.json"


def _coordinates(audit, axis, fractions):
    if axis not in ("x","y","z"):
        raise ValueError("Select x, y or z in the global coordinate frame")
    if (not isinstance(fractions,(list,tuple)) or not 1<=len(fractions)<=12
            or any(type(f) not in (int,float) or not 0<f<1 for f in fractions)
            or list(fractions)!=sorted(set(fractions))):
        raise ValueError("Choose 1 to 12 distinct increasing internal fractions")
    low,high = audit["bounds_m"][axis]
    coords = [float(format(low + (high-low)*f,".13g")) for f in fractions]
    if (not all(low<x<high for x in coords) or len(set(coords))!=len(coords)):
        raise ValueError("Distinct interior positions are required at V221 coordinate precision")
    return coords


def _plane(audit, arrays, cut, fraction):
    import numpy as np
    cells = np.asarray(cut["cell_indices"])
    areas = np.asarray(cut["areas_m2"])
    polygons = cut["polygons"]
    if (not len(polygons) or areas.shape!=(len(polygons),) or cells.shape!=areas.shape
            or cells.dtype.kind not in "iu" or np.min(cells)<0 or np.max(cells)>=audit["cell_count"]
            or not (np.isfinite(areas) & (areas>0)).all()):
        raise ValueError("Invalid section identity or open/empty section")
    t = arrays["temperature_k"][cells]
    position = cut["position_m"]
    entries, domains = [], {}
    for code,role in enumerate(_ROLES):
        domain = audit["domains"][role]
        start,end = domain["cell_ids"]
        idx = np.flatnonzero((cells>=start-1) & (cells<end))
        if not len(idx):
            continue
        weights,values = areas[idx],t[idx]
        true_cells = cells[idx]
        area = fsum(map(float,weights))
        if not np.isfinite(values).all() or min(values)<=0:
            raise ValueError("Invalid section temperatures")
        avg = float(np.average(values, weights=weights))
        stats = {"area_m2":area, "cell_count":len(np.unique(true_cells)), "polygons":len(idx),
                 "temperature_area_k":avg, "temperature_min_k":float(min(values)),
                 "temperature_max_k":float(max(values)),
                 "temperature_area_std_k":float(np.sqrt(np.average((values-avg)**2,weights=weights)))}
        if role!="solid":
            p = arrays["gauge_pa"][true_cells]
            flowaxis = domain["axis"]
            velocity = np.column_stack([arrays[k][true_cells] for k in "uvw"])
            axial = velocity[:,"xyz".index(flowaxis[1])]*(1 if flowaxis[0]=="+" else -1)
            speed = np.linalg.norm(velocity,axis=1)
            if not np.isfinite(p).all() or not np.isfinite(speed).all():
                raise ValueError("Invalid fluid data on section")
            stats.update(flow_axis=flowaxis,pressure_area_pa=float(np.average(p,weights=weights)),
                         mean_speed_m_s=float(np.average(speed,weights=weights)),
                         reverse_axial_area_fraction=fsum(map(float,weights[axial<0]))/area)
        domains[role] = stats
        for j,i in enumerate(idx):
            polygon = np.asarray(polygons[i])
            if polygon.ndim!=2 or polygon.shape[0]<3 or polygon.shape[1]!=2 or not np.isfinite(polygon).all():
                raise ValueError("Invalid section polygon")
            flow = [None]*3 if role=="solid" else [float(p[j]),float(speed[j]),float(axial[j])]
            entries.append([int(cells[i])+1,code,float(t[i]),*flow,float(areas[i]),polygon.ravel().tolist()])
    if len(entries)!=len(polygons):
        raise ValueError("Section cells do not have unique domain assignments")
    total = fsum(x["area_m2"] for x in domains.values())
    if not 0<total<1.e300:
        raise ValueError("Invalid section area")
    return ({"fraction":fraction,"position_m":position,"area_m2":total,
             "domains":domains,"polygons":len(entries)}, entries)


def _map(audit, arrays, axis, fractions):
    from .cell_slice import slice_cells
    coords = _coordinates(audit,axis,fractions)
    j = "xyz".index(axis)
    ab = [k for k in "xyz" if k!=axis]
    metrics, fields = [], []
    for fraction, pos in zip(fractions,coords,strict=True):
        cut = slice_cells(arrays,axis=j,position_m=pos)
        if (cut["axis"]!=j or cut["position_m"]!=pos
                or list(cut["plane_axes"])!=["xyz".index(k) for k in ab]):
            raise ValueError("Incorrect axis order or unrequested section shift")
        plane, data = _plane(audit,arrays,cut,fraction)
        metrics.append(plane)
        fields.append(data)
    keep = ("run_id","case_sha256","mesh_sha256","solver_sha256","native_files","backend_sha256",
            "evidence_sha256","source_status","failed_checks","iteration","mode","bounds_m","cell_count")
    result = {**{k:audit[k] for k in keep}, "schema":"fluent-auto-cfd/cell-map-v1",
              "verdict_changed":False, "diagnostic_only":True,"axis":axis,"plane_axes":ab,
              "planes":metrics, "zones":{r:audit["domains"][r]["zone"] for r in _ROLES},
              "definitions":[
                  "Fractions increase along the global coordinate, regardless of inlet orientation.",
                  "Original cell values on each intersecting polygon. Area-weighted reductions, no smoothing.",
                  "Static gauge pressure. Projected velocity uses the declared stream axis, not the plane normal.",
                  "Reverse-axial area is not a reverse mass fraction, a stagnant volume or an outlet statistic.",
                  "Section agreement does not certify convergence, conservation or experimental accuracy."]}
    if "scn2_material_readback" in audit:
        result["scn2_material_readback"] = audit["scn2_material_readback"]
    return result, fields


def _csv(data, fields):
    stream=StringIO(newline="")
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(["plane","axis","position_m","domain","cell_id","section_area_m2",
                     "temperature_k","static_gauge_pa","speed_m_s","stream_axial_m_s"])
    for i,(plane,rows) in enumerate(zip(data["planes"],fields,strict=True),1):
        for cell,role,t,p,s,u,area,_ in rows:
            writer.writerow([i,data["axis"],plane["position_m"],_ROLES[role],cell,area,t,p,s,u])
    return stream.getvalue().encode("ascii")


def _artifacts(data, fields):
    from .cell_map_view import render_map
    return {"sections.json": (json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8"),
            "cells.csv": _csv(data,fields), "report.html":render_map(data,fields).encode("utf-8")}


def _confirm(folder, audit):
    # A G3 file plus a terminal pair alone cannot prove a G4 verdict. Replay
    # the raw setup/solve/reopen and, if used, the parent checkpoint chain.
    from .cell_audit import _archive
    _verified_files(folder/"results",audit["native_files"])
    if hashes(folder,*audit["evidence_sha256"])!=audit["evidence_sha256"]:
        raise ValueError("The source archive changed during map generation")
    record, case, _, _, _, g3, bound = _archive(folder)
    if (bound != audit["evidence_sha256"] or g3["files"] != audit["native_files"]
            or record["status"] != audit["source_status"] or g3["iteration"] != audit["iteration"]
            or case.sha256 != audit["case_sha256"] or case.mesh.sha256 != audit["mesh_sha256"]):
        raise ValueError("Changed calculation verdict or source while generating cell map")


def _render(directory, out, axis, fractions, *, native, replay, exe=None):
    folder = Path(directory).absolute()
    audit, arrays, _ = _audited_cells(folder)
    data, fields = _map(audit,arrays,axis,fractions)
    if not replay:
        out.mkdir(parents=True,exist_ok=False)
    if native:
        from .map_reference import native_reference
        child = out/"native"
        if replay and child.resolve(strict=True)!=child:
            raise ValueError("Linked reference evidence is not allowed")
        result = native_reference(folder,child,audit,data,replay=replay,exe=exe)
        proof = digest(child/"comparison.json")
        ref = json.loads(read_bound(child/"comparison.json",proof))
        data["native_reference"] = {"sha256":proof, **{k:ref[k] for k in (
            "passed","values_checked","native_iterations","comparisons")}}
        if result["passed"] is not ref["passed"] or ref["run_id"]!=audit["run_id"]:
            raise ValueError("Changed native section reference")
    contents = _artifacts(data,fields)
    _confirm(folder,audit)
    reference=data.get("native_reference",{})
    receipt = {"schema":"fluent-auto-cfd/cell-map-receipt-v1","run_id":data["run_id"],
               "source_status":data["source_status"],"verdict_changed":False,"axis":axis,"fractions":fractions,
               "native":native,"values_checked":reference.get("values_checked",0),
               "agreement":reference.get("passed"),"sections":len(fields),
               "polygons":sum(len(rows) for rows in fields),
               "files":{k:sha256(v).hexdigest() for k,v in contents.items()}}
    return contents, receipt


def create(directory, output, *, axis, fractions, native=False, exe=None):
    out = Path(output).resolve()
    if (out.exists() or out.is_relative_to(Path(directory).resolve())
            or any((p/"run-manifest.json").is_file() for p in out.parents)):
        raise ValueError("Use a fresh output directory outside the source archive")
    if type(native) is not bool or (not native and exe is not None):
        raise ValueError("A launcher is only used with explicit native verification")
    contents, receipt = _render(directory,out,axis,fractions,native=native,replay=False,exe=exe)
    for name,raw in contents.items():
        with (out/name).open("xb") as handle:
            handle.write(raw)
    document(out/_RECEIPT,receipt)
    return {**receipt,"solver_started":native,"report":str(out/"report.html"),"map_sha256":digest(out/_RECEIPT)}


def verify(directory, output, *, expected_sha256=None):
    out = Path(output).absolute()
    if out.resolve(strict=True)!=out or out.is_relative_to(Path(directory).resolve()):
        raise ValueError("Use an unlinked external map directory")
    path = out/_RECEIPT
    stamp = expected_sha256 if expected_sha256 is not None else digest(path)
    prior = json.loads(read_bound(path,stamp))
    if (not isinstance(prior,dict) or prior.get("schema")!="fluent-auto-cfd/cell-map-receipt-v1"
            or type(prior.get("native")) is not bool or not isinstance(prior.get("fractions"),list)):
        raise ValueError("Invalid map receipt")
    contents,receipt = _render(directory,out,prior["axis"],prior["fractions"],native=prior["native"],replay=True)
    if json.dumps(receipt,sort_keys=True)!=json.dumps(prior,sort_keys=True):
        raise ValueError("Map receipt differs from independent replay")
    for name,raw in contents.items():
        if read_bound(out/name,receipt["files"][name])!=raw:
            raise ValueError("A generated map layer changed")
    if digest(path)!=stamp:
        raise ValueError("Map receipt changed during verification")
    return {**receipt, "verified":True,"solver_started":False,"map_sha256":stamp}
