"""One local, append-only existing Case calculation. Every solve uses a private Job."""
from __future__ import annotations

from pathlib import Path
import math
import os
import re
import time

from ..environment import select_fluent
from ..results import document
from ..runtime import run_fluent
from . import caseio, evidence, fields, journal, model
from .model import Request,Control
from .phases import udf_hashes
from .storage import SCHEMA, atomic, bound, directory, fresh, read_json, signature, snapshot


def _write(folder:Path,text:str):
    path=folder/"run.jou"
    with path.open("x",encoding="ascii",newline="\n") as out:
        out.write(text)
    return path


def _inputs(case,data,info,udf_dir):
    result={k:case if k.startswith("source.cas") else data for k in info["files"]}
    if info["case"]["udf"]:
        result.update({k:udf_dir/k for k in info["case"]["udf"]["files"]})
    return result


def _initial_source(source):
    return "../input/"+next(k for k in source["files"] if k.startswith("source.cas"))


def _pair(folder,stem,original,plan,*,baseline=None):
    case_path=folder/(stem+".cas.h5")
    data_path=folder/(stem+".dat.h5")
    info=caseio.case_info(case_path)
    caseio.guard(baseline or original,info,mode=plan["mode"])
    if info["release"]!=plan["release"]:
        raise ValueError("Saved Case release differs from the requested solver")
    return info,caseio.data_info(data_path,info)


def _check_controls(info,control,expected,plan):
    for key,new in (("pressure_relaxation",control.pressure),("momentum_relaxation",control.momentum)):
        if not math.isclose(info[key],new if new is not None else expected[key],rel_tol=1e-9):
            raise ValueError(f"Solver did not retain requested {key}")
    if plan["mode"]=="transient" and not math.isclose(info["dt"],plan["dt"]/control.subdivisions,rel_tol=1e-10):
        raise ValueError("Saved physical time-step differs from plan")


def _accepted(folder,source,req,plan,control,before,count,*,first,baseline,measure,paused):
    info=source["case"]
    text,solver=evidence.session(folder,plan["release"],info,experimental=req.experimental)
    grid=evidence.grid(text) if first else None
    if first and info["format"]=="legacy":
        baseline=caseio.case_info(folder/"baseline.cas.h5")
        caseio.guard(info,baseline,mode=info["mode"],allow_legacy=True)
    initial_fields=None
    if first:
        start,initial=_pair(folder,"initial",info,plan,baseline=baseline)
        if before and (not evidence.same_clock(initial,before) or initial["iteration"]!=before["iteration"]):
            raise ValueError("Initial Data differs from the supplied restart clock")
        if not before and (initial["iteration"] or initial["step"] or initial["time_s"]):
            raise ValueError("Unexpected initialization time or iteration count")
        if info["phases"]:
            initial_fields=fields.audit(folder/"initial.cas.h5",folder/"initial.dat.h5",start,measure=measure)
    else:
        initial=before
    final_info,final=_pair(folder,"final",info,plan,baseline=baseline)
    _check_controls(final_info,control,info,plan)
    parsed=evidence.parse(text,info,req,plan,control,initial,final,count=count,paused=paused)
    meta=fields.audit(folder/"final.cas.h5",folder/"final.dat.h5",final_info,measure=measure)
    return {"initial":initial,"final":final,"fields":meta,"initial_fields":initial_fields,
            "solver":solver,"mesh":grid,"controls":control.model_dump(),**parsed},baseline


def _readback(folder,source,req,plan,baseline,last,setup):
    info=source["case"]
    text,solver=evidence.session(folder,plan["release"],info,experimental=req.experimental)
    result_info,saved=_pair(folder,"readback",info,plan,baseline=baseline)
    if not evidence.same_clock(saved,last["final"]) or saved["iteration"]!=last["final"]["iteration"]:
        raise ValueError("Independent readback modified the clock")
    report=evidence.parse_reopen(text,info,saved,last["records"][-1])
    errors=fields.compare(setup,folder,result_info)
    return {"solver":solver,"saved":saved,"report":report,"maximum_absolute_error":errors}


def _tracked(root,folder,names):
    return {f"{folder}/{name}":signature(bound(root,f"{folder}/{name}")) for name in names}


def _logs():
    return ["run.jou","fluent.trn","console.log","execution.json","resources.jsonl"]


def _outputs(first,legacy):
    names=["final.cas.h5","final.dat.h5"]
    if first:
        names.extend(["initial.cas.h5","initial.dat.h5"])
        if legacy:
            names.append("baseline.cas.h5")
    return names


def _issue(req,plan,result):
    if not req.adaptive:
        return None
    phase=result["fields"].get("phases",{})
    if phase.get("alpha_jump_max",0)>req.max_alpha_jump:
        return "phase_jump"
    return model.reason(req,plan,result["records"])


def _targets(req,plan,last):
    return (plan["mode"]=="steady" and len(last["records"])>=3 and all(
        r["residual_max_ratio"]<=1 and r["net_fraction"] is not None and r["net_fraction"]<=req.mass_limit
        for r in last["records"][-3:]))


def _summary(req,plan,summary,readback):
    records=[r for part in summary for r in part["records"]]
    final=records[-1]
    steady=plan["mode"]=="steady"
    return {"completed":sum(part["completed"] for part in summary),
            "saved_iterations":sum(len(part["rows"]) for part in summary),
            "final":summary[-1]["final"],"reopened":readback is not None,
            "residual_target_last":final["residual_max_ratio"]<=1,
            "residual_target_all_steps":all(r["residual_max_ratio"]<=1 for r in records) if not steady else None,
            "mass_target_last":final["net_fraction"]<=req.mass_limit
                if steady and final["net_fraction"] is not None else None,
            "mass_net_kg_s":final["mass_kg_s"]["Net"],
            "phase_inventory":summary[-1]["fields"].get("phases"),
            "engineering_acceptance":None,"experimental":req.experimental}


def _check_sources(inputs,hashes):
    for name,original in inputs.items():
        signature(original,hashes[name])


def _copy_udf(udf,src,folder):
    for name,expected in udf.items():
        snapshot(src/name,folder/name,expected)


def _local_restart(source,checkpoint: str):
    """Return archive source -> per-session names for UDF auto-compilation."""
    if not source["case"]["udf"]:
        return {}
    if checkpoint==_initial_source(source):
        return {"input/"+n:n.replace("source.","restart.",1) for n in source["files"]}
    if not re.fullmatch(r"\.\./part-\d{4}/final\.cas\.h5",checkpoint):
        raise ValueError("Invalid checkpoint")
    return {checkpoint[3:].replace(".cas.",f".{ext}."):f"restart.{ext}.h5" for ext in ("cas","dat")}


def prepare(case,output,*,data=None,req=None,udf_dir=None,sha256_case=None,sha256_data=None):
    req=req or Request()
    source=caseio.inspect(case,data,sha256_case=sha256_case,sha256_data=sha256_data,
                          allow_renamed=req.allow_renamed_pair)
    info=source["case"]
    plan=model.resolve(req,info,has_data=bool(data))
    udf=udf_hashes(info,udf_dir)
    if set(udf)&source["files"].keys():
        raise ValueError("UDF and restart names collide")
    inputs=_inputs(case,data,source,udf_dir)
    digests={**source["files"],**udf}
    root=fresh(output)
    staging=root/"input"
    staging.mkdir()
    for k,p in inputs.items():
        snapshot(p,staging/k,digests[k])
    bundle={"schema":SCHEMA,"request":req.model_dump(),"plan":plan,"source":source,"udf":udf}
    document(root/"case-request.json",bundle)
    return root,bundle,inputs


def preview(case,output,**kwargs):
    root,bundle,_=prepare(case,output,**kwargs)
    info=bundle["source"]["case"]
    plan=bundle["plan"]
    control=Control(**plan["initial_control"])
    folder=root/"preview"
    folder.mkdir()
    _copy_udf(bundle["udf"],root/"input",folder)
    for ref,name in _local_restart(bundle["source"],_initial_source(bundle["source"])).items():
        snapshot(root/ref,folder/name,signature(root/ref))
    path=_write(folder,journal.solve(info,plan,control,source=_initial_source(bundle["source"]),
                                     count=min(plan["checkpoint"],plan["total"])))
    return {"status":"prepared","journal":str(path),"plan":plan,"launched":False}


def _poll_state(root,folder,state,*,force=False):
    if (root/"stop.req").is_file():
        raise RuntimeError("Direct stop requested")
    if (root/"pause.req").is_file() and state["phase"]=="solving":
        (folder/"pause.req").touch(exist_ok=True)
        state["status"]="saving"
    if not force and time.monotonic()-state.get("_tick",0)<1.0:
        return
    path=folder/"fluent.trn"
    if path.is_file():
        with path.open("rb") as f:
            f.seek(max(0,path.stat().st_size-131072))
            tail=f.read().decode("ascii","replace")
        try:
            rows=evidence.residuals(tail.rsplit("\nCFDW_BEGIN ",1)[-1])
            if rows:
                state["latest"]=rows[-1]
        except ValueError:
            pass
    atomic(root,{k:v for k,v in state.items() if not k.startswith("_")})
    state["_tick"]=time.monotonic()


def _retryable(folder,exc):
    if isinstance(exc,evidence.NumericalError):
        return True
    if not isinstance(exc,RuntimeError):
        return False
    if any(x in str(exc).lower() for x in ("timeout","resource","cleanup","stop requested","interrupted")):
        return False
    if not (folder/"execution.json").is_file() or not (folder/"fluent.trn").is_file():
        return False
    record=read_json(folder/"execution.json")
    return record["cleanup_verified"] is True and bool(evidence._NUMERICAL.search(
        (folder/"fluent.trn").read_text(encoding="utf-8",errors="replace")))


def run(case,output,*,data=None,req=None,udf_dir=None,sha256_case=None,sha256_data=None,exe=None,
        on_run=None):
    req=req or Request()
    root,bundle,inputs=prepare(case,output,data=data,req=req,udf_dir=udf_dir,
                              sha256_case=sha256_case,sha256_data=sha256_data)
    if on_run:
        on_run(root)
    source,plan,udf=bundle["source"],bundle["plan"],bundle["udf"]
    info=source["case"]
    state={"status":"running","completed":0,"total":plan["total"],"phase":"preparing"}
    atomic(root,state)
    try:
        solver=select_fluent(exe,plan["release"])
        solver_hash=signature(solver)
        input_hashes={**source["files"],**udf}
        staged={k:root/"input"/k for k in inputs}
        files={"case-request.json":signature(root/"case-request.json"),
               **_tracked(root,"input",input_hashes)}
        control=Control(**plan["initial_control"])
        before=source["restart"]
        checkpoint=_initial_source(source)
        done=0
        attempts=[]
        accepted=[]
        baseline=None
        measure=None
        if info["phases"] and info["format"]=="cff":
            measure=fields.measures(root/"input"/"source.cas.h5",info)
        native=dict(timeout_s=req.timeout_s,startup_s=req.startup_s,stall_s=req.stall_s,
                    mode=plan["solver_mode"],cores=req.cores,as_invoker=True)

        def execute(folder,text):
            if (root/"stop.req").is_file():
                raise RuntimeError("Direct stop requested")
            signature(solver,solver_hash)
            _check_sources(staged,input_hashes)
            if done:
                for name in ("final.cas.h5","final.dat.h5"):
                    ref=f"{last_folder.name}/{name}"
                    signature(bound(root,ref),files[ref])
            folder.mkdir()
            _copy_udf(udf,root/"input",folder)
            local=_local_restart(source,checkpoint)
            for ref,name in local.items():
                snapshot(bound(root,ref),folder/name,files[ref])
                files[f"{folder.name}/{name}"]=files[ref]
            path=_write(folder,text)
            state.update(session=folder.name,phase="reopening" if folder.name=="reopen" else "solving")
            atomic(root,{k:v for k,v in state.items() if not k.startswith("_")})
            run_fluent(solver,folder,path,poll=lambda:_poll_state(root,folder,state),**native)
            signature(solver,solver_hash)
            for k,v in udf.items():
                signature(folder/k,v)
            for ref,name in local.items():
                signature(folder/name,files[ref])

        last_folder=None
        retries=0
        status="completed"
        while done<plan["total"]:
            count=min(plan["checkpoint"],plan["total"]-done)
            name=f"part-{len(attempts)+1:04d}"
            folder=root/name
            text=journal.solve(info,plan,control,source=checkpoint,count=count)
            item={"name":name,"source":checkpoint,"count":count,"controls":control.model_dump()}
            try:
                execute(folder,text)
                paused=(folder/"pause.req").exists()
                result,baseline=_accepted(folder,source,req,plan,control,before,count,
                                          first=not done,baseline=baseline,measure=measure,paused=paused)
            except (ValueError,RuntimeError) as exc:
                next_control=model.adjust(plan,info,control)
                if retries>=req.retries or next_control==control or not _retryable(folder,exc):
                    raise
                retries+=1
                item.update(verdict="rollback",reason="numerical_failure")
                attempts.append(item)
                files.update(_tracked(root,name,[*_logs(),*udf]))
                control=next_control
                continue
            files.update(_tracked(root,name,[*_logs(),*_outputs(not done,info["format"]=="legacy"),*udf]))
            retries=0
            done+=result["completed"]
            last_folder=folder
            checkpoint="../"+name+"/final.cas.h5"
            accepted.append(result)
            before=result["final"]
            cause=_issue(req,plan,result) if done<plan["total"] else None
            if cause:
                control=model.adjust(plan,info,control)
            item.update(verdict="saved",reason=cause,completed=result["completed"],paused=paused)
            attempts.append(item)
            state.update(completed=done,checkpoint=name,last_clock=before,phase="checkpoint")
            atomic(root,{k:v for k,v in state.items() if not k.startswith("_")})
            if done<plan["total"] and (root/"pause.req").is_file():
                status="paused"
                break
            if req.stop_on_target and _targets(req,plan,result) and done<plan["total"]:
                status="target_reached"
                break
        readback=None
        if status!="paused":
            folder=root/"reopen"
            execute(folder,journal.reopen(info,checkpoint))
            readback=_readback(folder,source,req,plan,baseline,accepted[-1],last_folder)
            files.update(_tracked(root,"reopen",[*_logs(),"readback.cas.h5","readback.dat.h5",*udf]))
        _check_sources(inputs,input_hashes)
        _check_sources(staged,input_hashes)
        metrics=_summary(req,plan,accepted,readback)
        manifest={"schema":SCHEMA,"status":status,"files":files,"attempts":attempts,"summary":metrics,
                  "solver_sha256":solver_hash,"checkpoint":last_folder.name,"readback":readback,
                  "geometry_sha256":(baseline or info)["geometry_sha256"],
                  "boundary_sha256":info["boundary_sha256"],"physics_sha256":info["physics_sha256"]}
        document(root/"case-manifest.json",manifest)
        result={"status":status,"phase":"finished","checkpoint":last_folder.name,**metrics,
                "manifest_sha256":signature(root/"case-manifest.json")}
        atomic(root,result)
        return {"output":str(root),**result}
    except Exception as exc:
        status="stopped" if (root/"stop.req").exists() else "failed"
        result={k:v for k,v in state.items() if not k.startswith("_")}
        result.update(status=status,error=str(exc))
        atomic(root,result)
        document(root/"case-failure.json",result)
        raise
