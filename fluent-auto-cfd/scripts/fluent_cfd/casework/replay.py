"""Deterministically replay local Case runs without launching a solver or a UDF."""
from __future__ import annotations

from pathlib import Path
import re

from . import caseio, fields, journal, model, runner
from .model import Control, Request
from .phases import udf_hashes
from .storage import SCHEMA,bound,canonical,directory,read_json,signature


def _same(left,right,label):
    if canonical(left)!=canonical(right):
        raise ValueError(f"Recomputed {label} differs from the archived evidence")


def _verify_command(folder,plan,text,solver_sha):
    if (folder/"run.jou").read_bytes()!=text.encode("ascii"):
        raise ValueError("Journal does not match the closed numerical plan")
    receipt=read_json(folder/"execution.json")
    args=receipt["argv"]
    if (not args or not isinstance(args[0],str) or re.split(r"[/\\]",args[0])[-1].lower()!="fluent.exe"
            or args[1:]!=[plan["solver_mode"],"-g",f"-t{plan['cores']}","-i","run.jou"]
            or not re.fullmatch(r"[0-9a-f]{64}",solver_sha)):
        raise ValueError("Unexpected solver execution command")


def replay(path:Path,*,expected=None):
    root=directory(Path(path).resolve())
    mpath=bound(root,"case-manifest.json")
    digest=signature(mpath,expected)
    manifest=read_json(mpath)
    if manifest.get("schema")!=SCHEMA or manifest["status"] not in ("paused","completed","target_reached"):
        raise ValueError("Expected a complete or explicitly paused existing-Case archive")
    files=manifest["files"]
    if not isinstance(files,dict) or len(files)>100_000:
        raise ValueError("Invalid archive evidence inventory")
    for name,expected_hash in files.items():
        signature(bound(root,name),expected_hash)
    bundle=read_json(bound(root,"case-request.json"))
    req=Request.model_validate(bundle["request"])
    source=bundle["source"]
    if bundle.get("schema")!=SCHEMA or "case-request.json" not in files:
        raise ValueError("Missing bound Case request")
    case=bound(root,"input/"+next((k for k in source["files"] if k.startswith("source.cas")),""))
    data_name=next((k for k in source["files"] if k.startswith("source.dat")),None)
    data=bound(root,"input/"+data_name) if data_name else None
    actual=caseio.inspect(case,data,allow_renamed=True)
    # Only the isolated basename changed. The original Data reference is recorded in restart.
    if type(source.get("renamed_pair")) is not bool or (source["renamed_pair"] and not req.allow_renamed_pair):
        raise ValueError("Missing explicit pair confirmation")
    actual["renamed_pair"]=source["renamed_pair"]
    _same(actual,source,"Case identity")
    info=source["case"]
    udf=udf_hashes(info,root/"input" if info["udf"] else None)
    _same(udf,bundle["udf"],"UDF sources")
    plan=model.resolve(req,info,has_data=data is not None)
    _same(plan,bundle["plan"],"solve plan")
    expected_files={"case-request.json",*("input/"+name for name in (*source["files"],*udf))}
    control=Control(**plan["initial_control"])
    before=source["restart"]
    checkpoint=runner._initial_source(source)
    baseline=None
    measure=fields.measures(case,info) if info["phases"] and info["format"]=="cff" else None
    parts=[]
    attempts=manifest["attempts"]
    if not isinstance(attempts,list) or not 1<=len(attempts)<=4000:
        raise ValueError("Invalid Case attempt list")
    done=0
    retries=0
    for index,item in enumerate(attempts,1):
        name=f"part-{index:04d}"
        folder=directory(root/name)
        count=min(plan["checkpoint"],plan["total"]-done)
        common={"name":name,"source":checkpoint,"count":count,"controls":control.model_dump()}
        if count<=0:
            raise ValueError("Extra solve session after target")
        text=journal.solve(info,plan,control,source=checkpoint,count=count)
        _verify_command(folder,plan,text,manifest["solver_sha256"])
        for ref,local in runner._local_restart(source,checkpoint).items():
            signature(folder/local,files[ref])
            expected_files.add(f"{name}/{local}")
        expected_files.update(f"{name}/{k}" for k in (*runner._logs(),*udf))
        for k,v in udf.items():
            signature(folder/k,v)
        if item["verdict"]=="rollback":
            _same(item,{**common,"verdict":"rollback","reason":"numerical_failure"},"rollback")
            changed=model.adjust(plan,info,control)
            if (retries>=req.retries or changed==control or index==len(attempts) or
                    not runner._retryable(folder,RuntimeError("replay numerical evidence"))):
                raise ValueError("Unverified numerical retry")
            control=changed
            retries+=1
            continue
        if type(item["paused"]) is not bool or (item["paused"] and index!=len(attempts)):
            raise ValueError("Invalid pause provenance")
        expected_files.update(f"{name}/{k}" for k in runner._outputs(not done,info["format"]=="legacy"))
        result,baseline=runner._accepted(folder,source,req,plan,control,before,count,first=not done,
                                         baseline=baseline,measure=measure,paused=item["paused"])
        done+=result["completed"]
        before=result["final"]
        checkpoint="../"+name+"/final.cas.h5"
        cause=runner._issue(req,plan,result) if done<plan["total"] else None
        _same(item,{**common,"verdict":"saved","reason":cause,"completed":result["completed"],
                    "paused":item["paused"]},"accepted solve segment")
        if cause:
            control=model.adjust(plan,info,control)
        retries=0
        parts.append(result)
    if not parts or manifest["checkpoint"]!=name:
        raise ValueError("Missing accepted checkpoint")
    status=manifest["status"]
    if (status=="completed")!=(done==plan["total"]):
        raise ValueError("Solve progress differs from the stated status")
    if status=="target_reached" and not (req.stop_on_target and runner._targets(req,plan,parts[-1])):
        raise ValueError("Unjustified early stop")
    readback=None
    if status!="paused":
        reopen=directory(root/"reopen")
        _verify_command(reopen,plan,journal.reopen(info,checkpoint),manifest["solver_sha256"])
        for ref,local in runner._local_restart(source,checkpoint).items():
            signature(reopen/local,files[ref])
            expected_files.add(f"reopen/{local}")
        expected_files.update(f"reopen/{k}" for k in (*runner._logs(),"readback.cas.h5","readback.dat.h5",*udf))
        for k,v in udf.items():
            signature(reopen/k,v)
        readback=runner._readback(reopen,source,req,plan,baseline,parts[-1],folder)
    if set(files)!=expected_files:
        raise ValueError("Missing or unexpected manifest evidence")
    _same(readback,manifest["readback"],"independent reopen")
    summary=runner._summary(req,plan,parts,readback)
    _same(summary,manifest["summary"],"run metrics")
    for key in ("physics_sha256","boundary_sha256","geometry_sha256"):
        _same((baseline or info)[key],manifest[key],key)
    signature(mpath,digest)
    receipt={"status":status,**summary,"verified":True,"manifest_sha256":digest,
             "integrity":"pinned" if expected else "self_consistency","solver_started":False}
    return {"receipt":receipt,"manifest":manifest,"bundle":bundle,"parts":parts,"root":root,
            "next":control.model_dump()}


def resume(checked,output,*,exe=None,cores=None,trust_udf=False):
    if checked["receipt"]["status"]!="paused":
        raise ValueError("Resume requires a verified paused calculation")
    bundle=checked["bundle"]
    if bundle["udf"] and not trust_udf:
        raise ValueError("Review the archived sources and pass --trust-archived-udf to compile them again")
    root=checked["root"]
    cp=checked["manifest"]["checkpoint"]
    plan=bundle["plan"]
    req=dict(bundle["request"])
    control=checked["next"]
    remaining=plan["total"]-checked["receipt"]["completed"]
    req.update(mode="inherit",initialize=None,allow_renamed_pair=False,
               pressure_relaxation=control["pressure"],momentum_relaxation=control["momentum"])
    if cores is not None:
        req["cores"]=cores
    if plan["mode"]=="transient":
        multiple=control["subdivisions"]
        req.update(steps=remaining*multiple,dt=plan["dt"]/multiple,inner=control["inner"])
    else:
        req.update(iterations=remaining)
    files=checked["manifest"]["files"]
    return runner.run(root/cp/"final.cas.h5",output,data=root/cp/"final.dat.h5",req=Request(**req),
                      exe=exe,udf_dir=(root/"input") if bundle["udf"] else None,
                      sha256_case=files[f"{cp}/final.cas.h5"],sha256_data=files[f"{cp}/final.dat.h5"])
