import hashlib
import json
from pathlib import Path
import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from fluent_cfd.config.loader import load_config
from fluent_cfd.optimization import study
from fluent_cfd.results import document

EXAMPLES = Path(__file__).resolve().parents[2]/"examples"


@pytest.fixture
def inputs(tmp_path,monkeypatch):
    base=load_config(EXAMPLES/"mc_cht.yaml")
    pars=json.loads((EXAMPLES/"mc_velocity_space.json").read_bytes())["parameters"]
    folder=tmp_path/"batch"
    folder.mkdir()
    document(folder/"batch.json", {"base":base.model_dump(mode="json")})
    rows=[]
    for i in range(4):
        for j in range(5):
            x=[.04+.005*i,.04+.005*j]
            rows.append({"row":len(rows)+1,"run_id":f"20261212T201200Z-{len(rows):012x}",
                         "group":len(rows),"status":"passed","manifest_sha256":"6"*64,
                         "case_sha256":f"{len(rows)+1:064x}",
                         "native_files":{"final.cas.h5":"2"*64, "final.dat.h5":"4"*64},"x":x,"y":[float(i+j+1),float(j+1)],
                         "split": "holdout" if i==j else "train"})
    data={"schema":"fluent-auto-cfd/dataset-v1","units":"SI","parameters":pars, "input_columns":[p["field"] for p in pars], "samples":rows,
          "bounds":[[p["lower"],p["upper"]] for p in pars], "limitations":["synthetic test"],
          "mesh_sha256":base.mesh.sha256, "solver_sha256":"1"*64, "purpose":"regression",
          "plan_sha256":hashlib.sha256((folder/"batch.json").read_bytes()).hexdigest(),
          "objective_units":{"hot.dp_pa":"Pa","hot.duty_w":"W"},
          "split":{k:[i for i,r in enumerate(rows) if r["split"]==k] for k in ("train","holdout","excluded")}}
    def fake(batch,*,objectives,**kwargs):
        data.update(objectives=objectives)
        data["split"].update(group_count=20, holdout_fraction=.2, actual_holdout_fraction=.2,
                             min_cross_distance=.25, separation=.05, seed=0)
        return {**data, "objective_units":{k:data["objective_units"][k] for k in objectives},
                "samples":[{**r,"y":r["y"][:len(objectives)]} for r in rows]}
    monkeypatch.setattr(study,"prepare_dataset",fake)
    pool=tmp_path/"pool.json"
    pts=[(.04,.04),(.048,.052),(.051,.046),(.042,.058)]
    document(pool,{"parameters":pars,"feasible":[True,False,True,True],
                   "rows":[dict(zip(data["input_columns"],v)) for v in pts]})
    return folder,pool


@pytest.mark.parametrize("objectives, directions,ref", [
    (["hot.dp_pa"],["min"],None),(["hot.dp_pa","hot.duty_w"],["min","max"],[12,0])])
def test_replay_and_isolated_candidate_pool(inputs,tmp_path,objectives,directions,ref):
    f,p=inputs
    out=tmp_path/"report"
    result=study.study(f,out,objectives=objectives,directions=directions,
                       reference=ref,candidates=p,budget=2)
    assert result["train"]==16 and result["holdout"]==4
    assert not result["solver_started"] and not result["execution_authorized"]
    r=json.loads((out/"recommendations.json").read_bytes())
    assert r["eligible_count"]==2 and r["infeasible_count"]==1
    assert all(x["index"] in (2,3) and x["predicted_only"] for x in r["recommendations"])
    for k in ("study","assessment","dataset","recommendations"):
        assert (out/(k+".json")).is_file()
    assert not any(out.glob("*.jou"))
    manifest=json.loads((out/"study.json").read_bytes())
    assert result["report"]==str(out/"report.html")
    assert manifest["report_sha256"]==hashlib.sha256((out/"report.html").read_bytes()).hexdigest()


def test_require_explicit_authorized_pool_mask_and_immutable_identifiers(inputs,tmp_path):
    f,p=inputs
    payload=json.loads(p.read_bytes())
    payload["feasible"][0]=1
    p.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match="boolean"):
        study.study(f,tmp_path/"study",objectives=["hot.dp_pa"],candidates=p,directions=["min"],budget=1)
    assert not (tmp_path/"study").exists()
    with pytest.raises(ValueError,match="outside"):
        study.study(f,f/"inside",objectives=["hot.dp_pa"])
    with pytest.raises(ValueError,match="candidate pool"):
        study.study(f,tmp_path/"no",objectives=["hot.dp_pa"],budget=1)


@pytest.mark.parametrize(("name","fake","real"), [("lower",False,0.0),("upper",True,1.0)])
def test_candidate_parameter_booleans_cannot_imitate_real_numbers(inputs,name,fake,real):
    folder, pool = inputs
    source = json.loads(pool.read_bytes())
    source["parameters"][0][name] = fake
    pool.write_text(json.dumps(source))
    actual = json.loads(pool.read_bytes())["parameters"]
    actual[0][name] = real
    assert actual == source["parameters"]
    with pytest.raises(ValueError):
        study._candidates(folder,{"parameters":actual},pool)
