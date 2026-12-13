"""Deterministic checks of support, independence and non-overlapping gains."""
from copy import deepcopy
import json

import pytest

pytest.importorskip("scipy")
from fluent_cfd.optimization.validation import check_study


@pytest.fixture
def fixture():
    rows=[
        {"row":1,"split":"train","x":[0,0],"y":[2,2]},
        {"row":2,"split":"train","x":[1,1],"y":[3,3]},
        {"row":3,"split":"holdout","x":[0,1],"y":[1,3]},
        {"row":4,"split":"excluded","x":[1,0],"y":None}]
    data={"samples":rows,"bounds":[[0,1],[0,1]],"objectives":["a","b"],
          "split":{"train":[0,1],"holdout":[2],"excluded":[3]}}
    assess={"models":{"a":{"rmse":1},"b":{"rmse":.5}}}
    rec={"directions":["max","min"],"reference":[0,4],"recommendations":[
        {"index":0,"x":[.1,.9],"mean":[4,2]},
        {"index":7,"x":[.9,.1],"mean":[3.5,2]}]}
    return data, assess, rec


def test_assessment_split_cannot_see_holdout_and_candidate_cannot_see_failure(fixture):
    before=deepcopy(fixture)
    r=check_study(*fixture)
    assert r["holdout"][0]["hull"]=="outside"
    assert not r["holdout"][0]["outside_box"]
    assert r["holdout"][0]["nearest_row"]==1
    assert [p["hull"] for p in r["candidates"]]==["inside","outside"]
    assert r["candidates"][0]["nearest_row"]==3
    assert r["candidates"][1]["nearest_row"]!=4
    assert not r["recommendations_changed"] and not r["execution_authorized"]
    assert fixture==before
    json.dumps(r,allow_nan=False)


def test_union_gain_and_unfavourable_shift_have_correct_direction(fixture):
    s=check_study(*fixture)["stress"]
    assert s["observed_hypervolume"]==pytest.approx(5)
    assert s["mean_gain"]==pytest.approx(3)
    assert s["adverse_shift"]==[-1,.5]
    assert s["adverse_gain"]==pytest.approx(.5)
    assert s["adverse_gain_fraction"]==pytest.approx(.1)
    data, _, rec=fixture
    # Changing coordinate sign as well as direction preserves every rectangle.
    for sample in data["samples"][:3]:
        sample["y"][0]*=-1
    rec["directions"][0]="min"
    for item in rec["recommendations"]:
        item["mean"][0]*=-1
    s2=check_study(*fixture)["stress"]
    assert s2["mean_gain"]==s["mean_gain"] and s2["adverse_gain"]==s["adverse_gain"]
    assert s2["adverse_shift"]==[1,.5]


def test_no_improvement_after_shift_is_allowed(fixture):
    fixture[1]["models"]["a"]["rmse"]=12
    assert check_study(*fixture)["stress"]["adverse_gain"]==0
    fixture[1]["models"]["a"]["rmse"]=False
    with pytest.raises(ValueError):
        check_study(*fixture)


def test_no_recommendation_does_not_simulate_gains(fixture):
    data,assess,rec=fixture
    assert "stress" not in check_study(data,assess,None)
    rec["recommendations"]=[]
    assert "stress" not in check_study(data,assess,rec)
