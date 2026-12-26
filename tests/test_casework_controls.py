"""Offline contracts for the protected existing Case workflow."""
from pathlib import Path

import pytest
from pydantic import ValidationError

from fluent_cfd.casework.model import Request, Control, adjust, reason, resolve


def source(**kwargs):
    info={"release":"V221","build":10213,"mode":"steady","energy":True,
          "dimension":3,"scheme":20,"phases":None,"blocked":[],"inner":12,
          "pressure_relaxation":.3,"momentum_relaxation":.7,"dt":.002}
    return {**info,**kwargs}


@pytest.mark.parametrize("params",[
    {"iterations":0},{"dt":float("inf")},{"dt":float("nan")},{"momentum_relaxation":0},
    {"iterations":True},{"cores":True},{"steps":-1},{"cores":0},{"p_inlet":999},
    {"journal":"override.jou"},{"retries":1},{"iterations":1,"steps":4},{"release":"22.1"}
])
def test_request_rejects_bad_numerics_and_physics(params):
    with pytest.raises(ValidationError):
        Request(**params)


def test_adaptive_preserves_horizon_and_relaxation_bounds():
    info=source(mode="transient")
    plan=resolve(Request(steps=30,adaptive=True),info,has_data=True)
    control=Control(**plan["initial_control"])
    for i in range(20):
        control=adjust(plan,info,control)
        assert .08<=control.pressure<=.3
        assert .25<=control.momentum<=.7
        assert control.subdivisions in (2,4,8)
        assert plan["dt"]/control.subdivisions*plan["total"]*control.subdivisions==pytest.approx(.06)
    assert control.subdivisions==8


def test_single_phase_does_not_imply_boiling():
    with pytest.raises(ValueError,match="--boiling"):
        resolve(Request(boiling=True),source(),has_data=True)
    with pytest.raises(ValueError,match="Data restart"):
        resolve(Request(boiling=True),source(phases={"model":"vof"},mode="transient"),has_data=False)
    with pytest.raises(ValueError,match="reinitialized"):
        resolve(Request(initialize="hybrid"),source(),has_data=True)


def test_explicit_release_gate():
    with pytest.raises(ValueError,match="experimental"):
        resolve(Request(),source(release="V241",build=1234),has_data=True)
    plan=resolve(Request(experimental=True),source(release="V241",build=1234),has_data=True)
    assert plan["release"]=="V241"
    with pytest.raises(ValueError,match="newer"):
        resolve(Request(release="V221",experimental=True),source(release="V241"),has_data=True)


def test_inherited_physics_only_numerical_fallback():
    req=Request(adaptive=True)
    plan=resolve(req,source(),has_data=True)
    def rows(values):
        return [{"residuals":{"continuity":v,"energy":1e-9}} for v in values]
    assert reason(req,plan,rows([.01,.01,.01]))=="plateau"
    assert reason(req,plan,rows([.01,.02]))=="growth"
    assert reason(req,plan,rows([.01,.002,.0005])) is None
    with pytest.raises(ValueError,match="SIMPLE"):
        resolve(req,source(scheme=24),has_data=True)
