"""Post-fit support and descriptive sensitivity. These checks do not rerank points."""
from __future__ import annotations

from math import fsum, isfinite

from .support import joint_support


def _observations(data, indices):
    return [data["samples"][i] for i in indices]


def _locations(samples, targets, source_indices, bounds):
    if not targets:
        return []
    if len(source_indices)!=len(targets):
        raise ValueError("Missing query identity")
    checks = joint_support([r["x"] for r in samples], [r["x"] for r in targets], bounds)
    output = []
    for target,idx in zip(checks,source_indices,strict=True):
        output.append({"index": idx, "nearest_row": samples[target["nearest_index"]]["row"],
                       "distance":target["distance"],"outside_box":target["outside_box"],"hull":target["hull"]})
    return output


def _gain(observed, proposals, reference, directions):
    """Joint non-overlapping improvement, using strips to avoid near-cancellation."""
    from .multi import hypervolume_improvement_2d
    gains, front = [], list(observed)
    for point in proposals:
        gains.extend(hypervolume_improvement_2d(front,[point],reference,directions))
        front.append(point)
    return fsum(gains)


def check_study(data, assessment, recommendation):
    """Use training data for the holdout, and only then all valid rows for the shortlist."""
    split = data["split"]
    training = _observations(data, split["train"])
    holdout = _observations(data, split["holdout"])
    usable = [row for row in data["samples"] if row["split"] in ("train","holdout")]
    selected = recommendation["recommendations"] if recommendation else []
    checks = {"holdout": _locations(training,holdout,[x["row"] for x in holdout],data["bounds"]),
              "candidates": _locations(usable,selected,[x["index"] for x in selected],data["bounds"]),
              "distance_basis":"Euclidean distance after division by the declared SI parameter ranges.",
              "candidate_support":"All accepted observations used in the final refit.",
              "holdout_support":"Training observations only.",
              "recommendations_changed":False, "execution_authorized":False}
    if not selected or len(data["objectives"])!=2:
        return checks
    ref, directions = recommendation["reference"],recommendation["directions"]
    observed = [row["y"] for row in usable]
    from .multi import hypervolume_2d
    hv = hypervolume_2d(observed,ref,directions)
    if not isfinite(hv) or hv<=0:
        raise ValueError("Expected a finite positive observed hypervolume")
    rmse = [assessment["models"][key]["rmse"] for key in data["objectives"]]
    if not all(type(v) in (int,float) and isfinite(v) and v>=0 for v in rmse):
        raise ValueError("Invalid holdout RMSE")
    means = [item["mean"] for item in selected]
    deltas = [error if direction=="min" else -error for direction,error in zip(directions,rmse,strict=True)]
    adverse = [[v+d for v,d in zip(row,deltas,strict=True)] for row in means]
    initial = _gain(observed,means,ref,directions)
    shifted = _gain(observed,adverse,ref,directions)
    values = (initial,shifted,initial/hv,shifted/hv)
    if not all(isfinite(v) and v>=0 for v in values) or shifted > initial*(1+1.e-12):
        raise ValueError("Inconsistent hypervolume stress comparison")
    checks["stress"] = {
        "directions":directions, "objectives":data["objectives"], "adverse_shift":deltas,
        "observed_hypervolume":hv, "mean_gain":initial, "adverse_gain":shifted,
        "mean_gain_fraction":values[2], "adverse_gain_fraction":values[3],
        "definition":"Each shortlisted mean shifted one holdout RMSE in each adverse direction. "
                     "Union gain over the unchanged observed front. No probability or coverage interpretation."}
    return checks
