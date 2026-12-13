"""Portable Chinese view of an existing offline CFD surrogate study."""

from __future__ import annotations

from html import escape
import json
from math import dist, fsum, isclose, isfinite, sqrt, ulp
import re

from ..batch.compare import INLET_PRESSURE_POWER
from ..batch.report import _axes, _limits, _position, _ticks
from .multi import hypervolume_2d, pareto_indices


_HASH = re.compile(r"[0-9a-f]{64}")
_RUN = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}")
_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_.:-]{0,110}")
_UNIT = re.compile(r"[A-Za-z0-9^()/.* -]{1,32}")
_Z95 = 1.959963984540054
_PARTS = {"train": "训练组", "holdout": "留出组", "excluded": "失败排除"}
_OBJECTIVES = {
    "hot.dp_pa": "热侧静压降", "cold.dp_pa": "冷侧静压降",
    "hot.duty_w": "热侧壁面换热量", "cold.duty_w": "冷侧壁面换热量",
    "hot.q_wall_w": "热侧有符号壁热", "cold.q_wall_w": "冷侧有符号壁热",
    INLET_PRESSURE_POWER: "双侧入口体积流量折算的静压功率",
}
_STOP = {
    "no_eligible_candidates": "没有符合约束且未观测的新候选",
    "no_positive_improvement": "候选未给出正获取收益",
    "pool_exhausted": "候选池耗尽",
    "budget_filled": "达到本次推荐数量上限",
}


def _numeric(value, label):
    if type(value) not in (float, int):
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _vector(value, size, label):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{label} must have {size} coordinates")
    return [_numeric(item, label) for item in value]


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {label}")
    return value


def _indices(value, label, minimum=0):
    if not isinstance(value, list):
        raise ValueError(f"Invalid {label}")
    return [_integer(index, label, minimum) for index in value]


def _token(pattern, value, label):
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ValueError(f"Invalid {label}")
    return value


def _schema(value, schema):
    if not isinstance(value, dict) or value.get("schema") != f"fluent-auto-cfd/{schema}-v1":
        raise ValueError(f"Expected {schema} v1 report data")
    # Reject non-finite input even in metadata that is not drawn.
    json.dumps(value, allow_nan=False)


def _near(reported, computed, name):
    actual = _numeric(reported, name)
    if not isfinite(computed) or not isclose(actual, computed, rel_tol=1e-10, abs_tol=0):
        raise ValueError(f"Inconsistent {name}")
    return actual


def _point(value, bounds, label):
    x = _vector(value, len(bounds), label)
    if any(not low <= number <= high for number, (low, high) in zip(x, bounds)):
        raise ValueError(f"{label} outside declared SI bounds")
    return x


def _dataset(dataset):
    _schema(dataset, "dataset")
    if dataset.get("units") != "SI":
        raise ValueError("Expected SI study data")
    for key in ("plan_sha256", "mesh_sha256", "solver_sha256"):
        _token(_HASH, dataset.get(key), key)
    objectives = dataset.get("objectives")
    if not isinstance(objectives, list) or len(objectives) not in (1, 2):
        raise ValueError("Expected one or two objectives")
    objectives = [_token(_KEY, item, "objective key") for item in objectives]
    units = dataset.get("objective_units")
    if len(set(objectives)) != len(objectives) or not isinstance(units, dict) or set(units) != set(objectives):
        raise ValueError("Inconsistent objectives or objective units")
    for name in objectives:
        _token(_UNIT, units[name], "objective unit")

    columns = dataset.get("input_columns")
    bounds = dataset.get("bounds")
    parameters = dataset.get("parameters")
    if not isinstance(columns, list) or not columns or not isinstance(bounds, list) or len(bounds) != len(columns):
        raise ValueError("Missing SI input columns or bounds")
    for key in columns:
        _token(_KEY, key, "input column")
    if len(set(columns)) != len(columns) or not isinstance(parameters, list) or len(parameters) != len(columns):
        raise ValueError("Inconsistent input definitions")
    bounds = [_vector(pair, 2, "input bound") for pair in bounds]
    for name, limits, param in zip(columns, bounds, parameters):
        low, high = limits
        if not (low < high and isfinite(high - low)) or not isinstance(param, dict) or param.get("field") != name:
            raise ValueError("Inconsistent input bounds or order")
        if _vector([param.get("lower"), param.get("upper")], 2, "parameter bounds") != limits:
            raise ValueError("Parameter bounds differ from recorded design bounds")
        _token(_UNIT, param.get("unit"), "input unit")

    samples, split = dataset.get("samples"), dataset.get("split")
    if not isinstance(samples, list) or not isinstance(split, dict):
        raise ValueError("Missing dataset samples or group split")
    identifiers, cases, runs, groups, normalized = set(), set(), set(), {}, {}
    membership = {}
    for part in _PARTS:
        indices = split.get(part)
        if not isinstance(indices, list) or not (indices or part == "excluded"):
            raise ValueError("Missing train or holdout index list")
        for index in indices:
            index = _integer(index, "sample index")
            if index >= len(samples) or index in membership:
                raise ValueError("Missing, repeated, or out-of-bounds split membership")
            membership[index] = part
    if len(membership) != len(samples) or len(split["train"]) < 2:
        raise ValueError("Split must cover every sample and train on at least two CFD observations")
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict) or sample.get("split") != membership[index]:
            raise ValueError("Sample split disagrees with its group index list")
        row = _integer(sample.get("row"), "batch row", 1)
        case = _token(_HASH, sample.get("case_sha256"), "sample case SHA-256")
        if row in identifiers or case in cases:
            raise ValueError("Duplicate sample row or case SHA-256")
        identifiers.add(row)
        cases.add(case)
        x = _point(sample.get("x"), bounds, "sample input")
        expected_status = "failed" if membership[index] == "excluded" else "passed"
        if sample.get("status") != expected_status:
            raise ValueError("Failed samples must be excluded from CFD observations")
        run = sample.get("run_id")
        if run is not None or expected_status == "passed":
            _token(_RUN, run, "native run ID")
            if run in runs:
                raise ValueError("Duplicate sample run ID")
            runs.add(run)
        manifest = sample.get("manifest_sha256")
        if manifest is not None or expected_status == "passed":
            _token(_HASH, manifest, "sample manifest SHA-256")
        if expected_status == "failed":
            if sample.get("y") is not None or sample.get("group") is not None:
                raise ValueError("An excluded sample has a target or training group")
            continue
        _vector(sample.get("y"), len(objectives), "observed CFD")
        files = sample.get("native_files")
        if not isinstance(files, dict):
            raise ValueError("Missing native Case/Data hashes")
        for name in ("final.cas.h5", "final.dat.h5"):
            _token(_HASH, files.get(name), "native file SHA-256")
        group = _integer(sample.get("group"), "sample group")
        if groups.setdefault(group, membership[index]) != membership[index]:
            raise ValueError("One connected group crosses train and holdout")
        normalized[index] = [(value - low) / (high - low) for value, (low, high) in zip(x, bounds)]
    group_count = _integer(split.get("group_count"), "group count", 1)
    if set(groups) != set(range(group_count)):
        raise ValueError("Recorded group count disagrees with sample groups")
    achieved = len(split["holdout"]) / len(normalized)
    _near(split.get("actual_holdout_fraction"), achieved, "achieved holdout fraction")
    target = _numeric(split.get("holdout_fraction"), "target holdout fraction")
    margin = _numeric(split.get("separation"), "group separation")
    if not 0 < target < 1 or margin <= 0:
        raise ValueError("Invalid group split settings")
    observed = min(dist(normalized[a], normalized[b]) for a in split["train"] for b in split["holdout"])
    _near(split.get("min_cross_distance"), observed, "cross-group distance")
    if observed <= margin:
        raise ValueError("Observed train and holdout are closer than the group separation")
    _integer(split.get("seed"), "split seed")
    return objectives, units, columns, bounds


def _interval(mean, std, low, high):
    middle, spread, lower, upper = (_numeric(value, "95% model interval") for value in (mean, std, low, high))
    radius = _Z95 * spread
    expected = (middle - radius, middle + radius)
    if spread < 0 or not lower <= middle <= upper or any(
        not isfinite(target) or abs(actual - target) > 8 * max(ulp(actual), ulp(target))
        for actual, target in zip((lower, upper), expected)
    ):
        raise ValueError("Inconsistent symmetric 95% model interval")
    return middle, lower, upper


def _assessment(dataset, assessment, objectives, units):
    _schema(assessment, "assessment")
    if assessment.get("plan_sha256") != dataset["plan_sha256"] or assessment.get("approved_for_design") is not False:
        raise ValueError("Assessment has inconsistent plan identity or design authorization")
    splits, samples = dataset["split"], dataset["samples"]
    if _integer(assessment.get("n_excluded"), "excluded sample count") != len(splits["excluded"]):
        raise ValueError("Assessment excluded count differs from the dataset")
    models = assessment.get("models")
    if not isinstance(models, dict) or set(models) != set(objectives):
        raise ValueError("Assessment objectives differ from the dataset")
    holdout = [samples[i] for i in splits["holdout"]]
    support = _training_box([samples[i] for i in splits["train"]])
    result = {}
    for j, objective in enumerate(objectives):
        model = models[objective]
        if not isinstance(model, dict) or model.get("unit") != units[objective]:
            raise ValueError("Assessment unit differs from the dataset")
        rows = model.get("holdout")
        if (
            not isinstance(rows, list) or len(rows) != len(holdout)
            or _integer(model.get("n_test"), "test count") != len(holdout)
            or _integer(model.get("n_train"), "train count") != len(splits["train"])
        ):
            raise ValueError("Assessment holdout or training size differs from the dataset")
        points = []
        for reference, row in zip(holdout, rows):
            if (
                not isinstance(row, dict) or type(row.get("row")) is not int
                or row["row"] != reference["row"] or row.get("run_id") != reference["run_id"]
            ):
                raise ValueError("Holdout prediction identity differs from the CFD sample")
            actual = _numeric(row.get("observed"), "holdout CFD observation")
            if actual != reference["y"][j]:
                raise ValueError("Holdout observation differs from its CFD dataset value")
            mean, low, high = _interval(*(row.get(key) for key in ("mean", "std", "lower95", "upper95")))
            outside = _outside(reference["x"], support)
            if row.get("outside_training_box") is not outside:
                raise ValueError("Inconsistent holdout training range flag")
            error = _numeric(abs(mean - actual), "holdout absolute error")
            points.append({"row": reference["row"], "observed": actual, "mean": mean,
                           "low": low, "high": high, "error": error, "outside": outside})
        max_error = max(point["error"] for point in points)
        ratios = [point["error"] / max_error for point in points] if max_error else [0.0] * len(points)
        rmse = max_error * sqrt(fsum(ratio * ratio for ratio in ratios) / len(points))
        mae = max_error * (fsum(ratios) / len(points))
        covered = sum(point["low"] <= point["observed"] <= point["high"] for point in points)
        _near(model.get("rmse"), rmse, "RMSE")
        _near(model.get("mae"), mae, "MAE")
        _near(model.get("max_abs_error"), max_error, "maximum absolute error")
        _near(model.get("coverage_95"), covered / len(points), "pointwise interval coverage")
        outside_count = sum(point["outside"] for point in points)
        if _integer(model.get("n_outside_training_box"), "outside count") != outside_count:
            raise ValueError("Assessment outside-range count differs from its points")
        result[objective] = (points, rmse, mae, max_error, covered, outside_count)
    return result


def _training_box(samples):
    return [(min(column), max(column)) for column in zip(*(row["x"] for row in samples))]


def _outside(values, box):
    return any(not lo <= value <= hi for value, (lo, hi) in zip(values, box))


def _recommendations(dataset, result, objectives, units, columns, bounds):
    observed = [row for row in dataset["samples"] if row["split"] != "excluded"]
    if result is None:
        return observed, [], None
    _schema(result, "recommendations")
    for key in ("plan_sha256", "mesh_sha256", "solver_sha256"):
        if result.get(key) != dataset[key]:
            raise ValueError("Recommendation identity differs from the dataset")
    if (
        result.get("execution_authorized") is not False or result.get("objectives") != objectives
        or result.get("objective_units") != units
        or _indices(result.get("observed_rows"), "observed rows", 1) != [r["row"] for r in observed]
    ):
        raise ValueError("Inconsistent recommendation objectives, observations or authorization")
    _token(_HASH, result.get("pool_sha256"), "candidate pool SHA-256")
    directions = result.get("directions")
    count = len(objectives)
    if not isinstance(directions, list) or len(directions) != count or any(v not in ("min", "max") for v in directions):
        raise ValueError("Invalid objective directions")
    method = "marginal-EI" if count == 1 else "greedy-posterior-mean-HVI-2D"
    if result.get("method") != method or result.get("stop_reason") not in _STOP:
        raise ValueError("Invalid acquisition method or stop reason")
    size = _integer(result.get("pool_size"), "pool size", 1)
    budget = _integer(result.get("budget"), "candidate budget", 1)
    eligible = _integer(result.get("eligible_count"), "eligible pool size")
    infeasible = _integer(result.get("infeasible_count"), "infeasible pool size")
    existing = _integer(result.get("observed_feasible_count"), "already-observed pool size")
    raw = result.get("recommendations")
    if not isinstance(raw, list) or len(raw) > min(eligible, budget) or size != eligible + infeasible + existing:
        raise ValueError("Inconsistent selected or eligible candidate counts")
    feasible = size - infeasible
    observed_cases = {row["case_sha256"] for row in dataset["samples"]}
    observed_inputs = {tuple(row["x"]) for row in dataset["samples"]}
    support = _training_box(observed)
    indices, cases, selected_inputs, selected = set(), set(), set(), []
    for row in raw:
        if not isinstance(row, dict) or row.get("predicted_only") is not True:
            raise ValueError("A recommended point must be explicitly predicted only")
        index = _integer(row.get("index"), "candidate index")
        case = _token(_HASH, row.get("case_sha256"), "candidate case SHA-256")
        x = _point(row.get("x"), bounds, "candidate inputs")
        if index >= size or index in indices or case in cases | observed_cases or tuple(x) in selected_inputs | observed_inputs:
            raise ValueError("A selected point was repeated, observed, or outside the pool")
        indices.add(index)
        cases.add(case)
        selected_inputs.add(tuple(x))
        if row.get("inputs") != dict(zip(columns, x)) or row.get("outside_training_box") is not _outside(x, support):
            raise ValueError("Inconsistent candidate input mapping or training range flag")
        if count == 1:
            intervals = [_interval(*(row.get(key) for key in ("mean", "std", "lower95", "upper95")))]
        else:
            axes = [_vector(row.get(key), count, key) for key in ("mean", "std", "lower95", "upper95")]
            intervals = [_interval(*axis) for axis in zip(*axes)]
        score = _numeric(row.get("score"), "acquisition score")
        if score <= 0:
            raise ValueError("A recommended point has nonpositive acquisition")
        selected.append((index, case, x, intervals, score, row["outside_training_box"]))
    info = {"directions": directions, "eligible": eligible, "feasible": feasible, "pool": size,
            "infeasible": infeasible, "existing": existing, "method": method,
            "stop": result["stop_reason"], "pool_sha256": result["pool_sha256"]}
    objective_values = [row["y"] for row in observed]
    if count == 1:
        if any(key in result for key in ("reference", "hypervolume", "predicted_hypervolume", "pareto_indices", "observed_pareto_rows")):
            raise ValueError("Single-objective recommendations cannot define a two-objective front")
        best = (min if directions[0] == "min" else max)(row[0] for row in objective_values)
        if result.get("direction") != directions[0] or _numeric(result.get("best"), "observed best") != best:
            raise ValueError("Inconsistent single-objective observed incumbent")
    else:
        from .multi import hypervolume_2d, pareto_indices
        reference = _vector(result.get("reference"), 2, "hypervolume reference")
        front = pareto_indices(objective_values, directions)
        rows = [observed[i]["row"] for i in front]
        if (
            _indices(result.get("pareto_indices"), "Pareto indices") != front
            or _indices(result.get("observed_pareto_rows"), "observed Pareto rows", 1) != rows
        ):
            raise ValueError("Recorded Pareto front differs from observed CFD data")
        if any(sign * objective_values[i][j] >= sign * reference[j] for i in front
               for j, sign in enumerate(1 if d == "min" else -1 for d in directions)):
            raise ValueError("Hypervolume reference is not strictly worse than the observed front")
        real_hv = _near(result.get("hypervolume"), hypervolume_2d(objective_values, reference, directions), "observed hypervolume")
        extended = objective_values + [[axis[0] for axis in row[3]] for row in selected]
        predicted_hv = _near(result.get("predicted_hypervolume"), hypervolume_2d(extended, reference, directions),
                             "predicted hypervolume")
        info.update(front=rows, reference=reference, observed_hv=real_hv, predicted_hv=predicted_hv)
    return observed, selected, info


_CSS = """
:root{color-scheme:light;--bg:#f3f7f9;--ink:#192e44;--muted:#4c6476;--border:#d8e4eb;--point:#11758b;--warm:#a3432d}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei UI",sans-serif}
header,main{width:min(1260px,100% - 42px);margin:auto}header{padding:26px 0 12px}h1,h2,h3,p{margin:0}
h1{font-size:clamp(27px,4vw,40px)}h2{font-size:21px}h3{font-size:17px}
header p,.note{color:var(--muted);font-size:13px}.note{margin-top:6px}
main{padding-bottom:30px}.panel,.stats>div,details{border:1px solid var(--border);border-radius:12px;background:white}
.panel{padding:15px 18px;margin:0 0 12px}.panel>h2{margin-bottom:5px}
.stats,.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.stats{grid-template-columns:repeat(4,minmax(0,1fr));margin-bottom:12px}
.stats>div{padding:9px 14px}.stats b{display:block;font-size:23px}.stats span,small{font-size:12px;color:var(--muted)}
dl{display:grid;grid-template-columns:minmax(120px,auto) minmax(0,1fr);gap:2px 12px;margin:8px 0;font-size:13px}
dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}code{font:12px/1.3 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}
ul{padding-left:22px}.group-list{display:flex;flex-wrap:wrap;gap:5px;margin-top:7px}
.chip{display:inline-block;padding:3px 8px;border-radius:7px;background:#e9f2f6;font-size:12px}
.holdout{background:#e5f5f2;color:#125c62}.excluded{background:#f9e9e5;color:#8b3626}
a{color:#0d687e;text-underline-offset:2px}a:focus-visible,summary:focus-visible{outline:2px solid #18799d;outline-offset:3px}
.table-wrap{overflow:auto;margin-top:9px}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:left;font-size:13px;line-height:1.5}
th,td{padding:6px 9px;border-bottom:1px solid #e5eef3;font-size:13px}thead th{background:#edf4f7;color:#29485f}
td{font-variant-numeric:tabular-nums}details{padding:7px 11px;margin:5px 0;scroll-margin-top:12px}
summary{cursor:pointer;font-size:13px}tr:target,details:has(:target){outline:2px solid #7ab4c9}
svg{width:100%;height:auto;display:block;margin:7px auto;max-width:740px}svg text{fill:var(--ink);font-size:11px}
svg .axis,svg .tick{fill:none;stroke:#5b6f7c;vector-effect:non-scaling-stroke}
.identity{stroke:#677484;stroke-width:1.1;stroke-dasharray:5 3}
.interval{stroke:#745b9a;stroke-width:1.2;fill:none}.observed{fill:#b1c6d0;stroke:#456474}
.front{fill:#127c90;stroke:#094c5a}.mean{fill:#127c90;stroke:white}.candidate{fill:#f4dfd4;stroke:#a3432d;stroke-width:1.6}
svg a:hover{opacity:.72}.plot-key{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:var(--muted)}
.plot-key b{color:var(--ink)}.notice{border-left:3px solid #a3432d;padding:8px 10px;background:#fcf3ee;color:#733a29;margin-top:8px}
.range{white-space:nowrap}.failure-row{color:#8b3626}.metrics{display:flex;flex-wrap:wrap;gap:12px;color:var(--muted);font-size:13px}
.metrics b{color:var(--ink)}@media(max-width:810px){.pair{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}}
@media print{body{background:white}.panel{break-inside:avoid}header,main{width:100%}.pair{display:block}}
"""


def _fmt(value):
    return f"{value:.7g}"


def _name(key):
    return escape(_OBJECTIVES.get(key, key))


def _anchor(sample):
    return f'<a href="#sample-{sample["row"]}">第 {sample["row"]} 行</a>'


def _chart_link(sample, label, geometry):
    return f'<a href="#sample-{sample}" aria-label="{escape(label)}"><title>{escape(label)}</title>{geometry}</a>'


def _holdout_chart(objective, unit, points):
    extremes = [point[field] for point in points for field in ("observed", "mean", "low", "high")]
    bounds = _limits(extremes, pad=0.04)
    x0, y0, size = 75, 32, 273
    diagonal = f'<path class="identity" d="M{x0},{y0 + size}L{x0 + size},{y0}"/>'
    header = f'<svg viewBox="0 0 375 354" role="img" aria-label="{_name(objective)}留出预测与实际 CFD">'
    axes = _axes(_ticks(bounds), _ticks(bounds), f"实际 CFD ({unit})", f"留出预测 ({unit})", width=size, height=size)
    marks = []
    for point in points:
        x = x0 + size * _position(point["observed"], bounds)
        mean, low, high = (y0 + size * (1 - _position(point[k], bounds)) for k in ("mean", "low", "high"))
        lines = f'<path class="interval" d="M{x},{low}V{high}M{x-4},{low}h8M{x-4},{high}h8"/>'
        dot = f'<circle class="mean" cx="{x}" cy="{mean}" r="4.7"/>'
        title = f"第 {point['row']} 行 · 实际 {_fmt(point['observed'])} · 预测 {_fmt(point['mean'])} {unit}"
        marks.append(_chart_link(point["row"], title, lines + dot))
    return header + axes + diagonal + "".join(marks) + "</svg>"


def _assessment_cards(objectives, units, assessed):
    cards = []
    for objective in objectives:
        points, rmse, mae, maximum, covered, outside = assessed[objective]
        unit = escape(units[objective])
        metrics = (
            f'<div class="metrics"><span>RMSE <b>{_fmt(rmse)} {unit}</b></span>'
            f'<span>平均绝对误差 <b>{_fmt(mae)} {unit}</b></span>'
            f'<span>最大绝对误差 <b>{_fmt(maximum)} {unit}</b></span></div>'
        )
        records = "".join(
            f'<tr><td>{_anchor(point)}</td><td>{_fmt(point["observed"])}</td><td>{_fmt(point["mean"])}</td>'
            f'<td>{_fmt(point["low"])} 至 {_fmt(point["high"])}</td><td>{_fmt(point["error"])}</td>'
            f'<td>{"超出" if point["outside"] else "框内"}</td></tr>'
            for point in points
        )
        cards.append(f'''<article class="panel"><h3>{_name(objective)} · {unit}</h3>{metrics}
{_holdout_chart(objective, units[objective], points)}
<div class="plot-key"><span><b>圆点</b> 预测均值</span><span><b>竖线</b> 95% 模型区间</span><span><b>虚线</b> 预测等于观测</span></div>
<p class="note">区间包含 {covered} / {len(points)} 个留出观测。{outside} 个留出点超出训练输入的轴向范围。</p>
<div class="table-wrap"><table><thead><tr><th>原批次行</th><th>实际 CFD</th><th>留出预测</th><th>95% 模型区间</th><th>绝对误差</th><th>训练范围</th></tr></thead>
<tbody>{records}</tbody></table></div></article>''')
    return "<div class='pair'>" + "".join(cards) + "</div>"


def _pareto_chart(objectives, units, observed, candidates, info):
    labels = [f"{_OBJECTIVES.get(key, key)} ({units[key]})" for key in objectives]
    reference = info["reference"] if info else None
    values = (
        [row["y"] for row in observed] + ([reference] if reference is not None else [])
        + [[interval[1] for interval in row[3]] for row in candidates]
        + [[interval[2] for interval in row[3]] for row in candidates]
    )
    xb, yb = (_limits([point[axis] for point in values], pad=0.04) for axis in (0, 1))
    axes = _axes(_ticks(xb), _ticks(yb), *labels)

    def coordinate(x, y):
        return 75 + 476 * _position(x, xb), 230 - 198 * _position(y, yb)

    marks = []
    front = set(info["front"]) if info else set()
    for row in observed:
        x, y = coordinate(*row["y"])
        style = "front" if row["row"] in front else "observed"
        label = f"实际 CFD 第 {row['row']} 行 · {_fmt(row['y'][0])}, {_fmt(row['y'][1])}"
        marks.append(_chart_link(row["row"], label, f'<circle class="{style}" cx="{x}" cy="{y}" r="5"/>'))
    if reference is not None:
        x, y = coordinate(*reference)
        marks.append(f'<path class="identity" d="M{x-6},{y}h12M{x},{y-6}v12"><title>超体积参考点</title></path>')
    for index, _, _, intervals, _, _ in candidates:
        x, y = coordinate(intervals[0][0], intervals[1][0])
        lo_x, hi_x = (coordinate(t, intervals[1][0])[0] for t in intervals[0][1:])
        lo_y, hi_y = (coordinate(intervals[0][0], t)[1] for t in intervals[1][1:])
        marks.append(
            f'<path class="interval" d="M{lo_x},{y}H{hi_x}M{x},{lo_y}V{hi_y}"/>'
            f'<path class="candidate" d="M{x},{y-6}L{x+6},{y+5}H{x-6}Z"><title>预测候选 {index}</title></path>'
        )
    return '<svg viewBox="0 0 586 288" role="img" aria-label="双目标 CFD 观测与候选">' + axes + "".join(marks) + '</svg>'


def _front_section(objectives, units, observed, candidates, info):
    if len(objectives) != 2:
        return ""
    plot = _pareto_chart(objectives, units, observed, candidates, info)
    if info is None:
        return f'''<section class="panel" id="observed-front"><h2>双目标观测</h2>{plot}
<p class="note">缺少目标方向和超体积参考点，Pareto 前沿与超体积未定义。圆点均为真实 CFD 观测。</p></section>'''
    direction = "、".join(
        f"{_name(name)} {'最小化' if sign == 'min' else '最大化'}"
        for name, sign in zip(objectives, info["directions"])
    )
    unit = escape(" × ".join(units[name] for name in objectives))
    reference = "；".join(f"{_fmt(value)} {escape(units[name])}" for name, value in zip(objectives, info["reference"]))
    front = "、".join(f'<a href="#sample-{row}">第 {row} 行</a>' for row in info["front"])
    return f'''<section class="panel" id="observed-front"><h2>真实 CFD Pareto 与超体积</h2>
<p class="note">{direction}。参考点 {reference}。</p>
<div class="metrics"><span>观测超体积 <b>{_fmt(info["observed_hv"])} {unit}</b></span>
<span>加入预测均值后的超体积 <b>{_fmt(info["predicted_hv"])} {unit}</b></span></div>
{plot}<div class="plot-key"><span><b>圆点</b> CFD 观测</span><span><b>深色圆点</b> 观测 Pareto</span>
<span><b>三角</b> 预测均值</span><span><b>十字线段</b> 两个边际 95% 模型区间</span><span><b>虚线十字</b> 参考点</span></div>
<p class="note">观测前沿：{front}。扩展超体积取候选预测均值，等待真实 CFD 复算。两轴区间无联合覆盖率含义。</p></section>'''


def _candidate_section(objectives, units, parameters, candidates, info):
    if info is None:
        return '<section class="panel"><h2>代理推荐</h2><p class="note">未提供候选推荐文件。本页只展示数据和留出评估。</p></section>'
    ranking = ""
    if info["eligible"] == 1:
        ranking = '<p class="notice">仅 1 个满足筛选条件的未观测候选，没有排名意义。</p>'
    elif info["feasible"] == 1:
        ranking = '<p class="notice">候选池仅 1 个可行点，没有排名意义。</p>'
    input_label = "；".join(escape(item["field"]) + " (" + escape(item["unit"]) + ")" for item in parameters)
    target_labels = "".join(f'<th>{_name(key)} ({escape(units[key])})</th>' for key in objectives)
    score_unit = escape(" × ".join(units[key] for key in objectives))
    rows = ""
    for index, case, values, intervals, score, outside in candidates:
        predictions = "".join(
            f'<td class="range">{_fmt(mean)}<br><small>{_fmt(lo)} 至 {_fmt(hi)}</small></td>' for mean, lo, hi in intervals
        )
        inputs = "；".join(_fmt(value) for value in values)
        tag = "超出重拟合范围" if outside else "重拟合范围内"
        rows += (f"<tr><td>{index}</td><td>{inputs}<br><code>{case}</code></td>"
                 f"{predictions}<td>{_fmt(score)}</td><td>{tag}</td></tr>")
    table = ('<p class="note">无入选预测候选。</p>' if not rows else
             f'''<div class="table-wrap"><table><thead><tr><th>候选池索引（0 基）</th><th>输入与候选配置 SHA-256</th>
             {target_labels}<th>获取分值 ({score_unit})</th><th>训练范围</th></tr></thead><tbody>{rows}</tbody></table></div>''')
    if len(objectives) == 1:
        direction = "最小化" if info["directions"][0] == "min" else "最大化"
        method = f"单目标边际 EI · {direction}{_name(objectives[0])}"
    else:
        method = "双目标后验均值贪心 HVI"
    return f'''<section class="panel"><h2>仅预测 · 候选建议</h2>
<p class="note">{method}；候选池 {info["pool"]}，筛除 {info["infeasible"]}，已观测且可行 {info["existing"]}，未观测且符合筛选条件 {info["eligible"]}。{_STOP[info["stop"]]}。</p>
<p class="note">完成独立评估后，候选模型使用全部通过复验的观测重拟合。筛选条件来自候选池，求解与工程可行性仍待验证。获取分值只用于模型推荐。</p>
{ranking}<p class="note">输入顺序 {input_label}。每个目标先列预测均值，再列 95% 模型区间。候选池 SHA-256 <code>{info["pool_sha256"]}</code>。</p>
{table}</section>'''


def _samples(dataset, objectives, units):
    cards = []
    for sample in sorted(dataset["samples"], key=lambda row: row["row"]):
        row = sample["row"]
        part = sample["split"]
        run = sample.get("run_id") or "未记录"
        identifiers = [("配置 SHA-256", sample["case_sha256"]), ("运行清单 SHA-256", sample.get("manifest_sha256") or "未记录")]
        inputs = "；".join(
            f"{escape(param['field'])} {_fmt(value)} {escape(param['unit'])}"
            for param, value in zip(dataset["parameters"], sample["x"])
        )
        if part != "excluded":
            files = sample["native_files"]
            identifiers.extend((("最终 Case SHA-256", files["final.cas.h5"]), ("最终 Data SHA-256", files["final.dat.h5"])))
            outcomes = "；".join(
                f"{_name(name)} {_fmt(value)} {escape(units[name])}" for name, value in zip(objectives, sample["y"])
            )
            status = f"组 {sample['group'] + 1} · CFD 观测：{outcomes}。"
        else:
            stage = sample.get("failed_stage")
            stage = stage if isinstance(stage, str) and re.fullmatch(r"G[0-4]", stage) else "未记录"
            status = f"失败阶段：{stage}。该样本没有观测目标，不进入训练、留出或 Pareto。"
        identities = "".join(f"<dt>{label}</dt><dd><code>{value}</code></dd>" for label, value in identifiers)
        cards.append(
            f'<details><summary>第 {row} 行 · <span class="chip {part}">{_PARTS[part]}</span> '
            f'<code>{run}</code></summary><p class="note" id="sample-{row}">{inputs}</p><p class="note">{status}</p><dl>{identities}</dl></details>'
        )
    return "".join(cards)


def _groups(dataset):
    group_definitions = {}
    for row in dataset["samples"]:
        if row["split"] in ("train", "holdout"):
            group_definitions.setdefault((row["split"], row["group"]), []).append(row)
    chips = []
    for (part, group), rows in sorted(group_definitions.items(), key=lambda value: value[0][1]):
        links = "、".join(_anchor(row) for row in rows)
        chips.append(f'<span class="chip {part}">组 {group + 1} · {_PARTS[part]} · {links}</span>')
    return "".join(chips)


def _support_section(dataset, assessment, recommendation):
    from .validation import check_study
    result = check_study(dataset,assessment,recommendation)
    rows = []
    labels = {"inside":"凸包内或边界","outside":"凸包外","indeterminate":"无法确认"}
    for group, title in (("holdout","留出行"),("candidates","候选索引")):
        for row in result[group]:
            nearest = row["nearest_row"]
            rows.append(f'<tr><td>{title} {row["index"]}</td>'
                        f'<td><a href="#sample-{nearest}">第 {nearest} 行</a></td>'
                        f'<td>{_fmt(row["distance"])}</td><td>{"框外" if row["outside_box"] else "框内"}</td>'
                        f'<td>{labels[row["hull"]]}</td></tr>')
    flags = sum(r["hull"]!="inside" for r in result["candidates"])
    notice = (f'<p class="notice">{flags} 个入选点无法确认在观测凸包内。请先检查外推风险。</p>' if flags else "")
    sensitivity = ""
    if "stress" in result:
        s = result["stress"]
        notes = "、".join(f'{_name(k)} {d:+.5g} {escape(dataset["objective_units"][k])}'
                         for k,d in zip(s["objectives"],s["adverse_shift"],strict=True))
        outcome = ("偏移后未保留正增益。" if not s["adverse_gain"] else
                   "偏移后仍有预测增益，实际改进须独立复算。")
        sensitivity = f'''<h3 style="margin-top:18px">候选收益对留出误差的敏感性</h3>
<div class="metrics"><span>按预测均值的超体积增幅 <b>{_fmt(s["mean_gain_fraction"]*100)}%</b></span>
<span>不利偏移后的增幅 <b>{_fmt(s["adverse_gain_fraction"]*100)}%</b></span></div>
<p class="note">对每个入选点的两个预测值均向不利方向移动一个留出 RMSE（{notes}），以原始观测前沿为基准，合并重叠增益。{outcome}这是误差敏感性检查，无法据此估计改进概率。</p>'''
    return f'''<section class="panel"><h2>联合输入范围</h2>{notice}
<p class="note">留出点对照原训练集，候选对照重拟合使用的全部合格观测。最近距离采用按各输入区间宽度归一化的欧氏距离。逐坐标框内仍可能位于凸包外。凸包包含关系不保证预测精度。</p>
<div class="table-wrap"><table><thead><tr><th>来源</th><th>最近观测</th><th>归一化距离</th><th>逐坐标范围</th><th>联合范围</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>{sensitivity}</section>'''


def _style(revision):
    if type(revision) is not int or revision not in (1, 2, 3):
        raise ValueError("Unknown study report layout")
    if revision == 1:
        return _CSS  # Byte-compatible replay of the original sealed reports.
    return _CSS + """
.pair>*{min-width:0}.panel{overflow-wrap:anywhere}
@media(max-width:810px){.pair{grid-template-columns:minmax(0,1fr)}.panel{padding:13px}
header,main{width:calc(100% - 28px)}.stats{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:540px){dl{grid-template-columns:minmax(0,1fr)}dd{margin-bottom:4px}.range{white-space:normal}}
"""


def render_study(dataset: dict, assessment: dict, recommendations: dict | None = None,
                 *, revision: int = 3) -> str:
    """Check existing study artifacts and return portable HTML without fitting any model."""
    try:
        objectives, units, columns, bounds = _dataset(dataset)
        assessed = _assessment(dataset, assessment, objectives, units)
        observed, candidates, info = _recommendations(dataset, recommendations, objectives, units, columns, bounds)
    except TypeError as exc:
        raise ValueError("Invalid study artifact structure") from exc
    split = dataset["split"]
    counts = [len(split[name]) for name in _PARTS]
    split_summary = (
        f'组间最小归一化距离 {_fmt(split["min_cross_distance"])}，分组门槛 {_fmt(split["separation"])}。'
        f'目标留出比例 {_fmt(100 * split["holdout_fraction"])}%，实际 {_fmt(100 * split["actual_holdout_fraction"])}%。'
        f'种子 {split["seed"]} 只用于分组选择次序。'
    )
    stats = (
        ("训练样本", counts[0]), ("留出样本", counts[1]), ("失败排除", counts[2]), ("输入分组", split["group_count"]),
    )
    summary = "".join(f"<div><b>{count}</b><span>{title}</span></div>" for title, count in stats)
    identifiers = (
        ("批次计划 SHA-256", dataset["plan_sha256"]), ("网格 SHA-256", dataset["mesh_sha256"]),
        ("求解器 SHA-256", dataset["solver_sha256"]),
    )
    receipt = "".join(f"<dt>{label}</dt><dd><code>{value}</code></dd>" for label, value in identifiers)
    warned = [row for row in observed if row.get("sensible_heat_passed") is False]
    caution = ('<p class="notice">部分观测的显热诊断未通过。本次壁面换热量仅作软件回归量，不能用于断言显热回收或效率。</p>'
               if warned else "")
    if any(r.get("face_audit_required") is True for r in observed):
        caution = ('<p class="notice">V221 的原生焓流取邻接单元值。壁热作为换热量指标，'
                   '末态端口面焓另行复核。本报告不签发全窗口端口效能。</p>')
    pressure_scope = ""
    if INLET_PRESSURE_POWER in objectives:
        pressure_scope = ('<p class="note">静压功率指标适用于经复验的 5 MPa SCN2 稳态工况。'
                          '两侧分别用实测入口质量流率除以入口温度处的表密度，再乘以本侧静压降，'
                          '两侧求和后以微瓦（uW）表示。入口体积流量同时与设定入口速度乘实测入口面积核对。'
                          '该指标用于比较工况的静压代价。电泵功耗、总压损失、熵产及可压缩压力功积分需另行计算。</p>')
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>代理模型评估</title><style>{_style(revision)}</style></head>
<body><header><h1>代理模型评估</h1><p>稳态 V221 CFD 回归数据 · 分组留出评估 · 预测未获求解或设计授权</p></header>
<main><section class="stats" aria-label="分组统计">{summary}</section>
<section class="panel"><h2>观测与分组</h2><dl>{receipt}</dl><p class="note">{split_summary}</p>
<p class="note">按声明的 SI 输入范围归一化，以欧氏距离连接邻近工况。同一组完整划入训练或留出，失败行保留来源且不拟合。</p>
<div class="group-list">{_groups(dataset)}</div>{caution}</section>
<section class="panel"><h2>留出预测与实际 CFD</h2>
<p class="note">误差以原始物理单位计算。95% 为固定模型给出的点态潜在响应区间；留出命中数不代表实验覆盖率或区间校准。</p></section>
{_assessment_cards(objectives, units, assessed)}
{_front_section(objectives, units, observed, candidates, info)}
{_candidate_section(objectives, units, dataset["parameters"], candidates, info)}{_support_section(dataset, assessment, recommendations) if revision == 3 else ""}
<section class="panel"><h2>样本来源与失败排除</h2><p class="note">展开原批次行可核对配置、运行清单与原生 Case/Data 的 SHA-256。</p>
{_samples(dataset, objectives, units)}</section>
<section class="panel"><h2>适用性</h2><p class="note">本页区分稳态软件回归实算、留出预测和候选建议。训练与留出分离不等于物理独立性；网格、实验及模型误差尚未量化。</p>{pressure_scope}</section>
</main></body></html>"""
