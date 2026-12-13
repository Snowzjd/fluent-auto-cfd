"""Standalone Chinese HTML for a Morris screening report."""

from __future__ import annotations

from html import escape
from math import isfinite

from .parameters import MAX_CASES
from .report import _HASH, _PARAMETERS, _RUN


_STATISTICS = ("mu", "mu_star", "sigma")
_STYLE = """
:root{color-scheme:light;--ink:#18324a;--muted:#4e6477;--line:#d9e4eb;--canvas:#f4f8fa;--blue:#146585}
*{box-sizing:border-box}body{margin:0;background:var(--canvas);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei UI",sans-serif}
header,main{width:min(1160px,100% - 48px);margin:auto}header{padding:38px 0 18px}main{padding-bottom:28px}
h1,h2,p{margin:0}h1{font-size:clamp(28px,4vw,43px);line-height:1.2}h2{font-size:21px}
header p,section p{margin-top:7px;color:var(--muted)}
.panel{padding:18px;margin:0 0 15px;background:white;border:1px solid var(--line);border-radius:12px}
dl{margin:0;display:grid;grid-template-columns:max-content minmax(0,1fr);gap:5px 16px}dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}
code{font:12px/1.4 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}
.table-wrap{margin-top:12px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e4ecf1;text-align:left;padding:7px 10px;white-space:nowrap}
thead th{background:#eef4f7;color:#334e63}tbody tr:hover{background:#f5faff}td.num{text-align:right}
.field-code{display:block;color:var(--muted)}.bar{display:block;height:.35rem;min-width:4.5rem;margin-top:4px;background:#e1eef3}
.bar i{display:block;height:100%;background:var(--blue)}
details{border-top:1px solid var(--line);margin-top:10px;padding:9px 0 0}summary{cursor:pointer;font-weight:650}
summary:focus-visible{outline:2px solid var(--blue);outline-offset:3px}
@media(max-width:750px){header,main{width:min(1160px,100% - 24px)}header{padding-top:20px}.panel{padding:13px}dl{grid-template-columns:1fr;gap:4px}}
@media print{body{background:white}header,main{width:100%}thead{display:table-header-group}}
"""


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Morris {label} must be nonempty text")
    return escape(value)


def _number(value, label):
    if type(value) in (int, float):
        try:
            numeric = float(value)
        except OverflowError:
            pass
        else:
            if isfinite(numeric):
                return numeric
    raise ValueError(f"Morris {label} must be a finite number")


def _statistics(stats, label):
    if not isinstance(stats, dict):
        raise ValueError(f"Morris {label} statistics must be an object")
    values = tuple(_number(stats.get(key), f"{label} {key}") for key in _STATISTICS)
    if values[1] < 0 or values[2] < 0:
        raise ValueError(f"Morris {label} mu_star and sigma must be nonnegative")
    return values


def _digest(value, label):
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"Morris {label} must be a SHA-256 digest")
    return value


def _format(value):
    return format(value or 0.0, ".6g")


def _field(field):
    code = _text(field, "parameter field")
    if field in _PARAMETERS:
        return f"{_PARAMETERS[field][0]}<code class=\"field-code\">{code}</code>"
    return f"<code>{code}</code>"


def _summary_row(field, input_unit, normalized, physical, maximum, output_unit):
    mu, mu_star, sigma = normalized
    width = 100 * (mu_star / maximum) if maximum else 0
    bar = f'<span class="bar" aria-hidden="true"><i style="width:{width:.5f}%"></i></span>'
    return (
        f'<tr><th scope="row">{field}</th><td>{input_unit}</td>'
        f'<td class="num">{_format(mu)}</td><td class="num">{_format(mu_star)}{bar}</td>'
        f'<td class="num">{_format(sigma)}</td><td>{output_unit} / ({input_unit})</td>'
        + "".join(f'<td class="num">{_format(value)}</td>' for value in physical)
        + "</tr>"
    )


def _trajectories_html(steps, run_ids, dimension, output_unit):
    sections = []
    for index, trajectory in enumerate(steps):
        rows = []
        base = index * (dimension + 1)
        for point, (field, unit, normalized, physical) in sorted(trajectory.items()):
            rows.append(
                f'<tr><th scope="row">{point} → {point + 1}</th><td>{field}</td>'
                f'<td><code>{run_ids[base + point]}</code></td>'
                f'<td><code>{run_ids[base + point + 1]}</code></td>'
                f'<td class="num">{_format(normalized)}</td><td class="num">{_format(physical)}</td>'
                f"<td>{output_unit} / ({unit})</td></tr>"
            )
        sections.append(
            f"<details><summary>轨迹 {index}</summary><div class=\"table-wrap\"><table>"
            '<thead><tr><th>点对</th><th>变化参数</th><th>起点运行 ID</th><th>终点运行 ID</th>'
            f'<th>归一化效应 ({output_unit})</th><th>SI 效应</th><th>SI 效应单位</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div></details>"
        )
    return "".join(sections)


def render_sensitivity(effects: dict) -> str:
    """Render Morris results and their verified batch provenance as offline HTML."""
    if not isinstance(effects, dict) or effects.get("method") != "morris_oat":
        raise ValueError("Expected a Morris OAT effects object")

    metric = _text(effects.get("metric"), "metric")
    output_unit = _text(effects.get("output_unit"), "output unit")
    plan_hash = _digest(effects.get("plan_sha256"), "plan_sha256")
    design_hash = _digest(effects.get("design_sha256"), "design_sha256")
    count = effects.get("trajectories")
    parameters = effects.get("parameters")
    if type(count) is not int or count < 2 or not isinstance(parameters, dict) or not parameters:
        raise ValueError("Morris requires at least two trajectories and one parameter")
    dimension = len(parameters)
    samples = count * (dimension + 1)
    if samples > MAX_CASES:
        raise ValueError(f"Morris exceeds {MAX_CASES} design points")
    delta = _number(effects.get("delta_normalized"), "normalized step")
    if not 0 < delta <= 1:
        raise ValueError("Morris normalized step must be in (0, 1]")

    run_ids = effects.get("run_ids")
    if (
        not isinstance(run_ids, list) or len(run_ids) != samples
        or any(not isinstance(run_id, str) or not _RUN.fullmatch(run_id) for run_id in run_ids)
        or len(set(run_ids)) != samples
    ):
        raise ValueError("Morris requires one unique run ID per design point")

    steps = [{} for _ in range(count)]
    summaries = []
    for field, data in parameters.items():
        name = _field(field)
        if not isinstance(data, dict):
            raise ValueError("Morris parameter data must be an object")
        input_unit = _text(data.get("input_unit"), "input unit")
        normalized = _statistics(data.get("normalized"), "normalized")
        physical = _statistics(data.get("per_si_unit"), "SI")
        summaries.append((name, input_unit, normalized, physical))

        rows = data.get("elementary_effects")
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError("Morris requires one elementary effect per parameter and trajectory")
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Morris elementary effects must be objects")
            trajectory, start, end = (row.get(key) for key in ("trajectory", "from_point", "to_point"))
            if (
                any(type(index) is not int for index in (trajectory, start, end))
                or not 0 <= trajectory < count or not 0 <= start < dimension or end != start + 1
                or trajectory in seen or start in steps[trajectory]
            ):
                raise ValueError("Morris elementary effects require unique consecutive point pairs per trajectory")
            seen.add(trajectory)
            steps[trajectory][start] = (
                name, input_unit, _number(row.get("normalized"), "normalized effect"),
                _number(row.get("per_si_unit"), "SI effect"),
            )

    summaries.sort(key=lambda summary: summary[2][1], reverse=True)
    maximum = summaries[0][2][1]
    summary_html = "".join(_summary_row(*summary, maximum, output_unit) for summary in summaries)
    trace_html = _trajectories_html(steps, run_ids, dimension, output_unit)
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Morris 敏感性筛选</title><style>{_STYLE}</style></head>
<body><header><h1>Morris 敏感性筛选</h1><p>以逐次改变一个参数的轨迹计算输出响应的基本效应。</p></header>
<main><section class="panel" aria-label="设计与样本">
<dl><dt>响应指标</dt><dd><code>{metric}</code>（输出 SI 单位 <code>{output_unit}</code>）</dd>
<dt>设计与样本</dt><dd>{dimension} 个参数，{count} 条轨迹，每条 {dimension + 1} 个点，共 {samples} 个设计点和运行，得到 {count * dimension} 个基本效应。</dd>
<dt>归一化步长幅值</dt><dd>|Δu| = {_format(delta)}（无量纲）</dd>
<dt>设计 SHA-256</dt><dd><code>{design_hash}</code></dd><dt>批次计划 SHA-256</dt><dd><code>{plan_hash}</code></dd></dl>
</section>
<section class="panel"><h2>参数效应</h2>
<p>输入 u 按各参数的设计范围线性归一化至 [0, 1]。归一化基本效应为 Δy / Δu，量纲与输出 y 相同。SI 基本效应为 Δy / Δx，单位为输出 SI 单位除以输入 SI 单位。两种步长均保留方向。</p>
<p>μ 为带符号效应的均值，μ* 为绝对值的均值，σ 为带符号效应的样本标准差。按归一化 μ* 降序排列，条形长度相对于本批最大归一化 μ*，各参数使用同一比例。</p>
<div class="table-wrap"><table aria-label="参数效应统计"><thead>
<tr><th rowspan="2" scope="col">参数</th><th rowspan="2" scope="col">输入 SI 单位</th>
<th colspan="3" scope="colgroup">每单位归一化输入 ({output_unit})</th>
<th colspan="4" scope="colgroup">每单位 SI 输入</th></tr>
<tr><th scope="col">μ</th><th scope="col">μ*</th><th scope="col">σ</th><th scope="col">效应单位</th>
<th scope="col">μ</th><th scope="col">μ*</th><th scope="col">σ</th></tr>
</thead><tbody>{summary_html}</tbody></table></div></section>
<section class="panel"><h2>分轨迹计算依据</h2>
<p>轨迹和点从 0 编号。每行给出相邻点的运行 ID、发生变化的输入及其带符号基本效应。</p>
{trace_html}</section>
<section class="panel"><h2>适用性</h2>
<p>本报告使用通过验收的稳态软件回归样本，在所选参数范围、步长和轨迹内进行筛选。较大的 σ 表示效应随轨迹变化，可能来自非线性、参数交互或数值误差。轨迹统计无法区分这些来源。</p>
<p>预测精度、实验一致性及网格独立性需分别验证。参数排序随设计范围和样本变化。</p>
</section></main></body></html>"""
