"""Short, bounded time-history views of a verified first-order transient CHT run."""
from __future__ import annotations

from math import fsum

from ..config.models import SIDES
from ..monitoring.thermometry import dual_readback, storage_reading


_DOMAINS = (*SIDES, "solid", "global")
_SIGNALS = (("t_out_k", "出口静温", "K"), ("dp_pa", "静压降", "Pa"), ("duty_w", "壁热功率", "W"))


def terminal_thermometry(run):
    """Expose the verified solve-end inputs used for transient storage."""
    control = run.case.control
    if control.mode != "transient" or not dual_readback(control):
        return None
    sample = run.samples[-1]
    domains = {}
    for domain in (*SIDES, "solid"):
        temperature, uncertainty = storage_reading(sample, domain, control)
        domains[domain] = {
            "native_k": sample[domain + "_t_bulk"],
            "native_c": sample["bulk_c_" + domain],
            "storage_temperature_k": temperature,
            "storage_uncertainty_k": uncertainty,
        }
    return {"step": sample["step"], "domains": domains}


def render_thermometry(readback, table):
    if readback is None:
        return ""
    rows = []
    for domain, label in (("hot", "热流体"), ("cold", "冷流体"), ("solid", "固体")):
        row = readback["domains"][domain]
        # The default table formatter would truncate these native eight-digit reads.
        rows.append([label, format(row["native_k"], ".8g"), format(row["native_c"], ".8g"),
                     str(row["storage_temperature_k"]), str(row["storage_uncertainty_k"])])
    return (
        "<h2>末步蓄热温度 · 双温标读数</h2>"
        f"<p>第 {readback['step']} 步的同一体积平均静温以 K 和 °C 各读取一次。"
        "核对两种读数的打印舍入区间后，将 °C 读数加 273.15，作为蓄热计算所用温度。"
        "温度精度界计入打印舍入与浮点换算误差。</p>"
        + table(["计算域", "原生读数 / K", "原生读数 / °C", "蓄热计算温度 / K", "温度精度界 / K"], rows)
        + "<p>双温标读数仅用于提高蓄热温度的读数分辨率。求解工况与验收限值沿用算例配置。</p>"
    )


def trajectory(g3):
    """Show the terminal two windows, at most 12 individual samples. Never infer missing steps."""
    stats = g3["statistical_stability"]
    if stats["status"] == "insufficient_evidence":
        return None
    fields = stats["fields"]
    window = fields["hot_t_out_k"]["window"]
    rows = g3["step_details"]
    last = g3["step"]
    if (g3.get("passed") is not True or g3.get("physical_time_completed") is not True
            or g3.get("statistical_convergence_claimed") is not False or last != len(rows)
            or len(rows) < 2*window or any(x["window"] != window or x["available"] != last
                                            for x in fields.values())):
        raise ValueError("Unbound transient statistics")
    selected = rows[-min(12, 2*window):]
    output = []
    for n, row in enumerate(selected, last-len(selected)+1):
        if row["step"] != n or row.get("passed") is not True:
            raise ValueError("Discontinuous or unacceptable transient step")
        b = row["balance"]
        output.append({
            "step":n, "time_s":row["time_s"], "inner_iterations":row["inner_iterations"],
            "residual_window":row["tail_size"], "residuals_passed":row["residuals_passed"],
            "max_mass_error":max(b["mass_error"].values()),
            "max_domain_energy_error":max(b["energy_error"].values()),
            "max_upper_energy_error":max((abs(b["residual_w"][d])+b["precision_w"][d])/b["reference_w"][d]
                                         for d in _DOMAINS),
            "net_in_w":b["net_in_w"]["global"], "storage_w":fsum(b["storage_w"].values()),
            "residual_w":b["residual_w"]["global"],
            "global_energy_error":b["energy_error"]["global"],
            **{s+"_"+k:row["metrics"][s+"_"+k] for s in SIDES for k,_,_ in _SIGNALS}
        })
    return {"windows":[[last-2*window+1, last-window], [last-window+1, last]], "samples":output}


def _plot(samples):
    """Linear axes, common ordinate and individual point values. All labels are internal."""
    x0, x1, y0, y1 = 63, 704, 40, 198
    first, last = samples[0]["time_s"], samples[-1]["time_s"]
    values = [row[s+"_duty_w"] for row in samples for s in SIDES]
    low, high = min(0., min(values)), max(0., max(values))
    if first >= last or high <= low:
        return ""
    parts = ['<figure><svg role="img" aria-label="末段壁面热功率随物理时间变化" '
             'width="100%" viewBox="0 0 740 244" font-size="13" fill="#36536b" '
             'style="display:block;max-width:920px;margin:auto">'
             '<text x="18" y="19">壁热功率 / W</text>'
             '<text x="411" y="19" fill="#b04129">● 热侧放热</text>'
             '<text x="568" y="19" fill="#126294">◆ 冷侧吸热</text>']
    def x(t):
        return x0+(t-first)/(last-first)*(x1-x0)
    def y(value):
        return y1-(value-low)/(high-low)*(y1-y0)
    for i in range(5):
        value = low+(high-low)*i/4
        pos = y(value)
        parts.append(f'<path stroke="#dce5eb" d="M{x0} {pos:.2f}H{x1}"/>'
                     f'<text text-anchor="end" x="{x0-8}" y="{pos+4:.2f}">{value:.4g}</text>')
    for i in sorted({0, (len(samples)-1)//2, len(samples)-1}):
        t = samples[i]["time_s"]
        parts.append(f'<text text-anchor="middle" x="{x(t):.2f}" y="217">{t:.5g}</text>')
    parts.append('<text text-anchor="middle" x="378" y="240">物理时间 / s</text>')
    for s, label, color in (("hot","热侧","#b04129"),("cold","冷侧","#126294")):
        points = [(x(r["time_s"]),y(r[s+"_duty_w"])) for r in samples]
        path = " ".join(f"{u:.2f},{v:.2f}" for u,v in points)
        parts.append(f'<polyline points="{path}" stroke="{color}" stroke-width="2.5" fill="none"/>')
        for row,(u,v) in zip(samples, points):
            title = f'<title>{label} · 第 {row["step"]} 步 · {row[s+"_duty_w"]:.8g} W</title>'
            parts.append(f'<circle fill="{color}" cx="{u:.2f}" cy="{v:.2f}" r="4">{title}</circle>'
                         if s=="hot" else f'<rect x="-3.5" y="-3.5" width="7" height="7" fill="{color}" '
                         f'transform="translate({u:.2f} {v:.2f}) rotate(45)">{title}</rect>')
    return "".join(parts) + '</svg><figcaption>每个点对应一次真实外步末报告。热侧放热与冷侧吸热采用各自正方向，瞬态差值需结合蓄热解释。</figcaption></figure>'


def render_trajectory(analysis, table, percent):
    recorded = analysis.get("transient_history")
    if not recorded:
        return ""
    info = analysis["statistical_stability"]
    labels = {"stable":"局部平稳", "varying":"仍在变化"}
    windows = recorded["windows"]
    spans = ["第 "+str(first)+"–"+str(last)+" 步" for first,last in windows]
    rows = []
    for side,label in (("hot","热侧"),("cold","冷侧")):
        for key,name,unit in _SIGNALS:
            field = info["fields"][side+"_"+key]
            rows.append([label+name+" / "+unit, *field["means"], *field["stddev"],
                         field["range"], field["limit"], labels[field["status"]]])
    body = '<h2>末段双窗口 · '+labels[info["status"]]+'</h2>'
    body += '<p>窗口 A 取'+spans[0]+'，窗口 B 取'+spans[1]+'。每个外步取一次末值，σ 为各窗总体标准差。'
    body += ('按两个窗口合并后的极差判别。温度采用绝对限值，压降和壁热采用合并均值绝对值乘相对限值。'
             '该诊断独立于时间推进验收。</p>')
    body += table(["量及单位","A 均值","B 均值","A σ","B σ","合并极差","限值","局部判断"],rows)
    samples = recorded["samples"]
    body += _plot(samples)
    body += '<h2>末段时钟与全域收支</h2>'
    body += (f'<p>列出末 {len(samples)} 个外步。净流入取全部外边界原生热通量之和，蓄热率取热流体、冷流体、固体之和。'
             '差值为净流入减蓄热率。最后一列取三个域及全域中计入打印精度后最大的相对误差上界，'
             f'与 {percent(analysis["criteria"]["energy_imbalance"])} 的验收限值比较。</p>')
    body += table(["外步","时间 s","内迭代","净流入 W","蓄热率 W","差值 W","全域不平衡","最大误差上界"],
                  [[r["step"], r["time_s"], r["inner_iterations"], r["net_in_w"], r["storage_w"],
                    r["residual_w"], percent(r["global_energy_error"]), percent(r["max_upper_energy_error"])]
                   for r in samples])
    return body


def render_energy_rejection(diagnostic, table, note, percent):
    """Report W by step and J over the run. The two tests are independent."""
    names = {"hot": "热流体", "cold": "冷流体", "solid": "固体", "global": "全域"}
    states = {"pass": "通过", "unresolved": "精度未决", "fail": "明确超限"}
    limit = percent(diagnostic["relative_limit"])
    body = "<h2>逐步能量核算与输出精度</h2>"
    body += note("门槛 " + limit + "。净热输入减去蓄热等于收支残差。将打印误差计入后，上界不超过门槛方可通过。"
                 "若区间跨越门槛或参考量不足，标记为精度未决。下界超过门槛，标记为明确超限。")
    rows = diagnostic["issues_w"]
    counts = diagnostic["counts"]
    body += ("<p>共 " + str(diagnostic["steps"]) + " 步。涉及精度未决的时间步 "
             + str(len(counts["unresolved"]["step_ids"])) + " 个，涉及明确超限的时间步 "
             + str(len(counts["fail"]["step_ids"])) + " 个。不同域可能在同一步触发不同原因。</p>")
    def columns(r):
        return [r["residual"], r["precision"], r["reference"], percent(r["ratio"]),
                percent(r["lower"]), percent(r["upper"]), states[r["status"]]]
    if rows:
        body += table(["外步", "时间 / s", "区域", "残差 / W", "打印界 / W", "参考功率 / W", "中心偏差",
                       "下界", "上界", "判定"], [[r["step"], r["time_s"], names[r["domain"]], *columns(r)]
                                                   for r in rows[:60]])
        if len(rows) > 60:
            body += "<p>上表显示前 60 个未通过的步与域组合。全部记录见诊断 JSON。</p>"
    body += "<h3>累计收支</h3>" + table(
        ["区域", "残差 / J", "打印界 / J", "参考能量 / J", "中心偏差", "下界", "上界", "判定"],
        [[names[d], *columns(r)] for d,r in diagnostic["cumulative_j"].items()])
    body += ("<p>逐步参考功率由各域交换功率确定，全域取各域最大值。累计参考能量按照每步参考功率乘步长求和。"
             "累计蓄热由初末温度直接核对。累计检查不能替代逐步检查。</p>")
    return body
