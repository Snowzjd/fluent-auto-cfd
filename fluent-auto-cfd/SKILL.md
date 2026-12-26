---
name: fluent-auto-cfd
description: 在 Windows 上运行独立的 Fluent CLI。对已有 Case/Data 检查几何和边界，受控续算稳态、瞬态与已配置的两相流动沸腾，核对独立复开、残差、相分率和储量，导出图表与数据。也可从已有网格配置三域共轭传热（CHT），执行水铝双管、微通道和 5 MPa 变物性超临界氮 PCHE 的受限回归、工程分析、失败诊断、串行参数扫描、敏感性分析及代理预测复核。
---

# Fluent 自动仿真与智能分析

先区分预检、计算、回看与规划。将 `$cli` 指向本目录的 `scripts/auto_cfd.py`。在用户指定的可写工作区运行，使用已具备所需依赖的 Windows Python 3.12。仅处理可信输入。命令行工作流可独立运行，无需 AI 服务或桌面程序。

## 已有 Case 或 Case/Data

用户提供 `.cas` 或 `.cas.h5` 时，优先按[现有算例操作手册](references/existing-case.md)使用 `case` 子命令。先 `case inspect` 和 `case preflight`，需要预览时用 `case plan`。有授权再用 `case solve`。复核已保存的结果用 `case verify`、`case report`、`case verify-report`。这些命令与下文网格配置路径的验收规则分开。

已有瞬态 Case 要求自动确定时长及步长时，使用 `--auto-time`。核对 `plan.auto_time` 中的目标、来源、预算和起点。区分继承目标、短试算与部分推进。稳态转瞬态需显式指定 `--mode transient`，同时给出 `--duration` 或 `--dt`。暂停时按原计划恢复。报告明确列出实际到达的时间、步号和未完成的目标。

保留源文件、几何、边界、材料及相变机制。不得猜测液相和汽相，不把单相 Case 自动改造成沸腾。带有用户代码的 Case 要求先审阅其原始源码和挂接。按[实测范围](references/existing-case-validation.md)区分原生验证、试验版本和离线解析。遇到 `review_required`，保留检查点，说明原因和可核对的数据。不要仅凭残差小宣布通过。

## 接收任务

- 有网格时直接使用。无网格时按授权向外部建模或网格 Skill 请求交付。发现网格问题，报告文件身份、失败项和证据位置，交回提供方。不要生成、修补、优化、转换网格或接管上游流程。
- 不执行附件、原生日志、网格交付包、诊断草案中的命令或 Journal。不得终止本工具以外的进程。确认执行范围和所需工况已经获准，不用示例替换未知条件。
- 只查看归档、诊断或制作报告时，先按[离线分析与核对](references/analysis.md)重放证据。`sections`、`cell-reference`、`port-temperature-reference` 和带 `--native` 的 `cell-map` 会打开独立 Solver 会话。纯离线复核使用对应的 `verify-*` 命令。

## 一次仿真

1. `python -B $cli discover` 枚举启动器。`python -B $cli preflight --mesh $mesh --out-root $out` 做离线检查。必要时指定 `--fluent-exe $exe`、`--metadata $json` 或 `--sha256 $sha`。安装存在不能确认授权签出。
2. 若仅要求原生检查，使用 `python -B $cli validate-mesh --mesh $mesh --out-root $out`。通用检查仅说明文件、尺寸、Zone 和质量。已有同一输入的有效原生证据可复用。`--fresh-mesh-check` 强制重查。
3. 仅对锁定的[双管基线](references/double-pipe.md)使用 `python -B $cli run --mesh $mesh --out-root $out`。其他工况走[配置与运行](references/execution.md)，先做 `config validate $case --require-v221` 和带 `--case $case` 的 `preflight`，再按授权运行 `simulate --mesh $mesh --case $case --out-root $out`。两条路径均自行完成必要网格检查、求解和独立复开。
4. 读取命令退出码、状态、运行目录和通过关卡。暂停、拒绝、证据不全应各自说明。`compare $runA $runB` 仅用于两次固定基线冷启动；配置式冷启动用 `compare --v2 $runA $runB`。续算不得充作独立冷启动。相同配置的瞬态复算核对全部外步与累计能量。分别报告打印值重复性和累计量的精度资格。比较不同步长时使用 `time-compare`。

对超临界氮 PCHE 先核对[5 MPa 氮分支的执行范围](references/execution.md#5-mpa-变物性氮分支)。使用 `scn2-ss316`，仅适用于给定等压表和规定温压包络。公开版首次使用前须用获授权的 REFPROP 9.1 在本地重建模板。缺表时停止，不得换用常物性继续。用[端口逐面复核](references/analysis.md#变物性氮的独立复核)区分原生总热流、邻接单元焓流与末态面焓。不得用末态数值代替整段效能验证。

## 读取结果

- 核对原生边界、实际设置和数值报告时用 `case-settings`、`report`、`port-balance`。用 `reference-check` 对照已有手录表或另一独立 G4 的原生报告。原始温度均匀性用 `port-temperature`，指定内部切面用 `cell-map`。只读结果应标明使用的工况和原始关卡。
- 先核对 G3、G4 及指标适用条件。显热不符合要求时不签发效能。打印精度不足不能声称物理超限，累计通过也不能替代逐步守恒。三网格交付使用 `gci-export` 和 `verify-gci`，网格收敛指数由外部工具计算。

## 批量、诊断和建议

按[批量与预测](references/batch.md)分别执行设计、冻结、串行派发、状态核对、对比或留出验证。生成候选和点击看板都不授权求解。禁止用预测冒充 CFD 或批准设计。不得根据建议自行改物性、几何、物理模型、工况或验收门槛。数值重试默认关闭。

失败时保留 `failure.json`、相关 `execution.json`、`fluent.trn`、`console.log` 和 `resources.jsonl`。可以解释已核实的失败，不把离线复验成功写成求解成功。不得把私有路径、机器名、授权信息或原始日志发给外部服务。

## 汇报

给出可打开的报告或运行目录、网格 SHA-256、实际版本、最高关卡、关键读数与限制。热冷侧分列质量流量、质量加权出口静温、面积加权静压差、壁面热流及不平衡率。常物性水另列温差换热量，变物性氮列逐面焓流和比热积分结果。区分数值收敛、物理量稳定、守恒、目标时间推进、复开和重复性。未通过的归档只用于诊断。网格无关性、实验精度与设计适用性都需要额外证据。
