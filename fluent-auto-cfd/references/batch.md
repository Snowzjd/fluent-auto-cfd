# 串行计算、敏感性与预测

`$cli` 指向本 Skill 的 `scripts/auto_cfd.py`。输入模板、网格与工况约束见[配置与运行](execution.md)。以下示例均使用新输出目录。保持原始输入和批次所在目录可读。

## 设计并冻结

```powershell
$case = 'examples/double_pipe_cht.yaml'
$space = 'examples/double_pipe_velocity_space.json'
$design = 'work/dp-design'
$batch = 'work/dp-batch'
python -B $cli batch design --case $case --space $space --method morris --levels 10 --count 8 --seed 20261213 --output $design
python -B $cli batch create --case $case --table "$design/table.json" --mesh $mesh --output $batch
```

这两步不派发 Solver。检查 `design.json`、`table.json`、`design-receipt.json` 和 `batch.json`。参数、上下界、单位和列顺序必须一致。两变量 Morris 每条轨迹包含 3 个点，8 条共 24 个工况。规则网格用 `--method grid --levels 5 4`，LHS 或 Sobol 用 `--count` 和固定的 `--seed`。设计间不要拼接套用 Morris。

## 执行和暂停

仅对已授权参数范围执行。下列为分步操作，按需要选择。

```powershell
python -B $cli batch run $batch --max-cases 2
python -B $cli batch status $batch
python -B $cli batch run $batch
```

默认单席串行。同一队列再次 `batch run` 可继续未完成项。`batch pause $batch` 只请求在当前尝试结束后暂停。`--retry-failed 1` 指每个工况在整个队列中最多重试一次，不默认重试。先核实失败源和可重试条件。运行中断、授权阻塞、已完成和已拒绝分开记录。遇到活动归属无法证实的情况，保留台账，禁止手改状态或强制接管。

## 关闭后离线重算

```powershell
python -B $cli batch compare $batch --reference-row 1 --output work/comparison
python -B $cli batch verify-analysis $batch --report work/comparison
python -B $cli batch sensitivity $batch --design "$design/design.json" --metric hot.duty_w --output work/sensitivity
python -B $cli batch verify-analysis $batch --design "$design/design.json" --report work/sensitivity
```

对比时参考行按原始批次从 1 开始计数，列出排除项。Morris 要求每一行都通过。带符号均值 μ 反映方向，μ* 是效应绝对值的均值，σ 为样本标准差。归一化效应以参数全区间为尺度；每 SI 单位效应按实际有符号步长取差商。两者都只适用于当前设计范围。复核时可用 `--expected-sha256` 固定主 JSON。

稳态壁面换热功率和端口温差法显热是不同的量。水铝分支只在 G3 完整末窗和 G4 复开两次显热核算均满足要求时签发效能。等压氮分支的逐面证据仅描述末态，见下文。不可用值保留缺项原因，禁止补零或带入敏感性和代理模型。有效传热系数、Nu 和 UA 还要核对两次驱动温差的方向与分辨率。

## 代理模型与候选回验

```powershell
$pool = 'examples/double_pipe_midpoint_pool.json'
$study = 'work/study'
python -B $cli study $batch --objectives hot.duty_w hot.dp_pa --directions max min --reference 0 5 --seed 20261213 --candidates $pool --budget 3 --output $study
python -B $cli verify-study $batch --study $study --study-sha256 $sha --candidates $pool
```

保存第一条命令返回的 `study_sha256` 供第二条使用。先冻结有效样本、按距离分组留出评估，再用全部有效观测重拟合候选预测。未通过或不适用的结果不进目标值。候选池必须有明确的 `feasible` 布尔掩码。只训练评估时去掉候选、预算、方向和参考点参数。单目标仅用一个目标及方向，不带超体积参考点。

检查留出误差与模型区间、候选距已有观测的远近、支撑范围和收益相对误差。逐坐标范围内也可能缺乏联合数据支撑。查看候选是否在已观测输入的联合凸包内，并检查按各目标一个留出集 RMSE 作不利偏移后的收益。偏移后收益消失，应先核对排序和数据支撑。RMSE 情景不提供概率保证，模型区间也不保证真实覆盖。候选数可以少于预算。建议不会派发计算。

只有候选获得明确的网格和工况授权后，才可另行冷启动。先封存研究记录，再开始该候选的全新求解。用 `candidate-check --batch $batch --study $study --study-sha256 $sha --candidates $pool --case $candidateCase --actual $actual --output work/check.json` 离线比较，保留预测、原生值、误差和时间依据。已有回归点的重复计算只能验证软件链路，不构成新设计批准或外部盲测。

## PCHE 双氮回归的参数与资格

该示例只改变两个入口速度，固定几何、物性、5 MPa 操作绝压、200 / 160 K 入口与其余控制项。用入口密度把 8–16 kg/(m²·s) 各自换算成 m/s。对一个有两个输入的 Morris 轨迹共有 3 个计算点。当前 12 个水平、10 条轨迹、30 组工况和最多 3 个新候选均为本机预算，不代表已经证明样本充分。

```powershell
python -B $cli batch design --case examples/pche_n2_medium.yaml --space examples/pche_n2_velocity_space.json --method morris --levels 12 --count 10 --seed 20261231 --output $design
python -B $cli batch create --case examples/pche_n2_medium.yaml --table "$design/table.json" --mesh $mediumMesh --output $batch
```

串行运行与暂停沿用前述入口。关闭后使用既有 `batch compare` 与 `batch sensitivity`，可分别选 `hot.duty_w`、`hot.dp_pa`、`cold.dp_pa` 和 `exchanger.inlet_pressure_power_uw`。静压代价为各侧静压降乘原生入口质量流率除以入口表密度，再求和并换算为 µW。它仅适合局部工况比较。泵轴功、总压损失、重力压头与输送效率均需另外的模型和数据。

```powershell
$pool = 'examples/pche_n2_candidates.json'
python -B $cli study $batch --objectives hot.duty_w exchanger.inlet_pressure_power_uw --directions max min --reference 0 2 --seed 20261213 --candidates $pool --budget 3 --output $study
python -B $cli verify-study $batch --study $study --study-sha256 $sha --candidates $pool
```

设计种子来自 128 个仅使用输入数据的候选设计。留出种子单独给定。主评估按输入距离分组，最近距离阈值 0.05，未必隔离同一轨迹。附加的仓内工具 `tools/pche_trajectory_validation.py` 按整条轨迹留一。两者回答不同问题。双目标排序采用离散候选池上后验均值的贪心超体积改进，无自动求解权限。候选须在评估、重拟合、封存完成后再做独立 CFD，比较时保持相同网格。跨网格结果单列，只评价离散误差。

用 `batch status` 和尝试历史区分资源阻断、实际求解失败与运行成功。为保证签发口径一致，氮工况的优化目标限于已核实的壁热、静压及其入口折算量。末态面焓复核与整个末窗的端口效能是不同级别的证据。
