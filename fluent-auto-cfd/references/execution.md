# 工况配置与原生执行

已有 `.cas` 或 `.cas.h5` 时请先阅读[现有算例操作手册](existing-case.md)。本页介绍以网格和配置文件为输入的原有 CHT 流程，保留其 V221 版本、适配器和验收要求。

下列命令在工作区的 PowerShell 使用。源码分支中 `$cli` 指向 `fluent-auto-cfd/scripts/auto_cfd.py`。独立 Skill 安装后，`$cli` 指向安装目录内的 `scripts/auto_cfd.py`，示例和依赖文件也在安装目录中。`$mesh` 为用户交付的网格，`$out` 为可信输出根目录。所有产物使用独立路径。Python 3.12 需要 psutil、Pydantic 2 和 PyYAML，版本范围见仓库 `requirements.txt`。

## 先核对输入

```powershell
$case = 'examples/double_pipe_cht.yaml'
python -B $cli config validate $case --require-v221
python -B $cli config resolve $case --output resolved.json
python -B $cli preflight --mesh $mesh --case $case --out-root $out
```

- 使用 `config schema --output schema.json` 获取展开后的数据约束。模板按 `base.yaml`、领域模板（`water-aluminum.yaml` 或 `scn2-ss316.json`）、具体 YAML 或 JSON 顺序合并。工况不加载 Python、外部模板路径或自定义 YAML 标签。`config diff $first $second` 比较展开后的内容。`config migrate examples/double_pipe_cht.json --output upgraded.json` 读取旧基线并写新文件。原文件和已有产物均保留。
- 以米、秒、千克、开尔文、帕、瓦为单位。冻结网格 SHA-256、单元数、范围、质量门槛、冷热侧入口面积与流向、三域及 wall/shadow、绝热面、周期平移。按角色校验 Zone 唯一性和相邻域。只有上下文能唯一确定时才可映射，冲突或缺项必须停止。未给定水力直径不得推算 Re、Nu 或 Darcy 摩擦因子。
- 通用格式为 Fluent ASCII/Binary MSH 和 MSH HDF5，也能接收满足交付文件契约的目录。带 `.msh` 扩展名的 Gmsh 文件不能直接送入 Solver。无有效 G1 或启动器、网格、检查命令和证据身份变化时重查。每次新运行仍检查身份。
- `config validate` 不带 `--require-v221` 时必须另看 `eligible_v221`。常物性水铝分支为三域、层流、能量方程、无重力、外绝热、零初速和初始表压的压基 SIMPLE。可含一个横向平移周期对。温变物性仅开放下述氮分支。双管基准见[各域工况和门槛](double-pipe.md)，其质量限制不通用于其他网格。

## 5 MPa 变物性氮分支

使用 `template: scn2-ss316`。该模板与水铝分支共用 `cht-v2` 和 `simulate`，仅接受稳态、层流、两侧逆流、无重力、无周期面、外壁绝热、初始静止的三域 CHT。两个压力出口均为 0 Pa 表压，操作绝压固定为 5,000,000 Pa。两侧分别给出湿周对应的水力直径、自由流通面积、长度和带方向的轴。给定质量通量 G 时，填入 `inlet_velocity_m_s = G / ρ(T_in, 5 MPa)`。

- 流体为纯氮，密度、比热、黏度、导热率采用 REFPROP 9.1 的 5 MPa 等压线。316 不锈钢比热和导热率采用 NIST 低温拟合，标称密度 8,000 kg/m³。6 张分段线性表各有 76 个节点，温度间隔 2 K。公开版不附带 REFPROP 物性数据。首次在源码仓库或解压后的 Skill 根目录执行 `python -B tools/prepare_nitrogen.py --refprop-root "<本机获得授权的 REFPROP 9.1 安装目录>"`，添加 `--check` 可复查已生成文件。仅支持核验通过的 Windows x64 环境。已具备合格模板时，日常仿真无需调用 REFPROP。
- 输入初温、入口和回流温度须在 155–210 K。每次原生报告及复开均核查两流体域极值和端口，要求 150–220 K、表压幅值 ≤ 1,000 Pa。表中 220 K 以上的节点不扩大运行资格。不能据此宣称迭代采样间从未越界，也不能按任意压力或相态使用这套表。
- 两路用全表最低黏度保守检查 `ρ_in U_in Dh / μ_min ≤ 1700`，这是本回归的范围保护。压降必须为正，质量不平衡限值不宽于 10⁻⁴，能量与壁热偏差限值不宽于 1%。`advective_check` 固定为 `diagnostic`，逐面热收支在 G4 后单独评价。
- 首次设置和独立复开从原生 summary 与 settings 核对激活方法、量纲、节点、流固分配、材料与工况。任一不符即停止。不得把不适用的工况切回常物性水铝，或用重力关闭的结果证明浮力可以忽略。

仓库示例 `examples/pche_n2_medium.yaml` 对应外部交付的 29,160 格六面体模型。两路方形直通道各 1 mm × 1 mm × 30 mm，钢隔板及围壁 0.4 mm。热侧沿 +x，冷侧沿 −x。入口 200 / 160 K，质量通量各 12 kg/(m²·s)，固体初温 180 K。一阶 100 步、二阶 400 步，每 10 步采样。该配置的网格哈希、Zone 和质量门槛仅用于对应交付，换网格需重新绑定。

## 明确授权后执行

```powershell
python -B $cli simulate --mesh $mesh --case $case --out-root $out
```

使用 V221 的 Journal/TUI，`3ddp -g -t1`，只启动 Solver。`--fluent-exe` 可指定真实启动器。检测到其他会话时停止，勿强行关闭。仅本次原生执行能佐证该次 Solver 授权，Meshing、HPC 或多席资格需另查。每会话默认启动、停滞和总时限 180、600、3600 秒。失败时查运行清单、阶段记录及资源采样。

稳态看完整二阶末窗各采样、残差、波动与守恒。`examples/double_pipe_transient.yaml` 用一阶隐式、固定步长，逐步核对物理时钟、内迭代残差和热储存，并检查累计能量。推进 3 × 0.001 s 只能验证时间推进；相邻两个完整窗口才可做局部波动判断，不能据此认定统计收敛。

## 瞬态热收支和原生读数

在水铝回归中，`examples/double_pipe_transient_window.yaml` 固定推进 12 × 0.001 s，每步允许 160 次内迭代，逐步留存分域热通量、三域体积均温和物理时钟。对照不同时间分辨率时，保持总物理时长、材料、初场、边界、数值方法、内迭代上限、读回方式和验收要求一致。

`control.bulk_temperature_readback` 默认为 `kelvin`，兼容已有工况哈希。对于温差较小的瞬态，可在新建的工况中明确选择 `kelvin-celsius`。这仅改变报告读数，所有输入和物理量计算均采用 SI 制。仓内 `examples/double_pipe_transient_paired.yaml` 是 48 × 0.00025 s 的已复开示例。

1. 在同一外步末，先记录三个域的摄氏体积均温，立即恢复 K 并再次读回。两次读数间不迭代，不设置工况。归档中 `bulk_c_hot`、`bulk_c_cold`、`bulk_c_solid` 是额外原生记录，原来的 `*_t_bulk` 仍为 K。
2. 用十进制加 273.15 换算，检查同域两个 8 位有效数字的舍入区间相交。缺项、顺序或单位错误、互不相容，或摄氏读数未改善分辨率，均停止该路径。每张表要求表头和单位唯一、三域各一行、Net 一行，并按已核实的三域体积与打印精度重算总体积均温。两次读数来自同一状态，不能按独立测量缩小置信区间。
3. 蓄热项取 `ρ cp V (Tn−Tn−1)/Δt`。温差的不确定度取相邻读数的半末位及换算误差之和，首步以指定初温为准。再计入体积和通量的打印误差。累计收支用全部外步末通量积分和初末温度变化，逐步与累计两项都要通过。
4. 设绝对收支残差为 R、打印界为 U、当前参考功率或累计参考能量为 S。S 为正且 `R+U ≤ 限值×S` 才通过。`R−U > 限值×S` 为明确超限，其余或参考量不足时精度未决。未决保留拒绝状态，不能通过放宽判据或改写历史档解决。

## 检查点、停止与重试

仅在配置含相应检查点时，才可按约定暂停。稳态 `checkpoint_every` 和 `--pause-after` 以迭代数计，瞬态以外步数计。双温标回归曾按 12 × 0.001 s、`checkpoint_every: 6` 运行，暂停时为第 6 步、内迭代累计 960，凭据为 `checkpoints/cp-00000006.json`。续算必须沿用原来的控制字段和工况哈希。例中 `$mesh` 须对应微通道工况，第二条需使用第一条返回的运行目录 `$paused`。

```powershell
$case = 'examples/mc_checkpoint.yaml'
python -B $cli simulate --mesh $mesh --case $case --out-root $out --pause-after 200
$receipt = Join-Path $paused 'checkpoints/cp-00000200.json'
python -B $cli simulate --mesh $mesh --case $case --out-root $out --resume-from $receipt
```

保留同一输出根和原始证据。续算要校验源档、步号、配置和 Case/Data 身份，并核对拼接后的监控序列。损坏的检查点不能用作恢复输入。超时、授权错误、原始证据不全或物理判断失败应停止并报告。

只有用户授权数值调整时，才可在独立冷启动中使用 `--recovery-attempts 1` 或 `2`。仅针对符合条件的数值失败，将 SIMPLE 的压力和动量松弛系数降至 0.18/0.35、0.12/0.25 的规定上限，不升高系数。每次尝试独立留档，不修改原工况、物性、几何、物理模型和门槛。`verify-recovery $recoveryDir` 核对尝试及回滚证据，核对通过仍要单看每次求解结论。
