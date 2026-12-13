# 归档复核与工程分析

所有 `$run` 均指含 `run-manifest.json` 的配置式 v2 运行目录。保留同根 G1、检查点来源及所有原始文件。输出应在归档之外使用新路径。下列命令除“启动只读 Solver 对照”一节外均不启动 Fluent。

## 先判定归档

| 目的 | `python -B $cli` 之后的参数 | 适用范围 |
|---|---|---|
| 已验收运行重放 | `verify $run` | 重新核对 G0–G4 和原始报告 |
| 失败现场检查 | `diagnose $run`、`advise $run` | 查看停止阶段和现有证据，不推定完整性 |
| G3 拒绝复核 | `verify-rejection $run` | 支持的单段拒绝档，可重现失败仍算未通过 |
| 保存的设置 | `case-settings $run` | 在已支持的 V221 归档上，按哈希核对初始和末态 Case 内的入口压力外推布尔值 |
| 同一瞬态工况重复性 | `compare --v2 $runA $runB` | 必须独立冷启动，逐个外步检查物理时钟、监控量与分域累计收支 |
| 不同时间步长 | `time-compare $runA $runB $runC --output clocks.json --html clocks.html` | 两或三档同总时长的独立瞬态 G4，可省去第三档 |
| 体检与历史检索 | `audit $run`、`history --case $case $runA $runB` | 限定给定目录，区分不兼容、失败和可比项 |

```powershell
python -B $cli report $run --output $report
python -B $cli verify-report $run --report $report
```

打开 `$report/report.html`。传入已独立记录的 `--report-sha256` 可进一步绑定报告清单。复验会从原始记录重建工件。`verified` 表示复验一致，`accepted` 表示源算例验收状态。失败或暂停页不签发工程指标。

- 原生报告为工程数据的首选。两侧分别用面积加权静压之差、质量加权口面静温及流入为正的通量。`duty_w` 是壁面功率正幅值。常物性水的 `q_adv_w` 用入口流量、定压比热和温差。变物性氮的该字段含义见下节。热冷差和同侧壁热与显热偏差按正幅值较大者归一化。原生总能量、显热与壁面热量分别报告。
- 有效换热系数使用流体侧湿面积和平均壁温，与进出口静温算术平均值的温差作驱动。`Nu_eff = h_eff Dh/k`，表观 Darcy 系数 `2 Δp Dh/(ρ u² L)`，速度基于实测入口面积。无合适尺度或驱动温差不可分辨时不补值。不得把整体有效系数称作局部系数，或把含局部损失的压降直接解释为充分发展摩阻。
- 稳态报告可选 `--ports` 获取逐面有符号焓流，`--cells` 加入三域单元统计。`--fields` 和 `--plots` 仅用于通过独立复开的受支持场文件。图像不会改变验收状态。多面体优先用已核对的 `--cells`，不要强行绕过 VTK CFF 拓扑保护。Python 场分析需要匹配的 NumPy、VTK 等本地能力，读取 HDF5 数据使用隔离子进程和已核验库。不可用时保持原生统计路径。

### 变物性氮的独立复核

```powershell
python -B $cli report $run --ports --cells --plots --output $report
python -B $cli verify-report $run --report $report --report-sha256 $sha
python -B $cli energy-budget $run --output work/heat.json --html work/heat.html
python -B $cli port-temperature $run --output work/temperature.json --html work/temperature.html
```

此处 `$sha` 是独立保存的 `report-manifest.json` SHA-256。无 VTK 读取能力时先生成不带可选项的工程报告，单列尚未完成的端口面焓与单元场复核。氮算例的逐面核算仅接收独立重放合格的 G4 归档。

1. G3 以原生端口总热流、流固壁热、固体和全域的收支为准，同时检查残差、质量、压降、流向、物性包络与末窗稳定性。示例取末 10 步残差峰值及 450–500 步的 6 组报告。压降和功率按极差除以均值绝对值计算，温度用绝对极差。限值来自工况。
2. V221 的 `Flow Rate Enthalpy` 在本算例取邻接单元比焓。此处 `q_adv_w` 仅作诊断。单独按每个面做 `−Σ SV_FLUX·SV_H`，并从 150 K 积分分段线性比热到每个面温，借此核查符号、回流、焓基准及同侧壁热。勿将口面均温直接代入非线性焓函数。末态核算通过只能发布该存档的归一化比值，上界为较小入口质量流量乘两入口等压比焓差。
3. `h_eff` 的温度参考是每侧进出口质量加权静温的平均值。Nu 用该参考温度下的导热率，Re、Pr、表观 Darcy 摩阻用各侧入口物性。三维场需要可匹配的 CFF 六面体和真实单元密度。用温度与密度核对无名 VTK 数据块身份，再逐单元核对几何及流体速度、压力。沿各自流向 5%–95% 的 17 个内截面采用单元常值重构。与原生端口的偏差仅衡量重构差异。
4. 原生体积或切面独立对照需要显式的只读 Solver 会话。逐面离线统计与体积、截面读数分别归档。出现误差时保留原始记录与各自的适用范围。

### 同一稳态氮工况的多个面焓检查点

`nitrogen-window $run --output work/window.json --html work/window.html` 只接受通过 G4、未从另一工况续算且 G3 每个末窗采样都能找到对应 Case/Data 的归档。仓库提供 `examples/pche_n2_face_window.yaml`，使用中档网格，总计 500 步，每 50 步报告并设置检查点。此附加试验的末窗为 250、300、350、400、450、500 步。常规 10 步间隔的基准、三网格研究和批次不需要为此增加存档。

逐次验证哈希、过程记录、原生报告行、面静焓流、比热积分、流向、壁热、质量和分域能量。终态另经 G4 独立复开。每个检查点可报告热侧和冷侧显热比，但不能由六次离散取样推断未保存步或全程连续效能。仅存末态时使用 `port-balance`，不得复制终态伪装多个采样。

### 核对手录表与独立原生报告

在经过验证的 G4 目录上使用 `reference-check`。事先记录来源文件的 SHA-256 小写十六进制值 `$sha`，再按来源选择一条命令。`$note` 写清提取方式、工况和记录位置，避免提交机器名等敏感信息。输出文件可省略。

```powershell
python -B $cli reference-check $run --method manual-extraction --source $worksheet --sha256 $sha --description $note --output check.json
python -B $cli reference-check $run --method native-report --source $transcript --sha256 $sha --description $note
```

- 手录表是 UTF-8 JSON。`case_sha256`、`mesh_sha256` 应与目标一致，`values` 按原生量提供 `value` 和 `unit`。数据项及单位见 `scripts/fluent_cfd/post/reference_check.py` 及其引用的工程量定义。请使用独立获取的同工况读数。表格不能有重复字段，必须保留有符号的质量和热通量。
- 原生来源只接收同一工况、同一网格的另一份独立 G4 冷启动目录中的 `solve/fluent.trn` 或 `reopen/fluent.trn`。须保留完整来源和清单。双温标还要核对三个摄氏体积均温。复制本次日志、缺档、续算或进程身份重叠都不能建立独立来源。
- 查看 `comparison` 的原始单位、数值、判定方法、误差和限值。非零量相对容限 0.1%，温度绝对容限 0.01 K，近零量按输出中给出的绝对界处理。原生核对结果只说明末态工程报告的符合程度。实验测量、工况代表性及网格独立性另行验证。

### 结果签发和瞬态判定

- 常物性水铝应同时满足 G3 完整末窗与 G4 独立复开的显热条件，方可签发端口效能。变物性氮的 `wall_mismatch_status` 对应邻接单元诊断量，不单独决定 G3 通过。即便 G4 末态逐面焓流合格，也只报告该时刻的比值，整段端口效能保持未签发。解释 h、Nu 和 UA 前，核对两次驱动温差是否可分辨且方向一致。温差不明确时保留缺失原因。
- 固定步长瞬态 `compare --v2` 按同一外步编号检查每组原生读数、时钟和守恒。另比较热流体、冷流体、固体和全域的累计净输入、蓄热、参考能量。每组温度绝对容限 0.01 K，其余主要非零读数按首轮 0.5% 比较。累计能量绝对容限下限为 1e−12 J。查看 `first_failure`、`failed_steps`、`peak_error_steps` 和 `cumulative`，不能只核对终点。
- `passed_scope = native_reported_values` 限于打印值重复。`cumulative_precision_qualified` 单列四域累计量的精度资格。两次打印绝对误差界合并后，差值上界在限值内为 `pass`，下界超过限值为 `fail`，跨界为 `unresolved`。细节在 `cumulative[域][物理量]`。真实重复差异未决时不能因打印中心值相同而判为合格。
- `time-compare` 要求相同时长和嵌套的最粗时间网格。所有曲线取全体共同的外步，相邻两档的峰值与均方根差使用这两档全部共同点，无插值。查看首点对压降差平方和的贡献，防止将启动瞬间作为全程典型水平。累计量分别取各自全部原生步。此分析不证明时间步无关或统计收敛。
- 对能量检查未通过的完整瞬态档，`verify-rejection` 的 `energy_rejection` 分列逐步未决、逐步明确超限和累计检查。`report` 页保留未通过步号、区域、范围和单位。报告复验一致可能伴随原状态 `failed` 和非零退出码，应检查 `verified` 与 `accepted` 两个字段。

## 定位异常

```powershell
python -B $cli cell-audit $run
python -B $cli port-balance $run
python -B $cli energy-budget $run --output budget.json --html budget.html
python -B $cli cell-regions $run --hotspot-k 313.1500001 --low-speed-m-s 0.001 --reverse-speed-m-s 0 --output regions.json --html regions.html
```

按模式选用命令。上例阈值仅作本批水铝回归诊断，换工况需要另定。`cell-regions` 按共面邻接划分连通区。`regions` 只用于已验收且可安全读取的三维网格。低速区需要结合尺度、停留时间等再判断。末端口反向质量占比、出口回流面积占比、域内逆轴向速度体积占比各用不同分母。能量差分解用于定位余项，无法单靠相加一致确定导热机理。瞬态需要计入蓄热。

`review-context $run --output context.json` 导出有限的只读证据。建议草案只接受 `schema` 为 `fluent-auto-cfd/review-draft-v1`、原 `context_sha256` 和 `selections`。每个选择只含 `rule_id`、`evidence_ids`，完整保留必选项及其所有引用。用 `review-check $run --draft draft.json` 重验。不得将模型输出当作求解指令或直接改写本地结论。

## 离线切面与温度均匀性

```powershell
python -B $cli cell-map $run --axis z --fractions 0.2 0.5 0.8 --output work/map
python -B $cli verify-cell-map $run --report work/map
python -B $cli port-temperature $run --output work/temperature.json --html work/temperature.html
```

使用已有输出父目录，所有目标必须为新路径。切面沿 x、y 或 z 的域范围，分数严格递增并在 0 与 1 之间，最多 12 个。原始单元切片可检查场量、区域、位置与单元 ID。复查时可用外部保存的 `--map-sha256` 绑定清单。V221 支持范围内的三域六面体和多面体归档使用隔离读取器，遇到不支持的拓扑即停止。

`port-temperature` 支持可重放的稳态水铝和已通过 G4 的变物性氮归档，逐面计算真实多边形面积。面积平均温度、绝对流量均温、单向流量均温不能互换。Fluent Standard Deviation 在本回归中对应每面权重相等的总体标准差。面积加权总体标准差按真实面积计算。UI 用绝对温度归一化的面积平均绝对偏差计算，高 UI 仍可能伴随有意义的温差。恒温面的非零标准差需同时检查原始最小和最大温度、均值及二阶矩舍入，保留所有超差项。

## 启动只读 Solver 对照

```powershell
python -B $cli sections $run --fractions 0.2 0.4 0.6 0.8 --output $sections
python -B $cli cell-reference $run --output $cells
python -B $cli cell-map $run --axis z --fractions 0.2 0.5 0.8 --native --output work/checked-map
python -B $cli port-temperature-reference $run --output work/native-ports
```

需原生授权和可用的独立 Solver 会话。使用归档副本，只读入并报告，不迭代。截面需要支持的网格和严格递增的内部位置。单元对照按三域体积、静温极值及体积均温、两流体表压极值和最大速度逐项比较。对照通过不会改变原始求解结论。

之后用 `verify-sections $run --comparison $sections`、`verify-cell-reference $run --comparison $cells` 离线重算。原生切面通过 `verify-cell-map` 重放。原生口面通过 `verify-port-temperature $run --comparison work/native-ports` 重放。用 `port-temperature $run --comparison work/native-ports --output work/checked.json --html work/checked.html` 生成含对照行号、误差和容限的报告。`passed` 表示这组原生读数的符合性，`source_status` 和 `verdict_changed` 保留原判。超差时命令退出码非零，已经生成的差异记录仍可检查。

## 三网格交付

仅对已具备同源可比性证明的三组验收结果，用 `gci-export --triad $triad --fine $fine --medium $medium --coarse $coarse --output $newDir`。网格身份、共同工况和原始求解证据缺一不可。该命令只交付数据，GCI 计算和网格无关性结论属外部验收。

导出后将 `observations_sha256` 保存在交付目录之外。离线验证需要这份独立哈希和原始三档运行。

```powershell
python -B $cli verify-gci --triad $triad --fine $fine --medium $medium --coarse $coarse --handoff $newDir --observations-sha256 $sha
```

该命令重新绑定三档网格和工况，逐一核对 `observations.json` 和三份原始求解凭证。重签、更换任何一档、混入未通过的 G4 均应失败。传递显热指标还要求每一档通过 G3 末窗与 G4 显热复核。独立分析程序负责三网格的可比性和 GCI 计算。当前 PCHE 交付采用 `pche-uniform-triad/v1`，所有方向和近壁首层随网格同步缩放。旧版 AM-09 的首层固定契约只用于满足该契约的网格。随仓库提供的 `tools/pche_gci.py` 计算原三档的条件 GCI，`tools/pche_refinement.py` 以补细实算检验封存外推，并计算中、细、补细三档的条件 GCI。两组三点使用了两个共同网格，需分别报告。以上工具均在求解后独立运行。
