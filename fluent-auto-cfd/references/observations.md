# 离线查询与排错

以下命令均不启动 Fluent、不加载 UDF、不写入输入文件。在工作区使用 PowerShell。将 `$cli` 指向此 Skill 内的 `scripts/auto_cfd.py`，将 `$py` 指向本次使用的 Python 解释器。如果用独立 Windows 控制台版，用 `& $exe case ...` 代替 `& $py -B $cli case ...`。输出选择全新目录，远离输入和归档。

绘图、成组文件、统一报告目录与复核参数见[离线出图与数据复核](field-visualization.md)。已有数值表可直接用 `case plot <表> --list-columns`。有 Case/Data 区分面区 `case probe` 与体单元 `case slice` 的字段列表。

## 只有日志

Python 3.12 自带标准库即可读日志和导出 CSV。需要 `--plots` 时先准备 `requirements-case.txt`。已有 CFF 的 `case probe` 只需 NumPy 和 h5py。可先分别用 `check_env.py log` 和 `check_env.py probe` 查看所需依赖。

```powershell
& $py -B $cli case log $trn
& $py -B $cli case log $trn --tail-mib 8
& $py -B $cli case log $trn --full --output $newLogFolder --plots
```

默认只看最后 4 MiB。按读取开始时的文件长度取快照，文件继续追加时可重复查询。移除窗口开头的截断行和末尾未换行的记录，单行超过 65536 字符时跳过并计数。带 BOM 时按 UTF-8 或 UTF-16 读取。没有 BOM 时用 UTF-8 尝试解码，`scope.encoding_is_assumed` 为真。`replacement_characters` 统计解码后出现的替代字符，也包括原文已有的替代字符。遇到本地代码页时只按英文标志识别，不能由 `encoding` 断定原始编码。查看 `scope` 确认范围、跳过情况和是否有新增字节。

- `log.json` 给出已打印的残差行、时钟、最近窗口和异常类别。缺少列头时不会按固定列序猜测残差。遇到不同方程列或迭代编号重置时，重新分段。
- `residuals.csv` 按段、打印迭代号、方程和残差列出读到的值。重复标题旁相同的重复行只记一次。相邻打印行可能有跳号，日志行数不能代替真实推进次数。加 `--plots` 只画最近一个可识别窗口，最多 1500 行。要获取整个历史请看 CSV。
- `steps.csv` 记录 Fluent 打印的时间步和流动时间。只有相邻、步号连贯、时钟递增时才计算观察步长。单条记录无法区分本次与此前已推进的时间。
- `reverse_flow_messages` 的最大面数来自单条警告。一个面可能在多次迭代中重复报警。警告不能给出回流质量、持续时间或面积。用实际 Data 复核。
- `convergence.last_residual_check_echo` 只记录最后一条明确的 `check-convergence?` 命令回显。全部回答 `no` 时 `all_no` 为真，格式不明或未提供回答时为未知。核对原文中有无命令失败、后继修改以及实际监控收敛开关。`last_native_message` 是求解器打印过的最后一条收敛提示，瞬态时可能仅对应某一时间步。`findings` 为空不代表收敛。
- 对有 `FAC_REPORT_BEGIN`、`FAC_STEP` 的原生报告，另核对监控量趋势、守恒及覆盖时间。没有这些标志时使用当前项目中可核验的实际报告。
- 对受管任务，另用 `case status` 和 `case diagnose` 查看进程、资源及失败记录。日志扫描不替代求解器退出回执或完整归档核验。

## 只有 Case 或已有 Case/Data

```powershell
& $py -B $cli case probe --case $cas
$pair = @('--case', $cas, '--data', $dat)
& $py -B $cli case probe @pair --list-fields
& $py -B $cli case inspect @pair
```

`case probe` 默认使用 `metadata_only`。先核对格式、版本、模式、可用的重启时钟和必要的单元编号覆盖。它不会遍历整份网格、计算完整文件摘要或证明几何一致。仅列字段时按区域和数组索引范围判断覆盖，读取数值时才检查对应的面值与邻接。若文件正在分段写入，改用最近一对已完成的文件。

正式核对用 `case inspect`。给 `probe` 传 `--strict`、任一预期摘要或 `--output` 时也会完整检查输入身份。已有可信摘要时直接用 `--sha256` 与 `--data-sha256` 锁定文件。旧式 Case 的几何指纹需在受管原生转换后建立。受限制的 `case.blocked` 表示原生续算有问题，仍可独立判断哪些离线读数可用。文件改名、受保护求解、自动调时和相变机理见[已有 Case 手册](existing-case.md)。

## 指定面、物理量与相域

`face_fields.zones[].fields[相域][数据源]` 列出可用字段。先按名称与编号确认观察位置，再从当前文件列出的字段中选取。下列 `$zone`、`$phase`、`$variable` 均取自本次查询，示例中的压力和质量流率仅在相应字段存在时使用。

```powershell
& $py -B $cli case probe @pair --zone $zone --list-fields
& $py -B $cli case probe @pair --zone $zone --field pressure --field mass_flow
& $py -B $cli case probe @pair --zone $zone --phase $phase --source c0 --field $variable
& $py -B $cli case probe @pair --zone $zone --field $variable --output $newFolder --face-csv
& $py -B $cli case probe @pair --zone $zone --field temperature --field mass_flow --output $newWideFolder --face-wide
```

同一组数据源和相域可以重复传 `--zone` 与 `--field`。多面查询共用一对打开的文件和索引，同一面区的多个字段共享几何读取。只查感兴趣的面时，`--zone` 与 `--list-fields` 可一起使用。选取差异很大的区域时请分别指定可用量，缺项不会填零。未指明相域时读取 `phase-1`，它在多相算例中通常为主混合场。仅在机制识别明确时，按返回的 `phase_aliases` 使用液汽相别名。相分率和质量含汽率是不同的量。

| 返回项 | 解释 |
|---|---|
| `native` | 文件中保存的原生面值，按覆盖范围取值 |
| `c0`、`c1` | 相邻单元值直接投影。只有实际存在第二侧邻元才能选 C1。壁面影子区不等同于 C1 |
| `stats.area_weighted_mean` | 三维所选标量的面积加权平均，单位同字段 |
| `stats.length_weighted_mean` | 二维沿边长度加权平均。对称轴剖面未换算成旋转体面积 |
| `stats.mass_weighted_mean` | 同相质量流率绝对值加权。双向流另查正、反方向各自均值。权重不足时返回空值 |
| `flow.positive`、`flow.negative`、`flow.net` | 按 `flow.direction` 判定。外边界以向域内为正，向域外为负，两者相加为净流入。内部面只保留文件方向 |
| `stats.sum` | 单面已积分流率的和。面密度类场量不能据此直接当作总量 |

二维平面流率请按实际单位解释。轴对称或尺度无法确认时不推算流率。遇到回流时分别报告向内量、向外量和净量，优先用质量与面积判断影响，面数只作补充。原始 `SV_FLUX` 的外边界符号、原生报告符号与各命令的正向约定需统一后再比较。对于符合条件的三维 VOF/Lee，`case phase-audit` 的 `net_outward_kg_s` 为净流出，正向与这里的净流入相反。

选取面和字段并给出 `--output` 时会写入 `probe.json` 和 `face-summary.csv`。后者每个面区、相域、数据源和字段组合一行，包含物理量、单位、加权均值与流量方向。无值时留空。仅需汇总可省略逐面选项。

- `--face-wide` 为每个面写一行，多个量并列，适合在电子表格中直接筛选和画图。字段单位查汇总表。一个命令内相域与数据源相同。
- `--face-csv` 每行一个面的一项值，用 `sample` 关联汇总表或 `probe.json` 中的 `samples[].sample`。需要拼接时以面区、相域、数据源和 `face_id` 对齐，不按行序猜测。
- 二选一，均写入 `face-values.csv`，分批输出原始面号、C0/C1、几何中心、面积或长度和所选值。CSV 使用带 BOM 的 UTF-8，Python 读取时用 `encoding="utf-8-sig"`。原始区域名保留在 JSON 中，CSV 对可能触发表格公式的名称加前导单引号。

## 导出监测表

有 `case-manifest.json` 的归档可以导出一个无需宏的静态 Excel 工作簿。先用 `case verify` 查状态。若想在**求解期间**跟踪进度，请用 `case status` 和 `case log`，待保存后再导表。若只有独立文件对，可用下节的面区历史。

```powershell
& $py -B $cli case workbook $run --every 5 --output $newTables
& $py -B $cli case workbook $run --every 5 --verify $newTables
```

- 打开 `monitors.xlsx`。首张表列出归档状态、复核原因、全程超限点数和最大目标比。监测、面区和残差各自按行排列。按面区名称筛选可读出对应的流量、面积加权静压与质量加权静温。字段随模型和已记录的量变化，缺测值留空。多进出口时不代选压差。完整内迭代历史见 `case report` 的 `residuals.csv`。
- 默认 `--every 1` 保留全部监测记录。以本次起始步号或迭代号为基准，每隔 N 个实际物理步或稳态迭代取达到该位置的首个实测点。稳态打印稀疏时可能跨过多个位置，同一条只输出一次。始终包含末条。步长自适应时，等步数采样的时间间隔可变。计算阶段的 `case solve --every` 是求解器报告频率，瞬态固定逐步记录。
- 复算时用同一版工作流和相同的间隔。可信的 `--workbook-sha256` 对应 `workbook.json`。该文件内的 `xlsx_sha256` 对应工作簿本身。请另存编辑副本，保留原件供逐字节核对。

- 瞬态可用 `--every-seconds 0.001` 代替 `--every N`，从重启时刻起按间隔选到达各目标的首个实测点，保留末点。时间或步数采样都不会新增求解和保存点。
- `--statistics` 增加统计工作表。`--stats-window-s 起点 终点` 只限制统计，秒数取物理时钟。统计基于抽样前记录，同一文件中保留全程超标信息。缺测区间不参与积分。复核传回相同选择项。
- 同时需要报告、工作簿和保存面历史时用 `case review`，可指定相同的间隔与统计。`case review <归档> --verify <导出目录>` 读取原选项，无需手填。

## 画指定面区的历史曲线

```powershell
# 先从 probe 选择同一相域和数据源都有的面、字段
& $py -B $cli case history $run --zone $zone --field $field --output $newTrend
& $py -B $cli case history $run --zone $zone --field $field --verify $newTrend
# 或按真实先后顺序给出至少两对已停止写入的 CFF 文件
& $py -B $cli case history --pair $case1 $data1 --pair $case2 $data2 --zone $zone --field temperature --metric mass --output $otherTrend
```

打开 `index.html` 查看趋势和最近观测，`history.csv` 保存全部数值、方向和加权方式，`history.json` 记录源文件和选择条件。可重复给出 `--zone` 或 `--field`。所有组合须可用。单独选择 `--phase` 和 `--source native|c0|c1`。默认 `--metric auto` 对单面已积分流率求和，对其余量按几何面积或长度加权。可选 `surface`、`min`、`max`、`sum` 或 `mass`。后者使用同相质量流量绝对值加权。用 `positive-mass` 或 `negative-mass` 分开看进出流。外边界正向为流入。无有效权重时留空并断开曲线。

归档经重放后取初场和每个已保存段的末场。`--saved-only` 省略初场。不会把回退段、失败重试或零步复开当作新时刻。独立文件对需要兼容的几何、边界、物理模型、区域和时钟。即使均可读取，也需自行确认属于同一连续算例。瞬态横坐标为实际流动时间。仅连续两步的差值可作为观测步长，跳步时只给区间。稳态只按迭代号画图。

两个命令均接受 `--output` 新目录或 `--verify` 已生成目录。验证时保留同一组输入和参数，可附可信的 `--manifest-sha256` 固定源归档。趋势结果另用 `--history-sha256` 固定 `history.json`。没有可信摘要时只验证自洽。`--strict` 使原归档需复核或趋势有缺测时返回非零退出码，仍保留导出内容。

## 比较两段瞬态结果

仅适用于通过 `case verify` 重放的两份已有 Case 归档。网格配置流程另用[配置式时间对照](analysis.md)。

```powershell
& $py -B $cli case step-compare $first $second --output $newComparison
& $py -B $cli case step-compare $first $second --verify (Join-Path $newComparison 'step-comparison.json')
```

可信摘要通过 `--first-sha256` 和 `--second-sha256` 传入，对应各自的 `case-manifest.json`。先看 `comparable`、`review_required`、`compatibility.reasons` 和 `compatibility.confounders`，再看指标。对照按实际接受的步长序列和物理时刻计算，失败回退段不加入时间历史。当前要求相同源文件身份、初始条件、网格、边界、物理设置及一致的终点。只有别名相同或只看到了相同步数均不足以成立。

- `incompatible` 时核对两份归档的共同起点和终点，不输出跨时刻场误差。
- `reproduction` 表示两条实际步长序列相同。相同文件自比只检查工具复现能力。
- `time_step_sensitivity` 表示已检查的设置中只有步长变化。两档结果无法证明时间步独立。
- `mixed_sensitivity` 表示步长及其他数值条件同时变化，可能包含重启时机或并行配置的差异。

`fields.weight` 指明权重。差量按第二份减第一份计算。查看温度、静压和其他适用物理量的均方根差、最大差及其单元号。多相工况另查最差储量时窗，避免只看全程相抵后的偏差。`verified=true` 仅说明保存的对照可以重算，不能消除来源中的待复核状态。
