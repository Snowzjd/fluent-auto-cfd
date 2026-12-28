# 离线出图与数据复核

只读已停止写入的文件，无需启动 Fluent。网格驱动的 `run-manifest.json` 另见[配置式后处理](analysis.md)。先根据要回答的问题选一条路径，每次输出到归档之外的新目录。

| 想看什么 | 输入 | 命令 |
|---|---|---|
| 已有监测量、试验表、残差文件 | 有列名的数值表，或原始日志 | `case plot` 或 `case log --full --plots` |
| 壁面、出口或内部面区的局部值和分布 | 同一保存点的 CFF Case/Data | `case probe --list-fields` 后用 `case faces` |
| 温度、压力、相分数等截面，速度流线，指定位置剖线 | 同上，单元场 | `case slice --list-fields` 后用 `case slice` |
| 各单元区的极值、加权分布和沿轴分组 | 单个 CFF 文件对 | `case cells` |
| 两个已保存的场有哪些变化 | 同一模型的两对 CFF 文件 | `case slice` 或 `case cells` 加 `--reference` |
| 多个保存点的面区趋势，或固定截面同色标播放 | 保存序列或受管归档 | `case history` 或 `case frames` |
| 整体结果、残差、守恒、监测量 Excel | 含 `case-manifest.json` 的归档 | `case review` |

以下 PowerShell 示例假设从完整项目根目录执行，替换路径和各选择项。用便携命令行时将 `& $py -B $cli` 换成 `& .\AutoCFD\AutoCFD.exe`。

```powershell
$py = 'python'
$cli = '.\fluent-auto-cfd\scripts\auto_cfd.py'
$r = 'D:\CFD'
$pair = @('--case', "$r\model.cas.h5", '--data', "$r\model.dat.h5")
$run = "$r\run01"
```

## 原始表格

```powershell
$table = "$r\monitors.csv"
& $py -B $cli case plot $table --list-columns
$pick = @('--x','time_s','--time-s','--y','net_mass_kg_s','--title','净质量流率','--y-label','质量流率 [kg/s]')
& $py -B $cli case plot $table @pick --viewer --format svg --output "$r\chart01"
```

支持 UTF-8、带 BOM 的 UTF-16，或指定 `--encoding gb18030`、`cp1252`。CSV、TSV、分号表、空白分列及带 `("Time Step" "monitor" "flow-time")` 一类列名的单表报表均按表头读取。可指定 `--delimiter comma|tab|semicolon|space`。每行一条记录，点号小数。忽略空行与行首 `#` 注释。列名须唯一。无列名、多个数据块、二进制或只有坐标点的 XY 文件需先整理。

- 同一时刻多行时，用 `--where zone outlet --where field temperature` 等条件精确选一条，或用 `--group-by zone` 按面区分组。可重复分组列选项，如 `--group-by zone --group-by phase`。每个纵轴分别对比各组，同一图中要使用同一物理量和单位。分组列不与筛选列、坐标列重叠。保留原表中的空值和行号。每组横坐标必须严格递增，时钟回退时先区分重启段。一次最多 256 个分组。
- 每组各用自己的横坐标和采样间隔。比较末值时核对对应时刻。未指定统计窗口时，各组按自身的起止点计算覆盖率。指定 `--stats-window-s` 后统一窗口，部分组无点会提示复核，不会填补。
- 每个 `--y` 默认独立成图。同单位可加 `--combine` 共用纵轴。`--log-y` 适用于非负量，零值与正数分开标记。空值、NaN 等保留断点。`--strict` 遇缺测返回非零。`--title`、`--x-label`、`--y-label` 仅改标注，单位沿用输入。系统需具备对应字体，过长或缺字体的列名可在 HTML 中按序号查全名。
- `--time-s` 表明 X 是物理秒数。默认按数值坐标计算样本统计。`observations.csv` 保留所选数据与原表行号。导出复算通过仅代表能从同一张表再现。

交互曲线用 `--viewer`。打开 `index.html` 里的链接，拖选横轴区间放大，单击锁定位置。点击区间最小或最大值可跳到相应观测点。不同组显示各自最近的横坐标、数值与原始行号。极值按所选区间内的完整样本计算，缩放不会改写导出的统计表。可切换到指定统计窗口，或双击恢复全段。交互页含所选原始数据，按工程资料保管。页面数值数组超过 96 MiB 时，先筛选记录、减少变量或去掉 `--viewer`。

## 面区图和局部回流

```powershell
& $py -B $cli case probe @pair --list-fields
& $py -B $cli case faces @pair --zone outlet --field mass_flux --viewer --distribution --csv --output "$r\face01"
```

按 `face_fields` 列表选择真实面区、相、字段及来源。`--zone` 和 `--field` 可重复。默认取保存的面值。`--source c0` 或 `c1` 是相邻单元值，不能冒充壁温或实际面值。外边界正号指流入，内部面按文件方向。质量通量与单面质量流率有不同单位。按正负流量及面积分别检查局部回流，净流量或警告次数不能代替逐面复核。

打开 `index.html`。三维平面用最稳定的一对轴投影原生多边形，二维显示边段。曲壁用三个正交视图显示面心，不填补遮挡。`--viewer` 可旋转、缩放和按面号定位，读取中心坐标、面值、相邻单元号。`--distribution` 给出累积分布。`face-summary.csv` 的 P05、P50、P95 是累计面积或二维边长达到对应比例时的首个观测值。二维未乘轴对称旋转面积。`--csv` 另写各区逐面明细。

## 截面、流线和剖线

```powershell
& $py -B $cli case slice @pair --list-fields
$cut = @('--field','temperature','--axis','y','--fraction','0.503','--profile-at','x=auto')
& $py -B $cli case slice @pair @cut --overlay --viewer --csv --format pdf --output "$r\cut01"
```

- 用单元场列表选择真实字段。需要限定材料或流体时，明确指定一个或多个 `--zone` 单元区。二维直接绘制原网格，去掉平面位置和法向。三维使用全网格轴向跨度的内部比例 `--fraction`，或指定 `--axis` 后以米给出 `--position-m`。同类参数可重复。若截面恰与网格面重合，按提示选择邻近位置并记录实际坐标。
- `--streamlines` 另画速度与流线。`--overlay` 在标量图上叠加面内速度投影。流线只反映当前快照，不能用来判断粒子跨时刻的运动轨迹。相分数来自哪一相、速度来自哪一相需要分别核实。例如仅当目录确有对应域时，才选 `--phase vapor --field vof --overlay --velocity-phase mixture`。无相应速度时保留纯标量，不得擅自替换来源。
- `--profile-at x=auto` 固定平面内 X 坐标，沿另一轴绘制。可重复指定 `--profile-at z=0.0003` 等实际坐标。自动位置查 `profile-summary.csv`。按原生多边形相交区间做长度加权，`profile-values.csv` 给出区间和单元号。缺测、材料空隙不跨接。截面统计为真实截面积加权，详见 `section-summary.csv`。`--csv` 另写 `section-values.csv`。只取数据用 `--no-plots`。

### 交互查看

`--viewer` 为每个截面另写一个本地网页。从 `index.html` 选择“交互查看截面”。点击截面或按原始单元编号定位，读取所在片的形心、面积和各字段。若同一单元产生多个截面片，重复定位即可轮换。灰色表示未保存或不适用，切换变量时保留选中单元。滚轮缩放，拖动平移，长窄模型的显示拉伸倍数标在图上。核对几何时选“等比例”。静态报告保留流线和剖线。

浏览器只调整显示范围，不改变统计值。单个页面的原始数值数组上限为 128 MiB。超过时减少所选单元区、字段或去掉 `--viewer`。页面内含所选坐标和场值，按工程数据保管。

## 整个单元区

```powershell
& $py -B $cli case cells @pair --list-fields
& $py -B $cli case cells @pair --field temperature --field speed --axis x --bins 32 --output "$r\zone01"
& $py -B $cli case cells @pair --field temperature --bounds 290 350 --exceptions --output "$r\screen01"
```

- 用 `--zone` 限定单元区。三维使用原单元体积，二维使用平面面积，轴对称算例也不换算旋转体积。`cell-summary.csv` 列出极值及单元位置、加权均值、标准差、均方根和累计权重分位值。VOF 另给出相分数乘几何权重的总和，三维为相体积，二维为相占平面面积。
- `--axis` 可重复。`cell-profiles.csv` 按全网格轴向范围等宽分组，每个单元按形心位置计入一组，内部界点归右侧。空段留空。此处反映有限宽度区间内的加权分布，要在精确截面上统计请用 `slice`。
- `--bounds` 只筛查一个量，示例的 290 至 350 K 请按工程要求替换。`cell-bands.csv` 分别列出低于区间、区间内和高于区间的单元数及几何权重。达到上下限计入区间。`--exceptions` 仅写越界明细。需要所有单元时改用 `--csv`。只要表格可加 `--no-plots`。

例如需要在同一张图里比较各区的轴向温度分布，接续上面的 `zone01` 执行下行。横坐标为分组中点，先筛选同一方向与字段。

```powershell
& $py -B $cli case plot "$r\zone01\cell-profiles.csv" --where axis x --where quantity temperature --group-by zone --x mid_m --y weighted_mean --x-label 'X [m]' --y-label '体积加权温度 [K]' --output "$r\compare01"
```

## 同一模型的两个场

```powershell
$prior = @('--reference', "$r\earlier.cas.h5", "$r\earlier.dat.h5")
& $py -B $cli case slice @pair @prior --field temperature --viewer --csv --output "$r\delta-cut"
& $py -B $cli case cells @pair @prior --field temperature --axis x --output "$r\delta-zone"
```

`@pair` 指当前输入，`@prior` 指参考输入。双方核对网格、边界、物理设定、区域、版本、模式和相域覆盖，按相同原始单元编号计算 **当前减参考**。不对不同网格做插值。可附加 `--reference-sha256` 后跟参考 Case 和 Data 的两个可信摘要。两时钟都列在报告里，文件先后由用户指定。跨时刻的变化不能单独证明收敛、守恒或步长独立。

- 在交互页选择“左右对照”，拖动分界查看同色标的参考场和当前场。变化量默认采用以零为中心的对称色标，完全一致时标为均匀零场。静态图、剖线及统计以差值为准。若用 `--overlay`，流线取当前速度。需要比较速度大小时用 `--field speed`。
- `--range` 指定单个截面变化量的色标，`--bounds` 指定整场变化量的筛查区间。`--csv` 同时保存当前值、参考值和差。检查带符号均值之外，也看平均绝对变化、均方根和最大绝对变化，避免正负抵消。原始传质字段保留文件存储值，模型单位、符号与相间方向需另行核实。

## 保存序列与时间统计

```powershell
& $py -B $cli case catalog "$r\saves" --data-pattern 'run*.dat.h5' --strict
$series = @('--series-dir', "$r\saves", '--data-pattern', 'run*.dat.h5')
& $py -B $cli case history @series --zone outlet --field temperature --source c0 --metric mass --plots --statistics --output "$r\hist01"
& $py -B $cli case frames @series --field temperature --axis y --every 2 --statistics --output "$r\frames01"
```

`catalog` 只读指定目录的文件头和时钟，按保存时刻或迭代号排序，不能证明完整几何一致。归档可将 `@series` 换成 `$run`。手工排列文件时用多组 `--pair Case文件 Data文件`。先确认各对属于同一连续求解，至少两帧。提取时核对模型、网格、边界和单调时钟。受管归档只取合格保存点，`--saved-only` 跳过初场。

- `history` 绘制面区量，`--metric surface` 按面积或长度，`mass` 按质量流率绝对值，`positive-mass`、`negative-mass` 分向加权。还可选 `sum`、`min`、`max`。`auto` 对已积分量求和，其余按面度量加权。
- `frames` 固定一个场和截面，多帧共用几何和色标。`--every N` 指保存帧间隔，保留首尾。可用 `--streamlines` 叠加流线，`--range LOW HIGH` 固定上下限或 `--data-range` 用实测范围。打开 `index.html` 逐帧滑动或播放，读实际时间戳，播放速度不代表物理时间。未保存时刻不补帧。
- `--statistics` 统计所有参与的观测。瞬态可改用 `--stats-window-s 起点 终点`，仅统计闭区间内的实测点，保留完整图表。面区曲线用全部保存点，帧图用选中的帧，工作簿用抽样前的监测记录。时间平均为相邻有效点梯形积分除以有效时长。脉动均方根按区间内线性变化积分。缺测断开，窗口端点不外推。结合最长区间、覆盖率、有效点数判断分辨率。稳态只报样本统计。

### 局部流向随保存点的变化

```powershell
& $py -B $cli case history @series --zone outlet --field mass_flow --track-faces --plots --statistics --output "$r\direction01"
```

按实际面名和相域替换。`--directions` 利用同次读取的原生面质量流量，单独输出 `flow-directions.csv`。多个字段不会重复计算同一面区的方向。即使所选标量来自 C0 或 C1 邻元，分向流量也只来自同相保存的 `SV_FLUX`。若初场没有保存流量，受管归档可用 `--saved-only` 仅查保存点。缺少所选相的原始面流量时不能用速度或其他相代替。

| 表中字段 | 含义 |
|---|---|
| `positive_rate`、`negative_rate_abs` | 两个方向的流量**大小**。外边界分别为流入与流出，内部面沿文件方向。三维用 kg/s，二维用每单位深度 kg/(m s) |
| `net_signed_rate`、`gross_rate` | 有符号净流量与两向绝对值之和。`net_near_zero` 仅用于区分数值平衡，容差见 `mass_tolerance` |
| `positive_measure_fraction` 等 | 正、负及零流量面的面积比例，二维按边长。按实际符号计数，极小数值也参与 |
| `positive_gross_fraction` 等 | 各向流量大小占双向总量的比例。无流动时留空 |

`--track-faces` 包含上述汇总，再对同一原始面号统计全部保存点的正负次数、零值、相邻异号次数与最小最大流量，输出 `flow-001-faces.csv` 等。加 `--plots` 可画分向曲线和逐面频率图。曲面投影可能重叠，以表内面号为准。跟踪只保留每个面的累计量和初始几何，超过 192 MiB 的跟踪数组预算时减少所选面区、关闭绘图或改用 `--directions`。

统计窗口控制分向汇总，不截断图或逐面跟踪。瞬态相邻观测的梯形积分只估计观测跨度内的输运量，须同时报告保存点间隔。不把出现次数换算成回流持续时间。零值中断相邻异号计数。请按面区功能判断方向，只有预期流出的外边界才将局部流入解释为回流。

## 归档、格式与核验

```powershell
& $py -B $cli case review $run --every 5 --statistics --full-workbook --format pdf --output "$r\review01"
& $py -B $cli case review $run --verify "$r\review01" --regenerate-plots
```

`review` 只重放一次。`--full-workbook` 将检查点、求解参数、场值范围以及本次已有的传质、端口、面区历史、逐面方向等表加入同一工作簿。监测采样间隔不裁剪这些扩展表。扩展簿用 `case review --verify` 连同报告和来源核对。首页链接 `report/index.html`、`workbook/monitors.xlsx`。追加 `--zone` 和 `--field` 可同时生成保存点历史，支持 `--directions` 和 `--track-faces`。用 `--every-seconds` 代替 `--every` 可按实际流动时间抽取监测表。更多见[离线查询与排错](observations.md)。

默认 PNG 160 dpi，按需加 `--dpi 300 --format svg --format pdf`。`history`、`report`、`log` 加 `--plots` 才输出独立图片。分辨率范围 96 至 600，过大画布应降低 DPI。大网格矢量文件中密集填色层可栅格化，保留矢量标注。先以默认设置核对范围、相域和单位，再导出高精度版本。

保留原件及另行记录的可信摘要。`plot`、`faces`、`slice`、`cells`、`history`、`frames` 使用同一输入和选择项，将 `--output` 改成 `--verify` 指向导出目录，分别可加 `--plot-sha256`、`--faces-sha256`、`--slice-sha256`、`--cells-sha256`、`--history-sha256`、`--frames-sha256`。`review` 复核自动读取原选项，可加 `--review-sha256` 和归档 `--manifest-sha256`。重新绘制逐字节对照需相同绘图环境和字体。无可信摘要时检验自洽。保留 `review_required` 与原始警告，文件可复现不代表物理结果已通过验收。
