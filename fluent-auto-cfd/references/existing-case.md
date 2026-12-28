# 使用已有 Fluent Case 计算

这条路径适用于用户已有几何、网格、材料和边界的算例。命令行由 Python 直接执行，支持用户或外部程序调用。运行时无需 AI、联网服务、桌面程序或 PyFluent。只读检查、生成计划、实际求解、重放核对和绘图分开执行。

如果交付物只有网格和工况定义，请使用[网格配置路径](execution.md)。两个入口的证据和验收标准分别管理。现有算例的 `completed` 只表示完成了求解计划和独立复开，不能作为原 CHT 流程的 G3、G4 或工程验收凭据。

只要离线分析，可从[查询与排错](observations.md)或[出图与数据复核](field-visualization.md)选择最小操作。无需预检求解器。

## 在另一台机器准备环境

推荐 Windows x64、64 位 Python 3.12。在独立工作区打开 PowerShell。把 `$root` 设为源码仓库根目录或安装后的 Skill 目录。已有合适的 Python 环境时，直接将 `$py` 指向该环境的解释器。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
$root = 'D:\CFD\fluent-auto-cfd'
$skill = if (Test-Path -LiteralPath "$root\SKILL.md") { $root } else { "$root\fluent-auto-cfd" }
$cli = "$skill\scripts\auto_cfd.py"
& $py -m pip install -r "$root\requirements-case.txt"
& $py -B "$skill\scripts\check_env.py" case
& $py -B $cli case --help
& $py -B $cli discover
```

无网环境可预先在相同架构、Python 版本的机器上准备依赖轮包，安装时用 `--no-index --find-links <轮包目录>`。命令行工程不含 Fluent、许可或专有工质数据。真实计算需本机已装兼容 Fluent 和相应求解授权。离线读 CFF 和绘图不启动 Solver。

- `discover` 从 `AWP_ROOTxxx`、标准安装目录及 PATH 枚举启动器，用 Windows 文件版本确认。`--version auto` 默认选择与 Case 一致的版本。找不到或存在多套同版时，给 `case preflight`、`case solve` 或 `case resume` 传 `--fluent-exe` 和本机 `fluent.exe` 完整路径。无须改变系统 PATH。
- 原生测试覆盖 V221 Build 10213。其他版本、其他构建和跨版本读取要求显式 `--experimental`。可以用 `--version V231 --experimental` 试验指定的较新版本。禁止用更旧的 Solver 读取较新的 Case。新版本的 CFF 字段、TUI 提示或日志可能发生变化，预检通过仍可能在求解或核对阶段停止。先用可复现的小样比对，再用于正式项目。详见[验证记录](existing-case-validation.md)。
- `--cores 2` 指定并行核数，默认 1。`--cores auto` 优先按物理核心数推荐，缺少物理核心信息时使用逻辑处理器计数。能读取进程 CPU 亲和性时同时受其限制，再预留一个，至少选一核。预检的 `host` 列出主机检测结果、推荐值和实际请求。`case resume` 也可以用 `--cores auto` 重新选择。核数还受并行授权、作业分区、内存和 UDF 编译环境影响。程序按 Case 维度选择 `2ddp` 或 `3ddp`，统一使用双精度。
- 每个本地会话启动前复查可用物理内存、提交余量和工作盘空间，现有保护下限分别为 6、6、12 GiB。`case preflight` 提供不含和包含重算的检查点空间估计，CFF 压缩率、UDF 及日志会使实占变化。建议将输出放到空间充足、可写的本地目录。受管命令行作业串行运行，检测到其他 Fluent 会话时保留原会话并阻止新启动。

## 确认原始文件

在当前目录下放置可信的 `.cas.h5`、`.dat.h5` 或旧式 `.cas`、`.dat`。可以使用相对路径、包含空格的路径或其他盘符下的完整路径。以下名称仅为示例，分支未附私有算例。旧式输入应为能识别原生头记录的配套文件，请勿把压缩包直接改名。

```powershell
$cas = '.\inputs\model.cas.h5'
$dat = '.\inputs\model.dat.h5'
$casId = (Get-FileHash -LiteralPath $cas -Algorithm SHA256).Hash
$datId = (Get-FileHash -LiteralPath $dat -Algorithm SHA256).Hash
$files = @('--case', $cas, '--data', $dat, '--sha256', $casId, '--data-sha256', $datId)
& $py -B $cli case inspect @files --fields
```

`inspect` 显示版本、维度、单元数、区域、模型、原有时间步、松弛因子、启动限制及文件指纹。先看 `case.blocked`，再看 `restart` 中的物理时间、步号和迭代数。只有 CFF Case/Data 对支持 `--fields`，该选项读取真实单元范围及可用的分相统计。旧式输入在首次由 Fluent 只读载入并写出 CFF 基线后才建立几何指纹。给出 Data 时，工作流禁止重复初始化。

若配套文件曾改名，Data 内部的 Case 引用可能与当前名称不符。先对照原始归档、工况、网格与时间记录。只有确认同源后才附加 `--allow-renamed-pair`。它只确认名称差异，仍检查文件格式、记录、原生时钟和字段覆盖范围。没有原始可信指纹时，现场计算的哈希只用于检测此后是否发生变化。

只有 Case 时改用下列文件参数。

```powershell
$files = @('--case', $cas, '--sha256', $casId)
& $py -B $cli case inspect @files
```

单相 Case 默认使用混合初始化。已有合适初值时可显式使用 `--initialize standard`。多相流动沸腾优先选择配套 Data，只有经过确认的原始初值和挂接才适用 `--initialize standard`。有初始化 UDF 时请检查其行为。

### 模型保护与受支持范围

1. 将文件以固定内部名称复制到独立的 `input`，求解前后检查原件和副本的 SHA-256。求解只读副本。每次新建输出目录，避免覆盖原始交付、计划或历史结果。
2. 生成的 Journal 不重写边界、材料、区域、壁面热条件、操作压力、重力和几何。只使用受限的数值命令、初始化、原生报告和文件读写。唯一允许的时间格式转换需显式 `--mode transient`，把稳态改为一阶瞬态。已有瞬态不会自动退回稳态。
3. 逐段核对坐标、网格连接、区域、边界字段、活动物理配置、域记录与材料。处理器分区可以改变。CFF 续算还逐单元核对原始 Data 与首次载入后保存的压力、可用速度、温度及分相主变量。旧式输入依赖源文件摘要、原生载入和 CFF 基线，缺少相同的源 Data 逐单元直读核对。
4. 重点覆盖压力基、静止网格、逐迭代打印残差的算例。密度基、动态网格、未识别的多相机制、部分自动命令、外部自动保存、无法安全表示的区域名等会被拦截。请根据 `blocked` 和 `diagnose` 查明原因。禁止靠关闭检查、任意改名、替换物性或修改原始边界来绕过限制。
5. 仅使用可信的本地文件。Fluent 加载 Case 可触发已有代码或外部依赖。本工具不会把用户代码置于安全沙箱。受控 Journal、设置检查和进程隔离无法证明任意 UDF 的行为。不得运行来历不明的源码、Case 或日志中的指令。

### 在复制大文件前确认计划

`case plan` 可将 `--output <新目录>` 换为 `--dry-run --show-journal`。两种模式都检查 Case、Data、数值设置及适用 UDF 并生成首段 Journal。干运行不创建算例副本，结果中的 `journal_text` 是预览，`first_segment` 是首段预算。`journal_sha256` 对应首段文本，`plan_sha256` 同时绑定已核对输入、设置与首段。完整预检还会检查主机可用性，须先排除 `blocking_reasons`。参数相同时检查预检和预览的 `plan_sha256` 一致。

计算时追加 `--plan-sha256 <先前核对的值>`。计划变化会在写运行目录前被拒绝。后续自适应段据实记录。归档复核用 `case verify <归档> --plan-sha256 <值>`，归档本身另用 `--manifest-sha256` 对应 `case-manifest.json`。未事先记录可信摘要时只能检查自洽性。

## 稳态计算

以下示例要求原始 Case 为稳态，且支持 SIMPLE 自适应松弛或[压力基耦合的自动伪时间](#压力基耦合的自动伪时间)。其他压力速度耦合方案可以去掉 `--adaptive --retries 1`，保持原方案运行。`preflight` 不签出许可。`plan` 写出副本、`case-request.json` 和可审阅的 `preview/run.jou`，不求解。正式求解请选不同的全新目录。

```powershell
$settings = @('--iterations', '300', '--every', '5', '--checkpoint', '50',
              '--adaptive', '--retries', '1', '--stop-on-target', '--cores', '2')
& $py -B $cli case preflight @files @settings --out-root '.\runs'
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
& $py -B $cli case plan @files @settings --output '.\runs\steady-preview'
```

需要指定启动器时，给预检和正式求解分别附加相同的 `--fluent-exe $exe`。确认计划、许可和计算范围后执行。

```powershell
$run = '.\runs\steady-01'
& $py -B $cli case solve @files @settings --output $run
```

- `--iterations` 为请求的新增迭代数，默认 100。`--every` 默认每 5 次或剩余不足 5 次时记录一组原生报告。每 `--checkpoint` 次迭代保存并退出当前会话，下一段由最近一次核对过的 Case/Data 开始。
- `--stop-on-target` 只用于稳态。在检查点核对本段最后三组报告，各方程打印残差与相对质量净差须同时达标。默认普通方程目标 `1e-3`、能量目标 `1e-6`、稳态质量目标 `1e-3`，可分别用 `--residual-limit`、`--energy-limit`、`--mass-limit` 设定。质量净差以开口绝对流量之和的一半归一化，无通流尺度时留空。
- SIMPLE 可设 `--pressure-relaxation` 和 `--momentum-relaxation`。开启 `--adaptive` 后，残差增长、平台期或可确认的数值发散可触发有界降松弛。每次按原控制的 75% 调整，压力和动量的降幅下界分别为 0.08 和 0.25，已有更低设置不会因此上调。
- 原 Case 的 Fluent 判停条件仍然有效。如果原生收敛标记导致迭代提前结束，则按 Data 核算实际次数。未同时符合请求的提前停止条件时保留数据并返回 `review_required`。残差缺行且无有效收敛标记时拒绝签发完整轨迹。

### 压力基耦合的自动伪时间

在稳态 Case 上，`--adaptive` 会先读出求解方法。普通 SIMPLE 路径按上节调整松弛。Coupled 路径只允许改变原有的全局自动伪时间比例。求解方法、自动长度选项、压力和动量松弛保持原值。伪时间只控制稳态迭代，物理时钟保持不变。

使用 `case inspect` 查看 `case.scheme` 和 `case.pseudo_time`。本分支要求源文件为 V221 Build 10213 的单相、无固体区域的压力基稳态 CFF Case，`flow/scheme=24`，已启用伪时间与自动时间步，长度选项为 0 或 1，原比例在 `[1e-6, 1e6]` 内。缺项、手动长度、其他构建、试验模式及跨版本运行均不自动调节该比例。SIMPLE 同时启用伪时间时也不自动修改松弛。此时可先去掉 `--adaptive` 和 `--retries`，检查原设置下的支持范围。

```powershell
$settings = @('--iterations', '60', '--every', '2', '--checkpoint', '10',
              '--adaptive', '--cores', '2')
& $py -B $cli case preflight @files @settings --out-root '.\runs'
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
& $py -B $cli case plan @files @settings --output '.\runs\coupled-preview'
```

先核对 `plan.pseudo_time` 的原始比例、下限和长度选项。确认计划后用 `case solve @files @settings --output` 和新的运行路径执行。不要同时指定压力或动量松弛。每一段至少有 4 行实际迭代残差才能判断趋势，建议 `--checkpoint` 设为 10 或更大。报告间隔 `--every` 不影响趋势判断。

1. 每次实际迭代取各方程残差与限值之比的最大值。分段比较最前和最后各 `min(10, 向下取整(迭代数/2))` 行的中位数。末窗仍超标且下降不足约 5% 时，下一段比例减半。已确认的数值故障重试也只减小比例。
2. 末窗下降到首窗的 25% 或更低时，允许下一段按当前比例的 1.2 倍回调。全程不得高于原值，最小值是 `max(1e-6, 原值/16)`。暂停后从复核过的检查点恢复，保留原始上下限、下一段比例和上一次清单摘要，防止多次恢复逐渐放宽界限。
3. 首次保存、每次段末和独立复开均从 CFF 回读求解方法、自动模式、长度选项、实际比例与原松弛。原有坐标、拓扑、区域、热边界、物性及场量核对仍生效。要修改这些量需回到建模端。
4. `controls.csv` 给出每次尝试和下一段调整原因，`pseudo_plateau` 表示停滞降幅，`pseudo_recovery` 表示恢复。`monitors.csv` 的 `pseudo_scale` 列给出实际比例，物理步长列留空。`--plots` 另画 `pseudo-time.png`。即使达到数值判据，也需复核质量、压降、热量与关键监测量。

## 自动规划瞬态时间

对已有瞬态 Case，使用 `--auto-time` 可以同时省略时长、步数和步长。下面沿用前面核对过的 `@files`。有配套 Data 时从它保存的物理时间和步号续算。只有 Case 时按初始化后的 **0 s、第 0 步** 规划，即使 Case 中仍记有上次求解的时钟。

```powershell
$settings = @('--auto-time', '--max-steps', '200', '--cores', '2')
& $py -B $cli case preflight @files @settings --out-root '.\runs'
if ($LASTEXITCODE) { throw '请先解决预检问题' }
& $py -B $cli case plan @files @settings --output '.\runs\clock-preview'
```

先读 `plan.auto_time`。`origin` 和 `dt_source` 列出目标和步长的来源，`from_time_s`、`from_step` 给出起点。核对 `nominal_dt_s`、`nominal_intervals`、`tail_s`、`window_end_s` 和原生目标 `native_step` 或 `native_end_s`。确认时间尺度、输出空间及物理模型后，使用相同参数在新目录执行。

```powershell
$run = '.\runs\clock-01'
& $py -B $cli case solve @files @settings --output $run
```

### 从哪里确定终点

`--duration` 指定新增秒数，`--end-time` 指定绝对物理终点秒数，`--steps` 指定名义区间数。三者互斥，均优先于 Case 保存的时长设置。显式指定后 `purpose=requested`。例如 `--auto-time --duration 0.0045` 让程序选择步长并推进 0.0045 s。稳态转瞬态必须显式给 `--mode transient`，并提供 `--duration` 或 `--dt`。程序不会把稳态伪时间当作物理步长。

未指定新增时长或步数时，程序仅对**本版核验过的 V221 Build 10213 固定步长瞬态 CFF**读取活动的时长设置。`case inspect` 的 `case.time_controls` 同时列出储存的其他值。按 `time/adaptive/dt-timestep-based?` 和 `time/duration-option` 的组合决定采用哪一项。表中剩余时间和步数均从当前 Data 出发。

| 原生模式 | 标志组合 | 活动值 | 推进计划 |
|---|---|---|---|
| 0 新增步数 | `#t`、`0` | `number-of-time-steps` | 大于 1 时按配置增加相应物理步，单步按下文试算处理 |
| 1 总步数 | `#t`、`1` | `time/total-timesteps` | 总步数减当前步号 |
| 2 总时长 | `#f`、`0` | `time-end` | 绝对终点减当前时刻 |
| 3 新增时长 | `#f`、`1` | `time/incremental-time` | 从当前时刻再推进相应秒数 |

`purpose=inherited` 表示采用了活动值。若总步数或绝对时间已到达，程序停止规划，须显式给出下一段的 `--duration`、`--end-time` 或 `--steps`。其他模式中储存的 `time-end`、`time/incremental-time` 可能仍是默认值，不能混用。`max-flow-time` 不参与推算。已识别的原生动态步长方法会阻止自动规划，避免两套步长控制相互干扰。

### 没有可靠终点或预算不足时

- **`trial` 短试算。** 单次 Journal 可将新增步数回写成 1，因此只保留单步试算。无法确认活动模式时，包括缺失字段、其他版本与 `--experimental`，已有可靠步长才可试算。常规试算最多 10 个区间，`--boiling` 最多 4 个，同时遵守 `--max-steps`。试算没有经过确认的物理终点。
- **`limited` 部分推进。** 原生目标超过 `--max-steps` 或 100000 个名义区间时，保留当前步长，按可用预算规划一段并标明未达原生目标。显式要求的时长或步数无法在预算内完成时会报错。`--max-steps` 限制轨迹中接受的物理步数，不含被拒绝的重算。建议按资源给出适当上限。
- **步长与调整。** `--dt` 优先。已有瞬态先取 Case 原步长，缺失时尝试配套 Data 的步长。两者明显不符时须核对配对并显式指定。只有时长可用时按最多 100 个区间均分，结合步数预算、`--min-dt` 与 `--max-dt` 校核。两者都缺失时停止。自动模式同时启用 `--adaptive`，默认每段至多重算一次，可用 `--retries 0` 关闭重算。可用 `--checkpoint` 改变调整频次。
- **物理步号与时长。** 继承原生步数目标时 `fixed_physical_count=true`，保留物理步号，可调内迭代，不额外细分物理步。按时长计算或显式给 `--steps` 时，允许在预算内细分并恢复步长。总时长接近整数个时间步时会核对时钟舍入误差，避免多出只含伪尾步的会话。真实尾步的处理见下节。
- **相变。** 保留 `--boiling`、原始热边界、相变模型和已审阅的 UDF 配置。优先沿用原有步长，必要时先加内迭代。若 `nonuniform_boiling_tail=true`，尤其要复核末段质量储量和分相流量。触发 `review_required` 后不会自动延长。

`case resume` 默认核对暂停归档后继续原计划的剩余部分，保留来源及原终点。显式改步长或终点的方式见下方的暂停恢复。`case verify` 回执的 `auto_time.window_reached` 指本次区间是否完成，`native_goal_reached` 指是否达到继承的原生目标，未采用原生目标时为 `null`。报告 `analysis.json` 中的 `time_advice` 结合各步末残差、最近最多三步的最差达标比、剩余步数或时长给出后续建议。程序不会自行无限续算。即使到达原生设置的终点，仍需根据传热、相变、流动时间尺度和步长独立性判定是否足以回答工程问题。

## 按目标推进时长计算瞬态

工作流在 Journal 中以 Scheme 可读格式记录计算开始、每步和写盘后的物理时刻与步长。V221 的普通显示格式会把 0.001008333333333333 显示为 0.0010083333，容易干扰短步的校验。保存的请求会注明时钟格式，回放旧归档时仍按当时的格式逐字核对命令。

使用 `--duration` 指定**新增**物理时长，单位秒。如需绝对终点则用 `--end-time`，若按名义区间数则用 `--steps`。仅选一个。续算从 Data 的时钟出发。例如从 0.020 s 再推进 0.0045 s，预期终点为 0.0245 s，等价于此时指定 `--end-time 0.0245`。目标须晚于起点。示例数值只演示调度，实际时间尺度请根据网格、流速、热响应和模型选择。

```powershell
$settings = @('--mode', 'transient', '--duration', '0.0045',
              '--dt', '0.002', '--min-dt', '0.0001', '--max-dt', '0.002',
              '--max-steps', '40', '--inner', '30', '--checkpoint', '2',
              '--adaptive', '--retries', '1', '--cores', '2')
& $py -B $cli case preflight @files @settings --out-root '.\runs'
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
$run = '.\runs\transient-01'
& $py -B $cli case solve @files @settings --output $run
```

| 参数或事件 | 调度方式 |
|---|---|
| 未指定 `--dt` | 继承原瞬态 Case 的步长。没有继承值且给了时长时，先按最多 100 个名义区间均分，受 `--max-steps` 约束。初值不代表物理时间分辨率已得到验证。 |
| 目标时长与尾步 | 普通示例按 0.002、0.002、0.0005 s 推进。尾步单独启动会话。若余量小于名义步长的 1% 或不足允许的最小步长，尝试均分时长。上下限无法同时满足时停止计划。 |
| `--max-steps` | 限制写入轨迹的实际物理步数，含细分和尾步。先为剩余区间保留最少步数。退回重算的尝试独立留档，另消耗许可时间与磁盘。默认上限 800000，最多 100000 个名义区间。 |
| `--inner`、`--every` | `--inner` 设置每步最大内迭代，未指定时采用 Case 值。每物理步必须记录报告，瞬态 `--every` 固定为 1。不启用 `--auto-time` 且未指定步数或时长时默认推进 10 个名义区间。 |
| `--adaptive` | 按已完成步的残差、可用的全局 Courant 数、末步相分率变化调整。先处理未达内迭代目标的沸腾步，适当增加内迭代上限。必要时按 2、4、8 倍细分名义区间，并尊重最小步长和步数上限。稳定窗口允许逐级恢复名义步长。 |
| `--retries 0..3` | 默认 0，`--auto-time` 下默认 1。启用后，对可证明的数值失败或未充分解析的候选段，从最近核对的状态重算整段。被拒绝的迭代不拼入已保存轨迹。许可、超时、资源、几何、边界及清理失败不会触发数值重试。 |
| `--max-courant` | 可选的调整触发值，要求 `--adaptive`。使用日志中按步打印的全局 Courant 数。没有记录时留空，不推测单元局部值。 |
| `--checkpoint` | 以名义区间计数。调整在检查点生效，拟对每个物理区间单独作决定时选 1。较小值增加独立启动、UDF 编译和文件数量。计划限制为 1000 个正常求解会话，重算另计。 |

程序按已保存的步号、时间、步长和 Data 终点复核推进。无法达到目标时会明确给出错误或复核状态。瞬态不会依据稳态质量净差提前结束。改变步长后应在相同物理时刻检查关键量对时间分辨率的敏感性。

显式选择 `--mode transient` 时，实测 V221 Build 10213 在部分单相稳态 CFF Case 上会随一阶瞬态初始化将 Coupled（24）切到 SIMPLE（20）。工作流仅允许在未新增迭代的初始存盘识别此项变化。起始时钟与迭代数须与原 Data 一致，边界和物理量仍逐项锁定。后续每段和复开都必须保持首次存盘的方法。其他版本不会套用该例外。稳态自动伪时间路径始终保留 Coupled。

## 流动沸腾与相变

`--boiling` 只接收已有**瞬态、能量方程、两个相域和一组可辨识相间传递**的 Case。通过活动域及相间作用识别液相和汽相，主相次序可以不同。不会根据文件名猜测相别，也不会生成或替换热边界、相变常数和饱和温度。

- VOF 分支要求已有蒸发冷凝与 Lee 机制。对照 [Ansys 蒸发冷凝理论](https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/flu_th/flu_th_sec_mp_evap_cond.html)核查方向、常数和饱和条件。体积分数传输及时间分辨率还应参考目标版本的 [VOF 设置说明](https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/flu_ug/flu_ug_sec_mphase_using_steps_vof.html)。
- 已配置的 Eulerian 壁面沸腾路径只识别受支持的域与传递结构。RPI 子模型的热流分配、液体过冷度、壁面与相间模型须另按 [Ansys 沸腾理论](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/flu_th/flu_th_sec_boiling.html)核对。目前验证到 V221 三维双相水通道的短时续算。导入时需要确认两相传质方向、壁面沸腾开关、相间换热，以及 RPI 的气泡脱离直径、频率、成核点密度与影响面积模型。出现 `rpi-missing-` 等预检原因时，应在原 Case 中核实模型。
- 已保存的三维 RPI 检查点按原面编号累加 `SV_EVAP_FLUX`、`SV_QUENCH_FLUX`、`SV_LIQUID_PHASE_FLUX`、`SV_VAPOR_PHASE_FLUX`。这些量在本次 V221 测试中是按面集成的瓦数。每个面区的分项之和减去同一步 Fluent 总热流，容差为 1e-8 W 加相对尺度的 5e-6，相对尺度取总热流绝对值和各分项绝对值之和的较大值。分项无法配对时留空。见 `zone-fluxes.csv` 的 `rpi_status` 和 `analysis.json` 的 `rpi_walls`。未保存检查点的中间步骤不插值。`verified` 只说明这项算术核对通过。
- 建议将分相速度、温度、体积分数、热流与两相储量一起核对。入口有蒸汽时，仅从汽相含量不能推断壁面是否正在蒸发。用 `--auto-time` 继承原时间目标与原步长，并参考 Case 的步内迭代上限。与 `--adaptive` 合用时可触发有界调整。遇到原生命令反复等待确认时，受管进程会停止并留存日志。
- 以上官方文档用于理解物理模型。实际版本的 TUI、字段和验收范围以本机预检、原生日志和[验证记录](existing-case-validation.md)为准。

推荐从可信配套 Data 做一个短窗，先用原 Case 步长。以下示例的物理时长需改为适合自己的工况。

```powershell
$files = @('--case', '.\inputs\boiling.cas.h5', '--data', '.\inputs\boiling.dat.h5')
& $py -B $cli case inspect @files --fields
$settings = @('--boiling', '--duration', '0.00002', '--inner', '24',
              '--checkpoint', '1', '--adaptive', '--retries', '1',
              '--max-alpha-jump', '0.25', '--storage-limit', '0.05',
              '--max-steps', '32', '--cores', '2')
# 仅当 Case 声明了已审阅的原始 UDF 时启用下一行
# $settings += @('--trusted-udf-dir', '.\inputs\audited-sources')
& $py -B $cli case preflight @files @settings --out-root '.\runs'
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
$run = '.\runs\boiling-01'
& $py -B $cli case solve @files @settings --output $run
```

### 已挂接 UDF

支持 Case 声明的一套原始编译库、相对文件名形式的本地 `.c` 和 `.h` 清单，以及已启用的自动重编译。`--trusted-udf-dir` 表示已审阅并授权本次执行清单中的源码和挂接。各会话只拷贝原始清单并使用 Fluent 内置编译器重建，不复用外部 DLL。独立复开再次核对库加载记录与源码指纹。绝对旧路径、缺失清单、多库或依赖无法确认时停止。不要用占位 UDF 替换真实物性、源项、热边界或初始化逻辑。

### 怎么判断结果是否可信

1. 按步获取混合物、液相和汽相的带符号边界质量流量及可辨识热流。核对各相与混合物关系。出口质量含汽率用汽相净流出量除以混合物净流出量，出口净回流或没有有效尺度时留空。局部回流仍需逐面复核。各相字段含义参见 [Ansys 多相后处理](https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/flu_ug/flu_ug_sec_multiphase_post.html)。
2. 每个检查点核对体积分数界限、两相之和及密度。相分率和偏差超过 `1e-6`，或单相值超出 `[-1e-7, 1+1e-7]`，拒绝该数据。若有 `SV_VOF_M1`，`--max-alpha-jump` 比较本段末步与前一时层的最大单元变化。该量不能代替整段每步的单元扫描。
3. 三维分别积分 `Σ(ρᵢ αᵢ V)`。提供混合物密度时同步核对总量。二维报告平面面积加权量，未假设厚度或旋转体积，因而不签发 kg 储量检查。
4. 三维每段计算域内质量变化 ΔM，与步末边界净流量积分 I 比较。归一化差异为 `|ΔM − I| / max(|ΔM|, |I|, Q)`，Q 为各步端口绝对流量和的一半乘以步长后累加。零尺度时留空。外加质量源和步末积分误差都可能导致偏差。默认 `--storage-limit 0.05` 同时检查储量差异以及可用的混合物和分相质量积分相对差异。超限后停止推进、保存结果并独立复开，返回 `review_required`。
5. 末态另开 Solver，读取已保存 Case/Data、重发报告、写出 `readback`，不再推进。主变量逐单元以相对和绝对容差 `1e-10` 核对。多相边界质量流量和 Net 的复开容差为 `max(1e-12 kg/s, 2e-6 × 外部混合物流量绝对值之和)`，内部面重建差异单列。`SV_MASS_TRANSFER` 保留原始范围，复开重建差异超过 `max(1e-10, 5e-8 × 原字段绝对峰值)` 时要求复核。不能仅凭该原生量推断局部蒸发率、热流分配或潜热守恒。

### 逐面回流与逐单元 Lee 复核

以下操作只读已有文件。完整源码使用 `& $py -B $cli`，便携包用 `& .\AutoCFD.exe`。选用同一时刻、同一网格和同一边界的 CFF 文件，不能用稍晚时刻的另一次求解代替零步复读。这里的 `part-0001` 应换成实际最后保存的检查点。

```powershell
$saved = @('--case','D:\CFD\run01\part-0001\final.cas.h5',
           '--data','D:\CFD\run01\part-0001\final.dat.h5')
& $py -B $cli case inspect @saved --fields
& $py -B $cli case phase-audit @saved --output 'D:\CFD\audit01'

$again = @('--readback-case','D:\CFD\run01\reopen\readback.cas.h5',
           '--readback-data','D:\CFD\run01\reopen\readback.dat.h5')
& $py -B $cli case phase-audit @saved @again --output 'D:\CFD\audit02' --strict
```

适用于 **Fluent 2022 R1 V221 Build 10213、三维、瞬态、能量方程开启、两相 VOF 蒸发冷凝 Lee 模型**。按质量传递相对的域编号确认液相与汽相，不按数字大小假定相序。只使用原始常数饱和温度和蒸发、冷凝系数。参数缺失、由函数给定、缺少原始传质场或边界面流量时，返回明确的不可用或待复核标记，不用默认值补齐。二维、轴对称、Eulerian/RPI 和其他发行版仍走各自的常规检查。命令不会改变 Case、几何、物性、边界或求解设置。

| 要看的量 | 文件与读法 |
|---|---|
| 端口局部回流 | `port-directions.csv` 按面累加流入和流出，各用正值。`net_outward_kg_s` 为流出减流入。出口的流入为回流，入口的流出为反向流。`reverse_area_fraction` 按面面积加权，不能用回流面数直接代替。压力远场只分流入和流出。 |
| 回流面定位 | `port-faces.csv` 记录原生面号、相邻流体单元号、面面积、相分率和可用流量。CFF `SV_FLUX` 对外部边界以流出为正，方向与 Fluent 端口净流入报告相反。逐面值本身是质量流量，不再乘面积。面积使用多边形面积向量的模。 |
| 传质率 | `lee-sources.csv` 同时给出原生和复算的蒸发、冷凝与净蒸发质量率。只对流体单元按原生体积积分，正值表示蒸发，负值表示冷凝。`lee-exceptions.csv` 仅列超差单元。加 `--cell-csv` 改为写全量 `lee-cells.csv`。 |
| 复读差异 | `phase-audit.json` 含参数、输入与表格 SHA-256、逐面复读一致性、已检查主字段清单和原始差异。输出目录必须是新目录。未指定 `--output` 时只输出 JSON。 |

令 `d = (T − Tsat) / Tsat`。过热时逐格计算 `f_evap × α_l × ρ_l × d`，过冷时计算 `f_cond × α_v × ρ_v × d`，饱和时为零。单元率的单位为 kg/(m³·s)。逐格比较阈值为 `1e-9 + 2e-7 × |原始值|`，与上文求解器复开的全场峰值阈值分开记录。局部超差可能与保存时的源项更新顺序有关，不能仅凭超差把原始场替换成重建值。

`outlet_history` 汇总每个出口的有效保存点、双向流动次数、已采样的最大回流质量率及最后一次观测到回流的时刻。只计入原始保存时刻，排除零步复读。`reverse_to_inlet` 是该出口回流量占所有指定入口总流入量的比例，分母缺失或为零时留空。这个比例和回流面积占比含义不同。

**自动化判读**。`case phase-audit` 正常输出的 `status` 为 `checked` 或 `review_required`。后者的原因见 `review_reasons`。默认允许脚本先收集复核数据，添加 `--strict` 后待复核会返回退出码 1 和 `passed=false`。输入错误与不同网格、边界、物理模型或时钟会直接失败。`reverse_flow_observed` 记录是否测得反向流，单独发生回流不等于数值核对失败。`--sha256`、`--data-sha256`、`--readback-sha256` 和 `--readback-data-sha256` 可分别锁定四个输入。两对独立文件本身不能证明第二个 Solver 的运行过程，需同时检查 `case verify` 的原始归档。

**受管求解**。`case status` 中的 `phase_monitor` 对应最近保存的已采纳检查点。`case report` 自动汇总初始保存、每个采纳检查点和零步复读，导出 `port-directions.csv` 与 `lee-sources.csv`，不会给未保存的步插值。`case verify-report --archive` 按归档重算新增表格。若复开外部质量流量超出原容差，只有原生进出报告与两个保存场分别一致、各端口均为逐面可证的纯相、密度及体积流量和面相分数不变、改变的质量流量逐面等于原体积流量乘以密度、已核查的其他单元场不变且读回源项符合 Lee 公式至舍入量级时，才允许保留 `review_required` 归档。原始超差列在 `case-manifest.json` 的 `readback.boundary_reconstruction`，退出仍不通过。热量报告、网格、边界和时钟核对不放宽。任何核对都不能替代时间步敏感性、物性适用范围或工程验收。

## 观察、暂停、恢复与停止

`case solve` 在前台运行。用同一工作目录下的另一个 PowerShell 窗口查看或发送请求，并在该窗口重新设置 `$py`、`$cli` 和 `$run`。

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = 'D:\CFD\fluent-auto-cfd'
$skill = if (Test-Path -LiteralPath "$root\SKILL.md") { $root } else { "$root\fluent-auto-cfd" }
$cli = "$skill\scripts\auto_cfd.py"
$run = '.\runs\transient-01'
& $py -B $cli case status $run
& $py -B $cli case pause $run
```

- `status` 输出最近的残差、已保存进度、当前段、资源样本和心跳年龄。CPU 按同一 PID 与创建时间的本作业进程累计 CPU 时间差除以采样时长和主机逻辑处理器数估算。RSS 是这些进程的工作集之和，可能重复统计共享页。首个样本的 CPU 可以为空。
- `pause` 发出保存请求。当前名义区间完成后，写出 Case/Data，核对检查点并退出本次求解会话，释放进程。等到状态为 `paused` 再恢复。最后一段已完成时可能直接进入复开，不能把 `requested` 当作已暂停。
- 确认无需当前段时可单独执行 `& $py -B $cli case stop $run`。该命令请求管理器终止本作业私有 Windows Job 中的进程，不强制保存当前段，不按进程名清理系统中的其他作业。直接停止不产生可供 `case resume` 使用的完整暂停归档。若要保留当前进度，优先用 `pause`。
- 超时开关 `--timeout`、`--startup-timeout`、`--stall-timeout` 分别限制每个会话总时长、启动等待及无日志推进时间，默认 3600、180、600 秒。失败时检查 `case-failure.json`、`execution.json`、`console.log`、`fluent.trn` 和 `resources.jsonl`。`cleanup_verified` 给出所属作业的退出核对结果。

默认恢复从已核对的暂停检查点开始，在新目录中继续剩余迭代数或剩余物理时长。继承原步长、细分状态、内迭代、松弛与剩余物理步预算。原归档保持只读。带 UDF 的归档重新审阅后才可加 `--trust-archived-udf`。

```powershell
& $py -B $cli case verify $run
if ($LASTEXITCODE -ne 0) { throw 'Archive requires review' }
& $py -B $cli case resume $run --output '.\runs\transient-02' --cores 2
```

### 只读监看与调整暂停作业

另开终端执行 `case status <作业目录> --watch --interval 1 --dashboard <新目录>`，打开 `index.html` 查看最近残差、当前观测步长与物理时钟、最近保存进度，以及本作业 CPU 和内存。`observations.jsonl` 保留逐次观察。`--samples N` 可限制观察次数。心跳过期或终态时停止观察，观察终端按 Ctrl+C 只结束监看。当前段读数可能回退，保存点才是恢复依据。CPU 首样或缺少主机信息时可能没有百分比。

确认 `paused` 后可显式改瞬态目标。示例从已保存时刻再算 0.002 s。若指定绝对目标，将 `--duration` 换成 `--end-time`。调整须在原有步长和剩余预算内。改变名义步长会重置细分级别。涉及固定物理步数目标时，改步长需给出新的物理时长目标。稳态续算不接受时间参数。

```powershell
$change = @('--duration','0.002','--dt','0.00001','--cores','auto')
$next = & $py -B $cli case resume $run @change --dry-run --show-journal | ConvertFrom-Json
if ($LASTEXITCODE -or !$next.plan_sha256) { throw '检查点或续算参数需要核对' }
$next.time_window
$next.journal_text
```

确认 `time_window`、来源和首段后，在获准执行时运行以下命令。原算例含 UDF 时需审阅并按上文显式授权。可用 `--manifest-sha256` 另行固定父归档。

```powershell
$child = '.\runs\continued'
& $py -B $cli case resume $run @change --plan-sha256 $next.plan_sha256 --output $child
if (!$LASTEXITCODE) { & $py -B $cli case verify $child --parent $run }
```

## 离线复核、绘图与交付

需要整体报告和监测工作簿时，优先用 `case review <归档> --statistics --output <新目录>`。可追加 `--zone` 与 `--field` 同时取选定面的保存点历史。按需要阅读[出图与数据复核](field-visualization.md)，单项导出仍可分别运行。

把 `$run` 指向需要核对的归档。每次选择一个位于归档外的新报告目录。复制整个运行目录到其他机器后仍可重放，归档中的路径和命令是证据，离线流程不会执行它们。

```powershell
$report = '.\reports\review-01'
& $py -B $cli case diagnose $run
& $py -B $cli case verify $run
& $py -B $cli case report $run --output $report --plots --axis auto --fraction 0.503 --cell-csv
& $py -B $cli case verify-report $report --archive $run
```

- `case verify` 重新核对清单、文件摘要、Journal、每段控制与重算决定、原生日志、Data 时钟、字段和复开证据。`verified: true` 表示归档自洽。`review_required` 仍返回 `passed: false` 和非零退出码。复核状态也可以导出报告，便于查找原因。
- 需要 Excel 表格可用 `case workbook $run --every 5 --output .\tables`。用 `case history` 另行提取指定面区的保存点曲线，见[采样规则与复算](observations.md#导出监测表)。两者均可离线重建，无需 Excel。
- `case report` 生成自包含 `index.html`、`analysis.json`、`residuals.csv`、`monitors.csv`、`zone-fluxes.csv`、`checkpoints.csv`、`controls.csv`、`field-ranges.csv` 和 `report-manifest.json`。`--cell-csv` 额外导出按原生单元 ID 排列的末态字段，可能占用大量磁盘。残差按每次实际内迭代导出，监测量按报告或物理步导出，分相储量按检查点导出。空项表示字段不可用或计算条件不成立。
- `--plots` 画出残差、流量、可用的温度与 Courant 数、物理步长、内迭代、相分率、分相质量、储量对比以及场图。二维使用原生单元多边形，三维按真实单元与笛卡尔平面的交面着色。`--axis x|y|z` 和 `--fraction` 控制法向与截面在包围盒内的相对位置，比例严格在 0 和 1 之间。自动切面未穿过所需流体时请换切面。流线由掩膜网格上的面内投影速度计算，仅反映面内趋势，三维迹线需要另做积分。狭长截面的显示放大倍数会在图中注明。
- `case verify-report` 核对报告清单和所有文件。指定 `--archive` 后，重放源归档并重新计算指标、CSV 和 HTML。PNG 只按摘要和格式核对，不跨版本重画。若要证明文件来自可信交付，请独立保存求解输出中的 `manifest_sha256` 和报告输出中的 `report_sha256`，分别用 `--manifest-sha256` 和 `--report-sha256` 固定。没有外部可信摘要时仅检查内容自洽。
- 原始运行目录可能包含专有几何、工质、UDF、文件路径、主机或许可信息。报告也可能包含敏感场量。对外分享前单独审阅。

### 常见状态

| 状态或原因 | 下一步 |
|---|---|
| `blocked`、`failed` | 查预检阻断项、错误与原生执行回执。使用 `case diagnose` 辨别许可、版本、资源、网格、UDF、时间、数值或命令问题。 |
| `paused` | 核对已保存进度。未执行最终独立复开。可恢复到新目录。 |
| `completed`、`target_reached` | 分别查看最后残差、所有物理步目标、适用的质量收支和复开差异。继续检查时间步、网格独立性与实验依据。 |
| `native_early_stop` | 原 Case 判停条件提前结束稳态计算。复核实际迭代数、原判据及原生监测量。 |
| `phase_storage_mismatch`、`mixture_phase_mass_mismatch` | 对照原始和当前相分率、密度、质量源、步长变化和边界净流量，先解释储量差异。 |
| `reconstructed_phase_source` | 保留原 Data 的源项，检查复开后的重建差异。主变量复现不保证源项也一致。 |
| `stopped` | 当前段未承诺保存，核对 `execution.json` 的清理结果。需要重新启动时确认上一个完整输入对。 |
