# Fluent Auto CFD · 既有算例命令行

Windows x64。完整解压便携包后，在含 `AutoCFD.exe` 的文件夹打开 PowerShell。保留同级的 `_internal` 目录。命令返回 JSON 和退出码，供人或脚本调用。无需安装 Python、桌面程序或 AI。离线读取和复核无需 Fluent。启动实际计算需要这台机器上的 Fluent 和有效许可。已验证 2022 R1 Build 10213，其他版本需显式启用实验模式。

```powershell
$cli = '.\AutoCFD.exe'
& $cli --version
& $cli discover
& $cli case --help
```

## 查询已有文件

以下命令无需样例和求解器。将路径替换成自己的文件，先查看面、相和可用字段，再选取实际存在的名称。

```powershell
& $cli case log .\run.trn
$pair = @('--case', '.\model.cas.h5', '--data', '.\model.dat.h5')
& $cli case probe @pair --list-fields
& $cli case slice @pair --list-fields
$zone = 'outlet'
$field = 'temperature'
& $cli case probe @pair --zone $zone --field $field --output .\new-probe --face-wide
& $cli case faces @pair --zone $zone --field $field --viewer --distribution --output .\new-faces
& $cli case slice @pair --field $field --viewer --format pdf --output .\new-cut
& $cli case cells @pair --field $field --axis x --bins 32 --output .\new-zones
& $cli case step-compare .\run-a .\run-b --output .\new-comparison
```

`case log` 默认查末尾 4 MiB。可加 `--full --output .\new-log --plots` 查看全程表格与最近的残差曲线。`case probe` 默认快速查询，加 `--strict` 或写入结果时完整核对输入。`case step-compare` 只接受两份受管瞬态归档。具体判读见[离线查询与排错](fluent-auto-cfd/references/observations.md)。

截面目录中打开 `index.html`，从“交互查看截面”定位单元或切换字段。`case cells` 汇总完整单元区，沿轴按形心分组。两者都可加 `--reference .\prior.cas.h5 .\prior.dat.h5` 计算同一模型上当前场减参考场的差值。三维统计按体积加权，二维按平面面积加权，截面按截得的面积加权。

有完整监测表可用 `case plot <表> --list-columns` 后逐列选择 `--x`、`--y`。用 `--viewer` 缩放曲线并查找极值所在原表行。不同面区或工况共用一列数据时用 `--group-by` 按列分组，各组保留实际采样时刻。同一模型多次保存可用 `case catalog <目录>` 查询顺序，再用 `case history --series-dir` 或 `case frames --series-dir`。参阅[离线出图与数据复核](fluent-auto-cfd/references/field-visualization.md)选择面区、单元区、剖线、相域与流线来源。

## 保护已有算例并计算

下例用于已有瞬态 Case/Data。将目录替换成实际路径。没有配套 Data 时省略对应参数，按算例选择初始化。旧式文件也可以用 `case inspect` 读取。来源不明的 UDF 应先检查。

```powershell
$files = @('--case', 'D:\CFD\model.cas.h5', '--data', 'D:\CFD\model.dat.h5')
$settings = @('--auto-time', '--cores', 'auto')
& $cli case inspect @files
& $cli case preflight @files @settings --out-root D:\CFD
$plan = & $cli case plan @files @settings --dry-run --show-journal | ConvertFrom-Json
if ($LASTEXITCODE -or !$plan.plan_sha256) { throw '请检查输入和设置' }
$plan.plan
$plan.journal_text
```

稳态改用 `$settings = @('--mode','steady','--iterations','100','--adaptive','--cores','auto')`。已有瞬态流动沸腾算例需复核模型、相序和材料后附加 `--boiling`。瞬态的 `plan.auto_time` 标明起点、目标和时间步来源。`trial` 为短试算，`limited` 表示只覆盖部分目标。可用 `--duration` 指定新增秒数，或 `--end-time` 指定目标绝对物理时刻。用 `--dt`、`--min-dt`、`--max-dt` 设置名义步长及上下限。

预检可用、核对计划后才执行求解。每次使用新目录。

```powershell
& $cli case solve @files @settings --plan-sha256 $plan.plan_sha256 --output D:\CFD\run01
```

另开 PowerShell 用 `case status D:\CFD\run01 --watch --dashboard D:\CFD\watch01` 监看，打开 `watch01\index.html`。`case pause` 在报告边界保存退出，状态为 `paused` 后可用 `case resume D:\CFD\run01 --output D:\CFD\run02` 续算。瞬态可先用 `case resume D:\CFD\run01 --dry-run --show-journal` 预览，追加 `--duration` 或 `--end-time` 以及 `--dt` 修改下一段，执行时保留同一设置与计划摘要。用 `case verify D:\CFD\run02 --parent D:\CFD\run01` 核查续算来源。仅在确认放弃未保存段后用 `case stop`。主机有其他 Fluent 会话时受管命令行作业拒绝启动。异常时查 `case diagnose`。

## 离线查看保存结果

`case review` 加 `--full-workbook` 可在同一 Excel 里保留检查点、求解设置、场值范围和可用的面区及相变复核表。请保留完整目录，用 `case review --verify` 复核。

```powershell
$run = 'D:\CFD\run01'
& $cli case verify $run
& $cli case review $run --every 5 --statistics --output D:\CFD\review01
& $cli case review $run --verify D:\CFD\review01
```

打开 `review01\index.html`。报告位于 `report`，工作簿为 `workbook\monitors.xlsx`，按每 5 个实际物理步或稳态迭代抽取并保留末点，统计取抽样前的记录。瞬态可改为 `--every-seconds` 按秒抽取。追加 `--zone $zone --field $field` 同时得到保存点面区历史。检查实际终点和各项物理判据。`review_required` 仍需复核。

## 分向流量与回流位置

```powershell
& $cli case history .\run01 --zone outlet --field mass_flow --track-faces --plots --output .\flow01
```

用实际归档路径、面区名和相域。若只需要流入量、流出量和面积占比，请将 `--track-faces` 改为 `--directions`。出口净流出时仍可能局部流入。逐面频率图统计各个原始面号在全部保存点出现正向或负向流量的比例。两次保存之间是否反向仍需更密的观测。

## 复核 VOF 回流和 Lee 传质

在已有三维瞬态 VOF/Lee 的 CFF Case 和 Data 上运行。此路径按原相域和字段读取 V221 Build 10213 的数据，不执行 UDF 或启动 Fluent。先将目录替换成自己的路径。

```powershell
$pair = @('--case','D:\CFD\run01\part-0001\final.cas.h5',
          '--data','D:\CFD\run01\part-0001\final.dat.h5')
& $cli case phase-audit @pair --output D:\CFD\faces01
```

打开 `port-directions.csv` 比较进出流量和回流面积，`port-faces.csv` 可按网格面号定位。`lee-sources.csv` 区分原始与公式积分，`lee-exceptions.csv` 列出超差单元。若有同一时刻的独立复读文件，可追加 `--readback-case`、`--readback-data` 和各自路径。`--strict` 使复核项返回非零退出码，原始差异仍保留。详见[适用范围与读数说明](fluent-auto-cfd/references/existing-case.md#逐面回流与逐单元-lee-复核)。

## 使用范围

本便携版提供 `discover` 与全部 `case` 子命令。参阅[既有算例操作](fluent-auto-cfd/references/existing-case.md)及[原生验证范围](fluent-auto-cfd/references/existing-case-validation.md)，把源码示例的 `& $py -B $cli` 改为 `& .\AutoCFD.exe` 即可。网格配置、原版批处理、优化、VTK 工具等入口保留在完整 Git 分支中。独立图形桌面程序另行安装。

开发者可在 Windows x64 的干净 Python 3.12 环境按 `requirements-case-build.txt` 安装锁定依赖，在完整源码根目录运行 `python -B tools/build_case_portable.py D:\CFD\build01`。目标目录须尚未创建。构建脚本只使用已安装的依赖。
