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
& $cli case probe @pair --zone $zone --field $field --output .\new-probe --face-wide
& $cli case step-compare .\run-a .\run-b --output .\new-comparison
```

`case log` 默认查末尾 4 MiB。可加 `--full --output .\new-log --plots` 查看全程表格与最近的残差曲线。`case probe` 默认快速查询，加 `--strict` 或写入结果时完整核对输入。`case step-compare` 只接受两份受管瞬态归档。具体判读见[离线查询与排错](fluent-auto-cfd/references/observations.md)。

## 保护已有算例并计算

下例用于已有瞬态 Case/Data。将目录替换成实际路径。没有配套 Data 时省略对应参数，按算例选择初始化。旧式文件也可以用 `case inspect` 读取。来源不明的 UDF 应先检查。

```powershell
$files = @('--case', 'D:\CFD\model.cas.h5', '--data', 'D:\CFD\model.dat.h5')
$settings = @('--auto-time', '--cores', 'auto')
& $cli case inspect @files
& $cli case preflight @files @settings --out-root D:\CFD
& $cli case plan @files @settings --output D:\CFD\plan01
```

稳态改用 `$settings = @('--mode','steady','--iterations','100','--adaptive','--cores','auto')`。已有瞬态流动沸腾算例需复核模型、相序和材料后附加 `--boiling`。瞬态的 `plan.auto_time` 标明起点、目标和时间步来源。`trial` 为短试算，`limited` 表示只覆盖部分目标。可用 `--duration` 指定新增秒数，或用 `--dt`、`--min-dt`、`--max-dt` 设置名义步长及上下限。

预检可用、核对计划后才执行求解。每次使用新目录。

```powershell
& $cli case solve @files @settings --output D:\CFD\run01
```

另开 PowerShell 用 `case status` 查询。`case pause` 在报告边界保存退出，状态为 `paused` 后可用 `case resume D:\CFD\run01 --output D:\CFD\run02` 续算。用 `case stop` 放弃未保存段。主机有其他 Fluent 会话时受管命令行作业拒绝启动。异常时查 `case diagnose`。

## 离线查看保存结果

```powershell
$run = 'D:\CFD\run01'
& $cli case verify $run
& $cli case report $run --output D:\CFD\report01 --plots
& $cli case verify-report D:\CFD\report01 --archive $run
& $cli case workbook $run --every 5 --output D:\CFD\tables01
& $cli case history $run --zone $zone --field $field --output D:\CFD\trend01
```

`$zone` 和 `$field` 使用 `case probe` 查到的实际名称。报告和趋势目录各有 `index.html`。工作簿为 `monitors.xlsx`，示例按每 5 个实际物理步或稳态迭代抽取并保留末点，原始记录不变。检查结果状态、实际终点和各项物理判据。`review_required` 仍需复核。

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
