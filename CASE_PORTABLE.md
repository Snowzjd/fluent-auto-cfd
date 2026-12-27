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

## 有练习包时的示例

如果另有练习包，先将练习压缩包解开，把下面的 `D:\CFD\Practice` 改成自己的目录。输入必须来自可信来源。哈希用于检查后续变化，不能证明来源可信。计算、计划、报告均使用新的目录。

```powershell
$sample = 'D:\CFD\Practice\02-transient'
$cas = Join-Path $sample 'mode2.cas.h5'
$dat = Join-Path $sample 'mode2.dat.h5'
$files = @('--case', $cas, '--data', $dat, '--sha256',
    (Get-FileHash -LiteralPath $cas).Hash, '--data-sha256',
    (Get-FileHash -LiteralPath $dat).Hash)
$settings = @('--auto-time', '--cores', '2', '--inner', '30', '--checkpoint', '8')
& $cli case inspect @files --fields
& $cli case preflight @files @settings --out-root D:\CFD
& $cli case plan @files @settings --output D:\CFD\plan01
```

复核预检和计划。该练习期望从 0.032 s 推进至 0.048 s。自动时间会识别算例当前生效的终点或步数，并在限值内调节步长。缺少有效终点时会标记短试算，不能据此判断物理过程结束。可用 `--duration` 指定新增秒数，或用 `--min-dt`、`--max-dt` 限制步长。稳态算例改用 `--iterations 100 --adaptive` 等数值选项。已有瞬态流动沸腾算例可在复核模型、相序、源项与材料后使用 `--boiling`，不得将本练习的单相文件用于沸腾验证。

```powershell
& $cli case solve @files @settings --output D:\CFD\run01
if ($LASTEXITCODE -ne 0) { throw '请先检查上一步诊断' }
& $cli case verify D:\CFD\run01
& $cli case report D:\CFD\run01 --output D:\CFD\report01 --plots --cell-csv
& $cli case verify-report D:\CFD\report01 --archive D:\CFD\run01
```

实际运行时，另开一个终端用 `AutoCFD.exe case status D:\CFD\run01` 查询。`case pause` 在下一个报告边界保存退出。确认状态为 `paused` 后使用 `case resume D:\CFD\run01 --output D:\CFD\run02` 续算到新目录。`case stop` 丢弃当前未保存段。命令行工作流实行串行保护，主机上已有其他 Fluent 会话时会拒绝启动，不会结束其他作业。使用 `case diagnose` 检查异常。脚本应同时核对退出码、JSON 中的运行状态、实际终点与质量判据。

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
