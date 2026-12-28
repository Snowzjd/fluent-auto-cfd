# Fluent Auto CFD 0.5.1 开发记录

以下记录对应原始离线交付的 feature/skill-core 分支，末次提交为 526ce99。GitHub v0.5.1 在此基础上修复 Windows 临时目录短路径导致的图表复验失败，并重新构建安装包。公开版请以 [Release](https://github.com/Snowzjd/fluent-auto-cfd/releases/tag/v0.5.1) 的清单和验收结果为准。原始完整交付包仅供本地追溯。本记录覆盖原始版本到当前独立工作流。每次提交的完整编号、作者时间和标题见总包中的 `提交记录.csv`。需要查看代码差异时，可以从 `Git` 下的本地 bundle 恢复完整历史。

## 交付范围

- Windows x64 命令行包含 `discover` 和已有算例的 `case` 命令组，支持人或脚本调用。运行控制台、离线查看图表和导出 Excel 均无需 AI 服务。
- 独立 Skill 包与完整 Python 源码保留建模、网格、批量工况和扩展后处理路径。依赖按任务安装。工作流和桌面平台分别构建、分别交付。
- 仅交付代码、测试、可再分发的配置、说明和工具。没有随附用户算例、项目日志、密钥、Fluent 求解器、商业物性库或许可文件。已有算例通过本地路径读取。真实计算需要使用者自己的 Fluent 和许可。

## 变更脉络

|阶段|关键提交|实现与检查重点|
|---|---|---|
|原始版本 · 2026-12-13|`6b779f4`|保留 Windows 和 Fluent 2022 R1 的原始工作流、建模与批量计算入口。|
|已有算例 · 12-26 至 12-27|`e7ff7f5`、`c80c8fe`、`9c050ed`、`e70b051`、`c729b35`|读取已有 Case 和可选 Data，在副本上分段计算。加入边界和几何复核、保存后重开、有限范围的数值调整、瞬态时钟、端口双向流与传质检查。|
|独立 Skill · 0.3 至 0.4|`2f36946`、`0d784ad`、`56e5017`、`f562d1a`、`996cc0b`|合并已有算例分支。按需加载依赖和读取公共数据，加入日志与面区查询、保存点历史、Excel 抽样、可迁移的安装校验。|
|计划和监看 · 0.5.0|`fcf1e48`、`5f4fab4`、`c358d9f`、`bc6e07f`|无落盘预览首段 Journal，使用摘要锁定计划，区分观测进度与已保存进度，暂停后可调整目标时刻和步长再续算。按真实间隔统计非等步长数据。|
|图表与报告 · 0.5.0|`47dedaa`、`45e5dfd`、`5fe9ec5`、`5232e5d`、`5e780eb`、`96ef809`、`dfb7c83`|原生截面、剖线和投影流线，交互面图、时序图和报告表。支持 PNG、SVG、PDF，复用同一轮归档核验。中文命令生成页完全在本地运行。|
|单元与截面 · 0.5.1|`eb451ae`、`7f278b1`、`2f4e0aa`、`6b8058b`|区域加权统计、按形心分箱、超限单元筛选。同一模型按单元编号对齐后作差。可用统一色标检查参考值、当前值和有符号变化。|
|曲线、方向和汇总 · 0.5.1|`486e63a`、`2a7a9f2`、`7dfa9ae`、`f4d8833`|分组独立时钟、缩放与原行号定位。拆分正向和负向流量，保留逐面符号历史与频率图。按需把核验表和监测表放入同一个工作簿。|
|分发与还原 · 0.5.1|`f49b60c` 及后续提交|用户级 Windows 安装、核验、命令行入口、独立 Skill 安装、源码与完整历史归档。总包按白名单收集制品，逐层重读并校验。|

## 设计决策和适用范围

1. **从文件取得信息。** 先检查维数、相域、可用面区和字段，再选分析路径。算例名、机器路径、面号、流体种类和核数均不作为通用配置。新算例可先用 `--list-fields` 检查保存内容。
2. **保留原始物理模型。** 已有算例按实际求解模式处理。支持的数值调整受预算和受保护项检查约束。计划或保存结果与已锁定的物理设置冲突时需复核。遇到不支持的格式、字段缺失或不匹配的参考网格时，查明原因再继续。
3. **保持原始时钟。** `--duration` 表示追加时长，`--end-time` 表示绝对目标。自动选定的受限试算可能早于用户的物理终点。改变已开始的计划时，先请求暂停并等保存完成，再预览和锁定新的续算计划。
4. **把数据与图对应起来。** 面区、截面、体单元、监测表使用各自物理量和权重。二维平面面积不自动折算成三维体积。投影流线只表示截面上的速度投影。分组数据保留缺口与实际采样时间。图形降采样用于显示，完整数值留在导出表中。
5. **区分计算结束与物理可信度。** 净流出可以同时伴随局部回流。逐面频率是已保存样本的占比。真实时间内的流向持续时长、两次保存之间的反转情况以及缺失的传质证据均不能由它推出。质量流量、相分数、传质率和壁面热流分别核对。
6. **降低大文件开销。** 优先用轻量查询和单次回放。只在需要时开启逐面跟踪、超限单元 CSV、交互页面或整本复核表。需要大量时序数据时，先通过 `catalog` 选择保存点，再用固定色标做比较。

## 验证记录与未覆盖项

- 原生求解既有验证范围为 Fluent 2022 R1 Build 10213。其他版本需要显式选择实验路径并自行核验。0.5.1 的新增内容通过离线归档、合成输入、独立读取和隔离安装检查。本轮未启动新的 Fluent 求解。
- 六组已保存的三维稳态共轭换热结果覆盖 9,216 至 1,533,312 个单元。108 项对照包括温度、速度、压力和分箱复原。区域温度均值与原报表舍入值相差小于 0.00001 K。
- 对二维单相、三维 VOF 混合相与气相、Eulerian 液相独立读取 4,720 个原生面流量值。旧 VOF 出口的三个保存点均有净流出和局部流入。原有传质疑点继续标记为需复核。没有据此宣称已消除回流或确认传质模型。
- 检查交互截面的定位、比例、共享色标、对照与差值。使用 300,003 行合成表检查不等间隔曲线、缺测和极值定位。用单独的工作簿读取库复核了一份含 14 个工作表、720 行逐面记录的汇总。
- 随包的 `验证记录.json` 保存本次分支还原后的实测计数、跳过原因、文件校验值和两种入口的对照结果。历史数据相关用例只有在给出所需归档时才能运行。详细范围见源码中的 `fluent-auto-cfd/references/existing-case-validation.md`。

## 开发者复现

从总包根目录还原本地 Git 仓库。请选一个新的、路径较短的工作目录。直接阅读或修改源码也可以打开 `source`。

```powershell
git clone -c core.autocrlf=false -b feature/skill-core .\Git\fluent-auto-cfd-0.5.1.bundle .\workflow-dev
git -C .\workflow-dev fsck --full --strict
git -C .\workflow-dev log -1 --oneline
Set-Location .\workflow-dev
```

使用 Windows x64、Python 3.12 和独立环境。测试前按环境安装依赖，离线时准备相应 wheel。仅使用已有算例可参考 `requirements-case.txt`。需要额外后处理时参考 `requirements-post.txt`。

```powershell
python -m venv ..\env-test
$test = '..\env-test\Scripts\python.exe'
& $test -m pip install -r requirements-dev.txt -r requirements-case.txt -r requirements-post.txt
& $test -B -m pytest -q -p no:cacheprovider -rs tests
```

构建控制台需在 Windows x64 使用单独环境，安装器使用 .NET Framework 4.x 的系统编译器。以下命令从源码仓库根目录运行，输出目录置于源码之外。使用新的目标路径。`--embed` 可另外构建包含相同 ZIP 的单文件安装器。

```powershell
python -m venv ..\env-build
$py = '..\env-build\Scripts\python.exe'
& $py -m pip install -r requirements-case-build.txt
$env:SOURCE_DATE_EPOCH = '1798416000'
$env:PYTHONHASHSEED = '0'
& $py -B tools\build_case_portable.py ..\build051
& $py -B tools\build_workflow_kit.py ..\build051\FluentAutoCFD-Workflow-0.5.1-portable-x64.zip ..\release051
& $py -B tools\build_skill.py --out-dir ..\release051
$kit = '..\release051\FluentAutoCFD-Workflow-0.5.1-Windows-x64.zip'
& $py -B tools\build_workflow_setup.py $kit
& $py -B tools\build_workflow_setup.py $kit --embed
git bundle create ..\release051\fluent-auto-cfd-0.5.1.bundle feature/skill-core
git bundle verify ..\release051\fluent-auto-cfd-0.5.1.bundle
```

上面的 `SOURCE_DATE_EPOCH` 取本次版本发布日期的 UTC 零点，`PYTHONHASHSEED` 用于稳定打包时标准库的收集顺序。两项仅用于构建，在新的运行终端无需设置。重新构建后应对新制品运行测试、安装与对照，按随包 `验证记录.json` 的字段记录真实结果和 SHA-256。二进制编译环境和构建时间可能影响字节值。`tools/build_handoff.py` 会比对版本、提交、源码清单、安装包与本次验证记录，使用旧记录拼装不同制品会失败。

```powershell
& $py -B tools\build_handoff.py --release-dir ..\release051 --validation ..\validation.json --out-dir ..\delivery051
& $py -B tools\build_handoff.py --verify ..\delivery051\FluentAutoCFD-Workflow-0.5.1-完整交付.zip
```

## 安装器行为

安装器默认在当前用户的本地应用目录建立版本子目录。它先核验 ZIP，再在同一上级目录临时展开，逐文件校验通过才将新目录改为目标名称。遇到已有目录只做检查，文件不同或额外放入其他文件会停止。安装中断时可能留下 `.wf-` 开头的临时目录。安装器不修改注册表或系统 PATH，也不主动启动 Fluent。

需要脚本化安装时，给 `WorkflowSetup.exe` 传入 `--install` 和目标绝对路径。`--verify` 后跟已有路径可校验安装，`--check-kit` 单独校验 ZIP。退出码 0 表示成功，1 表示校验或操作失败，2 表示参数错误。使用 PowerShell 的 `Start-Process -Wait -PassThru` 可以读取退出码。

安装器未进行发行商代码签名。SHA-256 用于核对取得的内容与原交付是否一致。Windows 下也可直接解压便携 ZIP。源码许可与声明见 `LICENSE`、`NOTICE`。随控制台分发的第三方组件见安装目录中的 `AutoCFD/THIRD-PARTY.txt` 和 `AutoCFD/licenses`。
