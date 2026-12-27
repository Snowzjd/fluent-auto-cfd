# Fluent Auto CFD

Local 0.2.2 branch · [Previous public release](https://github.com/Snowzjd/fluent-auto-cfd/releases/tag/v0.1.0) · [Apache-2.0](LICENSE) · [中文使用说明](#使用说明) · [已有 Case 续算](fluent-auto-cfd/references/existing-case.md)

Run Fluent from a Windows command line, a script or an optional [Codex Skill](fluent-auto-cfd/SKILL.md). The workflow runs independently of the desktop application and requires no AI service. Choose a trusted existing Case with optional restart Data, or use the original three-domain conjugate heat transfer (CHT) mesh workflow. Native runs require your own input, Fluent installation and Solver license.

The new `case` commands inspect Case metadata, create a protected journal, supervise the solve, verify checkpoints, reopen the final fields and export a local HTML report, CSV tables and PNG plots. Native tests used Fluent 2022 R1 Build 10213. Other releases require an explicit experimental opt-in. See the [validation scope](fluent-auto-cfd/references/existing-case-validation.md).

For a transient Case, `--auto-time` reads the active duration setting on supported V221 fixed-step CFF inputs, accounts for the restart clock and plans bounded adaptive work. Review `plan.auto_time.purpose` before solving. A trial or a budget-limited interval can finish without reaching a physical endpoint.

## Installation

For existing Case files, the [Windows x64 console ZIP](CASE_PORTABLE.md) runs `discover` and the full `case` group without a separate Python or desktop installation. Extract the entire archive, keep the runtime directory with the executable and run `.\AutoCFD.exe case --help`. The source checkout below includes all original mesh, study and batch commands.

Use 64-bit Python 3.12 on Windows. From this branch's source checkout, run the following in PowerShell. The commands install the existing-Case dependencies and check the CLI without starting Fluent.

```powershell
python -m pip install -r requirements-case.txt
$cli = 'fluent-auto-cfd/scripts/auto_cfd.py'
python -B $cli case --help
python -B $cli discover
```

For the original mesh-based CHT workflow, the smaller base environment suffices to validate a water–aluminum configuration.

```powershell
python -m pip install -r requirements.txt
$cli = 'fluent-auto-cfd/scripts/auto_cfd.py'
python -B $cli config validate examples/double_pipe_cht.yaml --require-v221
python -B $cli discover
```

### Optional Skill

For the new local branch, keep this checkout and point your automation at `fluent-auto-cfd/scripts/auto_cfd.py`. The Skill instructions live in `fluent-auto-cfd/SKILL.md`. The following historical installation instructions apply only to v0.1.0. That public ZIP predates the `case` commands.

<details>
<summary>Install the v0.1.0 Skill for the original CHT workflow</summary>

Download the [Skill ZIP](https://github.com/Snowzjd/fluent-auto-cfd/releases/download/v0.1.0/fluent-auto-cfd-v0.1.0.zip) and its [checksum](https://github.com/Snowzjd/fluent-auto-cfd/releases/download/v0.1.0/fluent-auto-cfd-v0.1.0.zip.sha256) to the same directory. From that directory, use the Python environment available to Codex.

```powershell
$zip = 'fluent-auto-cfd-v0.1.0.zip'
$expected = ((Get-Content "$zip.sha256" -Raw) -split '\s+')[0]
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected) { throw 'Checksum mismatch' }
$homeDir = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME '.codex' }
$skills = Join-Path $homeDir 'skills'
$skill = Join-Path $skills 'fluent-auto-cfd'
if (Test-Path $skill) { throw 'Review the existing installation before upgrading.' }
Expand-Archive -LiteralPath $zip -DestinationPath $skills
python -m pip install -r "$skill/requirements.txt"
python -B "$skill/scripts/auto_cfd.py" config validate "$skill/examples/double_pipe_cht.yaml" --require-v221
```

Start a new Codex session and ask `$fluent-auto-cfd` to validate your configuration offline. The release ZIP contains a single Skill folder. The GitHub source archive includes the tests and additional analysis scripts. In the installed folder, use `scripts/auto_cfd.py` and `examples/` directly.

</details>

## 使用说明

### 从已有 Case 开始

本地 0.2.2 分支可在新电脑单独安装和使用。新增的 `case phase-audit` 可离线核对三维 VOF/Lee 算例的出口双向流量与传质率，详见[已有算例手册](fluent-auto-cfd/references/existing-case.md)。先安装 `requirements-case.txt`，再用自己的 `.cas` 或 `.cas.h5` 查询算例。可选 `--data` 接受同一算例的配套续算数据。以下命令只读取文件或生成首段 Journal。先复核 `blocked`、输入指纹、相模型、时间目标和数值控制，再决定是否执行 `case solve`。

```powershell
$cli = 'fluent-auto-cfd/scripts/auto_cfd.py'
$cas = '.\inputs\model.cas.h5'
python -B $cli case inspect --case $cas
python -B $cli case preflight --case $cas --cores 2
python -B $cli case plan --case $cas --output '.\runs\preview'
```

已有瞬态 Case 可给 `case preflight`、`case plan` 和 `case solve` 添加 `--auto-time`，省略时长、步数和步长。先在 `plan.auto_time` 核对活动目标、续算时钟和步长来源。`trial` 和 `limited` 分别表示短试算和受预算限制的部分推进。详见[自动规划瞬态时间](fluent-auto-cfd/references/existing-case.md#自动规划瞬态时间)。

[现有算例操作手册](fluent-auto-cfd/references/existing-case.md)包括稳态、按目标时长的瞬态、自适应数值调整、已有流动沸腾模型、状态与资源、保存暂停、停止和恢复、离线复核、绘图与排错。[实测范围](fluent-auto-cfd/references/existing-case-validation.md)记录复开结果和触发储量异常复核的反例。此路径独立保留原模型和边界，计算完成、数值指标及工程验收分别判读。

### 从网格和工况定义开始

从已有 Fluent MSH 或 MSH.H5 开始。网格可来自任意满足输入要求的工具，包括 [Auto Meshing](https://github.com/Snowzjd/auto-meshing)。建模、网格生成与修复由上游负责。本项目可独立运行。

| 要做的事 | 入口与适用条件 |
|---|---|
| 定义工况 | [配置与运行](fluent-auto-cfd/references/execution.md)介绍材料、边界、质量门槛、瞬态和独立复开。[双管示例](fluent-auto-cfd/references/double-pipe.md)说明固定基线。 |
| 分析结果 | [归档复核与工程分析](fluent-auto-cfd/references/analysis.md)涵盖原生报告、守恒、压降、温度、换热和条件 GCI。 |
| 规划多工况 | [批量与预测](fluent-auto-cfd/references/batch.md)涵盖串行调度、DOE、代理预测和候选验证。建议与预测均需独立复核。 |

### 从配置到求解

源码仓库中的 `examples/` 为工况示例。没有附带真实网格、Case/Data 或实验结果。复制示例后，按实际交付重填 SHA-256、单元数、尺寸、端口面积、Zone、流固界面、材料和边界条件，并核对质量与守恒要求。不得直接将示例绑定到无关网格。

```powershell
$cli = 'fluent-auto-cfd/scripts/auto_cfd.py'
$case = '.\work\case.yaml'
$mesh = '.\work\mesh.msh.h5'
$out = '.\runs'
python -B $cli config validate $case --require-v221
if ($LASTEXITCODE -ne 0) { throw 'Invalid case' }
python -B $cli preflight --mesh $mesh --case $case --out-root $out
```

确认预检通过、工况正确、有权使用 Solver 并允许本次计算后，单独执行下列命令。使用可信的本地输入。实际签出许可由运行记录确认。

```powershell
python -B $cli simulate --mesh $mesh --case $case --out-root $out
```

自动化基线为 Windows 上的 V221 Build 10213、Journal/TUI、`3ddp -g -t1`。检查命令退出码及各关卡，使用 `python -B $cli verify $run` 复核已验收的运行目录。重复性检查需要独立冷启动。样例回归不证明网格无关性、实验精度或任意几何适用性。

### 可选能力

- **变物性氮**仅限规定的 5 MPa 等压表和温压包络。公开包不含 REFPROP 数值表。在源码或安装后的 Skill 根目录执行 `python -B tools/prepare_nitrogen.py --refprop-root "<REFPROP 9.1 安装目录>"`，使用自行授权的 Windows x64 安装。再加 `--check` 核验。生成物仅在本地使用，缺表时该分支停止。
- **后处理与分析**按需使用 `requirements-post.txt`。完整场读取还核验 VTK/HDF5 二进制身份，版本号相同也可能无法使用。请保留原生报告，勿跳过二进制校验。独立 GCI、补细及轨迹分析工具位于源码的 `tools/`。
- **后续范围**包括新版 PyFluent 适配、多席并发和 MCP。当前智能诊断按已有证据与规则给出建议，不自动更改物理问题。

## Offline tests

From the source checkout, use a clean environment without local archive overrides. Missing optional fixtures are reported as skips. Tests do not launch Fluent.

```powershell
python -m pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider --tb=short tests -rs
```

Please remove machine names, local paths, license details, proprietary meshes and logs from issue reports. Include the command, a minimal shareable input and the observed error.

See [release notes](CHANGELOG.md) and [third-party notices](NOTICE). Ansys Fluent and NIST REFPROP are separately licensed products.
