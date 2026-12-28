# Fluent Auto CFD v0.5.1

- Fix plot regeneration on Windows hosts with an 8.3 temporary directory alias. Archive file checks remain strict. The public Skill and Windows kit are rebuilt from the corrected sources.

- Install and verify the Windows workflow per user. Offer a portable archive, direct PowerShell launcher, complete Git branch and a checked offline source handoff.
- Measure complete native cell zones, weighted quantiles, extrema, phase volumes or planar areas, and spatial profiles. Select only out-of-band cells for smaller exports.
- Compare two saved fields by native cell ID after checking geometry, boundary, physics and phase identities. Preserve both inputs and their signed differences.
- Inspect section polygons in a local interactive page. Pick a cell, compare saved values on shared color scales and zoom at true aspect ratio. Inspect plot extrema and row numbers in the original data table. Check all viewer templates in the release kit.
- Plot long monitor tables by zone or operating point. Keep independent sampling times, gaps, per-group statistics and original row numbers.
- Separate directional mass rates and area fractions at each saved field. Track sign changes by native face ID and map sample frequencies without assuming continuous backflow.
- Include verified checkpoints, controls, field ranges, available phase checks, selected surface histories and face directions in one optional extended Excel workbook.
- Extend the Chinese command builder with whole-zone statistics, paired-field changes, custom color limits and detailed export controls.

# Fluent Auto CFD v0.5.0

- Review a first journal without staging large inputs. Pin the plan when solving and verifying. Set an absolute transient end time, preview an adjusted continuation from a verified pause, and verify its parent.
- Follow the owned job in a read-only local dashboard. Show the latest solver observations separately from saved progress and identify stale readings.
- Discover CFF save sequences. Plot selected face zones and their distributions, inspect face IDs offline, cut native cells, extract line profiles and overlay projected streamlines. Compare saved frames using a shared scale.
- Plot filtered columns in named text tables. Preserve missing samples, dense extrema and original row numbers. Export PNG with optional SVG and PDF from the same figure.
- Generate a report, an Excel workbook and optional face histories from one replay. Add physical-time sampling and windowed statistics with coverage and fluctuation RMS.
- Keep the standalone CLI and optional Skill in one version-checked offline kit. Recheck 0.4.0 evidence without extending the native solver validation scope.

# Fluent Auto CFD v0.4.0

- Added `case history` for named face zones, phases and weighted field quantities across a replayed archive or an ordered set of Case/Data pairs. Export CSV and a local HTML plot. Preserve review findings and distinguish gaps from observed time steps.
- Added `case workbook` with a selectable interval in physical steps or steady iterations. Its static Excel tables retain the final point and identify pre-sampling residual excursions. Both exports support offline reconstruction with trusted digests.
- Bounded automatic core recommendations by process affinity where available, including resume. The console and Skill share the same offline commands, no Excel installation required.
- Kept the native solver and scientific validation scope of the earlier release. The workflow ships separately from Studio.

# Fluent Auto CFD v0.3.0

- Added `case probe` for fast metadata and named face zone queries, selected phase or adjacent cell values, directional flow and per-face CSV. Saved probes retain full identity checks.
- Added `case log` for bounded, read-only transcript analysis, recent residual plots and full-history CSV export. Kept solver process status and archive acceptance separate.
- Added `case step-compare` for replaying paired transient archives with explicit checks on source identity, elapsed physical time and confounding changes.
- Reduced memory for field comparisons and avoided loading the unrelated mesh workflow on existing-Case commands. Kept full verification for protected runs.
- Added a self-contained Skill ZIP, offline verification and installation, dependency profiles, and relocatable tools for the mesh workflow. The optional Windows console covers `discover` and `case`.

# Fluent Auto CFD v0.2.2

**2026-12-27 · 本地升级分支**

- 新增 `case phase-audit`，读取已保存的三维两相场，分别统计出口流入、流出、净质量流量和回流面积，防止净流量掩盖局部回流。
- 对可识别的恒系数 Lee 模型按流体单元重新计算蒸发与凝结源项。保留原始超差、最大差异位置及体积积分，并可独立核对零步复开。
- 在求解与离线报告中保留原生场和重建证据，区分原始超差、复开重建与主变量变化。仅调整数值求解设置，保留用户提供的几何、边界与模型。

# Fluent Auto CFD v0.2.1

**2026-12-26 · 本地升级分支**

- 用自建竖直水通道验证 Eulerian/RPI 双核瞬态续算、时间目标继承、独立复开和离线报告。保留原有 VOF/Lee 和单相路径。
- 两相预检识别壁面沸腾开关、有效相间换热与 RPI 的四项闭合模型。缺项时给出原因，避免修改用户提供的物性、几何与边界。
- 在三维检查点上读取原生面热量，核对 RPI 液相、淬冷、蒸发、汽相热流和 Fluent 壁面总量。结果进入诊断 JSON、分区 CSV 与离线报告。用原生饱和温度场参与复核。
- 对日志仍增长却反复收到无效输入提示的受管 Fluent 作业增加保护。保留日志、退出码和进程回收记录。

## Fluent Auto CFD v0.2.0

**2026-12-26 · 本地开发分支 · 尚未联网发布**

- 提供[独立命令行便携包](CASE_PORTABLE.md)的入口、构建脚本和依赖锁定表。Windows x64 解压即可调用 `discover` 与 `case`，沿用源码的参数、JSON 输出及退出码。
- 新增独立 `case` 命令组，支持 Windows 下的现有 Case 预检、Journal 预览、稳态和瞬态续算、局部数值调整、原生独立复开和离线复核。保留原有网格配置与严格 CHT 验收路径。
- 对已启用自动伪时间的 V221 单相无固体 Coupled 稳态 CFF Case，可以有界调整原比例。每段回读原求解方法、长度选项与松弛，单列伪时间曲线。对显式转瞬态的特定 V221 Case，核对初始存盘中可复现的方法转换并锁定后续设置。
- 瞬态可按目标推进时长规划步长、细分和尾步。对已有两相相变模型检查分相流量、体积分数、质量储量和复开差异。发现储量异常时停止后续推进并留存证据。
- 新增可选 `--auto-time`，按已核实的 V221 固定步长 CFF 时长模式和 Data 时钟规划剩余部分，自动启用有界调整。分别标明显式目标、继承目标、预算限制与短试算，保留暂停前的终点和来源，报告增加后续建议。四种原生模式经实际续算和独立复开，原有归档可继续离线重放。
- 按安装位置探测 Fluent，支持明确指定版本、路径和核数。提供运行状态、资源采样、保存暂停、恢复、直接停止与失败诊断。
- 增加离线 HTML、CSV、JSON 和 PNG，包括残差、时间步、分相储量、真实单元切面和面内投影流线。可按输入归档重新计算并核对报告表格。

安装使用见[现有算例操作手册](fluent-auto-cfd/references/existing-case.md)。已验证版本、实测样本和未验证范围见[验证记录](fluent-auto-cfd/references/existing-case-validation.md)。

# Fluent Auto CFD v0.1.0

**2026-12-13 · First public release · Apache-2.0**

Windows CLI and Codex Skill for three-domain conjugate heat transfer with Ansys Fluent 2022 R1. Start with a Fluent mesh and a validated case definition. The release ZIP is the installable Skill. The source tree also contains offline tests and separate PCHE analysis tools.

## 本版可以做什么

- 用 YAML 或 JSON 定义工况，核对网格身份、Zone、材料和适配器范围。通过 V221 Journal/TUI 串行求解，保存 Case/Data，独立复开并核对结果。
- 分别检查残差、物理量稳定性和守恒。支持稳态回归与受限的水铝短瞬态，记录失败现场和检查点。
- 从原生报告提取压降、换热量和能量收支。按适用条件输出传热与阻力指标，提供三网格 GCI 数据交付、离线报告和诊断。
- 支持串行扫描、DOE、敏感性分析、代理预测和候选回算核对。预测与诊断建议不自动触发求解。

## 使用限制

- 原生计算需另备兼容的 V221 Solver、有效授权及匹配网格。公开示例仅含配置，未附研究原档、商业软件或 REFPROP 数据表。5 MPa 氮分支需先用获授权的 REFPROP 9.1 在本机生成并核验模板。
- 完整场读取受 Windows 二进制版本和身份校验限制。离线测试、自动化回归、网格无关性与实验验证应分别报告。
- 本版暂不提供新版 PyFluent 执行、多席并发或 MCP 接入。

下载 `fluent-auto-cfd-v0.1.0.zip` 和同名 `.sha256` 文件，核对 SHA-256 后解压。安装方法见 [README](https://github.com/Snowzjd/fluent-auto-cfd/tree/v0.1.0#installation)。
