# ADR 分层改造路线图（M1–M4）

- 基线：1.3.1
- 依据：audit-current-state.md 第 8 节（本地审核存档，不入库）、[target-architecture.md](target-architecture.md)
- 排期原则：**风险升序**。每一阶段结束都必须能出一个可发布的包。

---

## 总览

| 阶段 | 主题 | 风险 | 收益 | 成本 | 可并行 |
| --- | --- | --- | --- | --- | --- |
| M1 | 契约固化 + 状态源收敛 | 低 | 高 | 低 | 部分（互不重叠的文件） |
| M2 | 壳层模块化 | 中 | 高 | 中 | 否（同一 crate） |
| M3 | 协议/服务层收敛 | 中 | 中高 | 中 | 部分（各 compat 文件独立） |
| M4 | Runtime Profile + 模块化安装 | 较高 | 高 | 高 | 否（串行） |

排序理由：M1 只写文档与门禁，不改运行行为，先做可以给后续所有阶段提供验收依据；M2/M3 是纯内部重构，wire 契约不变；M4 触及安装器与分发，必须放在最后，且要有 M1 的验收清单兜底。

---

## M1 契约固化与状态源收敛（低风险）

> 进度（批次 129）：契约文档 ✅、环境变量登记表 + 门禁 ✅、Q7 并发回归 ✅；
> OpenAI SDK 端到端已有用例（`test_audit_server_compat.py` 的 `test_openai_sdk_*`），未重复造。
> 状态源收敛经复核后判定"无需改代码，只需文档固化"：端口/数据目录/Key 的现有优先级已自洽，
> 盲目反转会破坏 `shell.json` 优先语义，故只写入 contracts.md 而未改动实现。

**目标**：把"壳 ↔ 服务 ↔ 数据"的隐式契约写成唯一文档，并用门禁守住；消除端口/数据目录/Key 的多源推导。

**范围**

1. 新增 `open/architecture/contracts.md`：命令行参数、环境变量、健康探针路径、端口推导顺序、`shell.json` → env 映射表、数据目录优先级。内容直接来自本批 5 份文档，不新增结论。
2. `settings.py` 的"不在此收编"例外清单升级为显式登记表（模块级常量 + 单测断言），新增 `ADR_*` 变量必须登记。
3. 清点并修正重复状态源：
   - 端口：桌面只认 `service_port`，容器只认 `ADR_PORT`，探测结果不写回；
   - 数据目录：`shell.json.data_dir` 只负责生成 `ADR_DATA_DIR`，壳自身推导改为读取该环境变量（启动时一次性计算后缓存，见 [lib.rs](../../desktop/src-tauri/src/lib.rs#L969-L992) 现有逻辑）；
   - Key：热通道与 sidecar 注入读同一来源，去掉注释里承认的 shortcut。
4. 验收脚本化：`open/architecture/windows-install-acceptance.md` 的清单转成可勾选记录模板。
5. 补两条缺口测试：OpenAI SDK 端到端（`openai` 指向本地服务，`model="tts-1"`、`voice="alloy"` 断言 200 + 非空音频）；非流式编码线程池的并发回归（并发 8 请求，`/health` 不被阻塞）。

**非目标**：不拆文件、不改 API、不动安装器。

**验收**

- 上述两条测试进入 `tests/`，CI 通过。
- `check_versions.py` / `check_compliance.py` / `check_requirements.py` 全绿。
- 全量 pytest 与基线一致（≥969 passed）。
- 文档中的每条状态源都能在代码里找到唯一实现点。

**风险与回退**：极低。若环境变量登记表导致启动失败，回退为仅告警。

---

## M2 壳层模块化（中风险）

> 进度（批次 130/131）：7 模块全部落地 ✅，单测另拆 `tests.rs`。`lib.rs` 2328 行 → **138 行**（仅装配 + `generate_handler!`）。
> 迁移口径为"原样搬移 + 改可见性"，未改任何逻辑；命令名/参数/返回结构逐字未变。
> `cargo test --locked` 24 passed（与拆前同数），`cargo check` 零告警。
> 侧带项：`update.rs` / `account.rs` / `system.rs` 原本经 `super::` / `crate::` 借用 lib.rs 的
> 私有导入，已改为显式 `crate::<模块>::` 路径，去掉隐式耦合。
> 未执行（用户明确「先不打包」）：安装包体积对比、安装后手工冒烟。

**目标**：把 `lib.rs`（105KB，12 类职责）拆成同 crate 内的 7 个模块，**不换技术方案、不改前端 IPC**。

**范围**

| 新模块 | 从 lib.rs 迁出的内容 |
| --- | --- |
| `config.rs` | `ShellSettings`、`shell_settings_path`、`reload/shell_config`、`env_overrides` |
| `sidecar.rs` | `resolve_runtime`、端口探测、命令行拼装、env 注入、spawn、日志泵/轮转 |
| `lifecycle.rs` | `Phase`、`ServerState`、`wait_healthy`、`supervise`、`kill_current`、孤儿收编 |
| `windows.rs` | 主窗口创建、下载事件、导航、托盘菜单 |
| `system.rs` | 单实例互斥、自启注册表、`open_path`、CPU 兼容检测 |
| `commands.rs` | 30 条 `#[tauri::command]` 的参数解包与转发 |
| `lib.rs` | 只剩 `run()`：装配上述模块 + `generate_handler!` |

约束：

1. 命令名、参数、返回结构**逐字不变**（前端零改动）。
2. `env_overrides` 保持纯函数并沿用现有单测。
3. 每个模块拆完立即 `cargo test --locked`，不攒到最后。
4. 不做异步化改造、不引入 actor/channel 重构。

**验收**

- `cargo test --locked` 通过，测试数量不低于拆前。
- 安装包与本阶段前产物体积差异 < 1%。
- 手工冒烟：启动预热 → 进 pro/easy → 返回启动器 → 托盘退出，四步无异常。
- `lib.rs` 行数 < 300（仅装配）。

**风险与回退**：中等。风险点是 `ServerState` 被命令与守护线程共享，拆分时容易引入锁顺序问题。回退策略：先只拆 `config`/`system`（无共享状态），验证后再拆 `lifecycle`/`sidecar`。

---

## M3 协议层与服务层收敛（中风险）

**目标**：五套 HTTP 面共用一套参数归一与错误外壳，协议文件只剩"编解码 + 语义映射"。

**范围**

1. `param_norm.normalize_params` 已是唯一数值/语言归一入口（v2 与 v3 均调用），本阶段补齐：
   - 错误码映射表集中（`invalid_params` / `unsupported_media` / `profile_not_found` / `payload_too_large` / `busy`），三套协议各自只做外壳转换；
   - 媒体类型白名单与响应头（`Content-Type`）由服务层返回，协议层不重复判断。
2. `native` 与 `console` 共用 `/api/adr/v1` 前缀，增加路由归属注释与启动期冲突断言（同一 method+path 注册两次直接失败）。
3. 缓存治理：`CACHE_VERSION` 已有，补一条"编码参数变更必须 bump 版本"的记录规范（写进 `tts-api-spec.md`）。
4. 流式三路径共用切片参数（`stream_head` / `split_max` / `fragment_interval`），禁止各自读 env。

**非目标**：不合并 v2/v3 路由；不改变任何字段名；不动 OpenAI 默认值。

**验收**

- 三套协议的同一非法参数（如 `top_k=-1`、`text_lang="xx"`）返回结构一致的核心字段（`message` + `code`），外壳各自符合协议。
- 新增路由冲突时服务启动即失败（有单测）。
- 缓存版本变更后旧缓存不再命中（有单测）。
- 全量 pytest 通过，接口契约文档同步更新。

**风险与回退**：中等。错误外壳变动会打破调用方字符串匹配。回退：保留旧 `detail` 字段（当前已保留），只增不改。

**进度（批次 132 / 133）**

- 批次 132（M3-a 错误码与媒体类型收口）：
  - `adr/server/exceptions.py` 新增 `WIRE_CODES` 单点表与 `error_body` / `json_error` / `ws_error` 三个外壳构造器；
  - v2 / v3 WS / native / 中间件（413/422）/ 鉴权 401 全部改引常量，协议文件不再写 `code` 字面量；
  - 媒体类型沿用历史 wire 值 `invalid_params`（语义键 `unsupported_media` 只登记、不换值，调用方字符串匹配零改动）；
  - `SynthesisService.content_type()` 成为 `Content-Type` 唯一出口，`MEDIA_TYPES` 白名单同源；
  - `tts-api-spec.md` §2.4 错误表补齐 + 新增 §2.6 缓存版本与失效规则。
- 批次 133（M3-b 路由断言 + 流式参数门禁）：
  - `native.py` 写明 `/api/adr/v1` 归属（音色档案一等公民接口），`app.create_app()` 末尾调用
    `assert_unique_routes()`：同 `method + path` 重复注册直接 `RuntimeError`；
  - 复核流式切片三参数：`gsv_engine` 只经 `settings.stream_head_chars()` /
    `split_max_chars()` / `fragment_interval_default()` 读取，无协议层裸读 env；新增 AST 门禁锁死该约束；
  - `contracts.md` 新增第 10 节（协议面前缀归属表 + `WIRE_CODES` 单点说明）。
- 门禁：`tests/test_m3_contract.py`（9 条）；顺带修正 M2 模块化后仍指向 `lib.rs` 的 3 条壳层测试与
  `check_compliance.py` 的壳侧扫描路径。
- **未执行**：安装包构建与安装后冒烟（用户明确「先不打包」），留待发布前补跑。

---

## M4 Runtime Profile 与模块化安装（较高风险）

**目标**：落地 [runtime-and-module-spec.md](runtime-and-module-spec.md)，让"装什么、缺什么、能不能跑"由声明驱动。

> **2026-12-28 更新**：M4 已扩展为「单 CPU 基础包 + 积木化安装/模型拉取」（独立双栈 GPU 积木、内置 catalog、
> 数据目录、旧 GPU 树复用、AMD 试点等），详见 [v1.3.2-plan.md](v1.3.2-plan.md)；原「不改 CPU/GPU 双包结构」作废，
> 批次切分以 v1.3.2-plan.md §3 为准。

**范围**

> **进度（M4-a）**：`adr/modules.toml`（core/server-api/tts-core/console 必需 + train/multilang/rvc/diffsinger/updater 可选）、
> `adr/catalog.json`（加速/模型/功能条目骨架，与 `gsv_bootstrap`/`device.GPU_ARCHS` 有一致性测试）、
> `adr/core/{catalog,manifest,modules,data_layout}.py`、`python -m adr doctor --modules`（含 `adr/__main__.py`）、
> `scripts/gen_runtime_manifest.py`（`build_runtime.ps1` Step9 / Dockerfile 接线）、`check_runtime` #15（缺失告警、存在严格校验）、
> `check_requirements` profile 钉版相等断言 + 容器独有包登记 + 核心依赖模块归属、数据目录 `models/` `components/` 与旧数据只读识别。
> 测试：`tests/test_m4_modules.py`（14 条）。未做：重打 runtime/安装包（用户明确正式版前再打）。
>
> **进度（M4-b）**：`adr/_runtime_stack.py`（纯标准库独立双栈：`apply_active_stack` 在 `adr/__init__.py` 先于 torch 挂载
> 已启用 GPU 积木，损坏/缺失自动回退 CPU；本地 `.adrcomp` 原子安装/卸载/激活；旧 GPU 树整树移入数据目录登记为
> `gpu-<channel>/0.0.0-legacy` 不重下）与 `adr/core/components.py` 对外出口；`scripts/build_component.py` 离线积木包
> 制作（catalog 单源、可复现 zip + `.meta.json` sha256），`build_runtime.ps1` Step10 在 `-AllowCuda` 时顺带产出；
> 安装器改唯一基础包口径：`installer.iss` 基础版文案 + 安装前 `CurStepChanged(ssInstall)` 调旧 python 登记旧 GPU 树 +
> 安装后 `ssPostInstall` 跑 `doctor --modules` 自检提示（ISCC 桩载荷编译通过）；`-Gpu`/`-LegacyGpu` 保留为旧三包回退分支。
> 测试：`tests/test_m4b_components.py`（7 条）。未做：真机重打 runtime/安装包与装机验收（正式版收尾）。
>
> **进度（M4-c，2027-01-01 回填）**：`adr/core/component_manager.py`（catalog 状态合并 + GPU 推荐按
> `min_arch` 严格匹配 + 官方积木 Ed25519 强制验签 + `unknown` 来源显式确认 + 多源下载重试/续传残留
> 清理/失败清理 + 激活回滚）、`adr/core/component_worker.py`（独立子进程执行安装，按文件路径加载、
> 不 import torch）、`adr/server/components_api.py`（`/components` 路由，任务忙冲突断言）与控制台页
> `adr/server/static/components.html`（含 i18n、启动器入口接线）；本地离线 `.adrcomp` 导入复用
> `_runtime_stack.install_local_package`（sha256 校验 + staging 原子落盘）；插件 v0 复用同一通道
> （`adr/core/plugins.py` + 官方样例 `adr/data/plugins/sample-prompt-tags`）。
> 测试：`tests/test_m4c_components.py`（24 条：推荐与状态 / 本地包分级与签名 / 多源下载与续传 /
> worker 子进程端到端 / API / 页面接线）。
> 未做：真机 GPU 积木装/卸/切换与损坏回退验证（无真卡，与 M4-b 一致留待发布前）。

1. 新增 `adr/modules.toml` 与 `python -m adr doctor --modules`。
2. 构建脚本生成 `runtime.manifest.json`；`check_runtime.py` 校验清单与模块一致性。
3. `check_requirements.py` 升级为相等断言 + `allowed_drift` 白名单。
4. 安装器读取 `BUILD_VARIANT.txt` 与清单做安装后自检（失败给出明确提示，不回滚安装）。
5. 可选模块降级：缺 `train` / `multilang` / `rvc` 时控制台显示"功能不可用"，而不是请求时报 ImportError。

**非目标（2026-12-28 调整）**：不做远端热更新模型清单；单包与积木化改造范围见 [v1.3.2-plan.md](v1.3.2-plan.md)。

**验收**

- 三种环境（桌面 CPU、桌面 GPU、docker-cpu）`doctor --modules` 全绿。
- 手动移除可选包后服务仍可合成，缺失功能有可读提示。
- 出包门禁能拦住"只在 docker 清单新增包"的漂移。
- 按 `windows-install-acceptance.md` 跑完安装/升级/回滚三张表。

**风险与回退**：较高。清单不一致会导致构建失败。回退：清单校验降级为告警（保留 manifest 生成），安装行为不变。

---

## 批次切分建议

| 批次 | 内容 | 门禁 |
| --- | --- | --- |
| M1-a | 契约文档 + 环境变量登记表 | 纯文档 + 单测 |
| M1-b | 状态源收敛 + 两条缺口测试 | 全量 pytest |
| M2-a | 拆 `config` / `system` | `cargo test` + 冒烟 |
| M2-b | 拆 `sidecar` / `lifecycle` | `cargo test` + 安装包冒烟 |
| M2-c | 拆 `windows` / `commands` | 同上 |
| M3-a | 错误码与媒体类型收口 | 全量 pytest + 协议测试 |
| M3-b | 路由冲突断言 + 流式参数统一 | 全量 pytest |
| M4-a | catalog 骨架 + `modules.toml` + doctor + manifest + 依赖相等断言 + 数据目录布局 | 全量 pytest + 三环境 `doctor --modules` |
| M4-b | `build_runtime` 拆基础包/GPU 积木 + 单包安装器 + 自检 + 旧 GPU 树复用 | 单包安装自检 + 旧包升级不重下 |
| M4-c | 软件内积木管理（GPU 推荐/装/卸/回滚/分级/离线导入）+ 降级提示 | 装/卸 GPU 积木切换与回退验证 |

每条批次单独 commit，内部批次计划文档回填背景/范围/验证/是否打包。

## 待排期（2026-11-28 问题清单复核）

以下两条为复核中确认的架构级问题，本轮只登记、暂不重构（改动面大，且当前无线上症状）。

### A. 引擎抽象双轨：`models/base.py` 接口未被 GSV 引擎接入

- **现状**：`adr/models/base.py:33` 定义了 `BaseEngine` 基类与注册表；`adr/models/gsv_engine.py:705` 的
  `GsvEngine` 以模块级单例直接对外提供合成/预热/状态，既未继承 `BaseEngine`，也未注册。
- **影响**：新增引擎或测试替身无法经注册表替换；调用方只能按引擎分支，接口契约仅存在于文档。
- **建议方案**：先加**薄适配器** `GsvEngineAdapter(BaseEngine)`（只转调现有单例，不改 GSV 内部实现），
  注册为默认引擎；调用方逐步改为 `get_engine()`。回退 = 删除适配器，无数据/协议影响。
- **触发条件**：新增第二套引擎，或需要注入 mock 引擎做集成测试时。
- **2027-01-01 复核**：`adr/models/base.py` 现为训练侧 `BaseBackbone` 抽象（M8.6，含能力位声明与
  REGISTRY 自动注册），本文所述 `BaseEngine` 引擎注册表已不在该文件；`GsvEngine` 仍以模块级单例
  对外、未接入任何引擎抽象/注册表，问题本身成立，落点需按现状重估。

### B. `console.py` 编排过重：HTTP 层直接编排训练、模型与档案

- **现状**：`adr/server/console.py` 的 16 条路由直接编排训练进程、模型目录与音色档案
  （训练启动/收尾、模型导入/删除、预热状态等），路由函数同时承担参数校验、业务流程与状态持久化。
- **影响**：改训练流程必须动 HTTP 文件；路由难单测（需起真实进程）；职责边界随功能继续模糊。
- **建议方案**：沿用 M3 的服务层思路，抽 `adr/services/{training,models,profiles}.py`，HTTP 层只保留
  校验与响应映射。先抽训练（状态机最重、收益最大），再抽模型与档案；每步保持 URL 与字段不变。
- **触发条件**：训练流程再次改动，或需要为训练状态机补单测时。

## 暂不纳入

- 目录大搬迁、引擎层重写（无收益，风险高）。
- 控制器/事件总线式重构（当前命令式链路足够）。
- 前端框架化（控制台四页为原生 JS，重构成本高于收益）。
- 自动数据迁移（用户数据红线，需单独立项）。
