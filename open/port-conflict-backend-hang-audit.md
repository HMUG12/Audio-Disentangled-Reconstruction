# 端口冲突导致后端挂、前端卡死 — 定向排查

**状态**：进行中（核心链路已修，剩余项见文末「修复进展」）
**基线**：`3929263`（2026-11-22）
**性质**：定向排查，不是全量审计；只覆盖「端口冲突 → 引擎退出 → 界面卡住」这条链路。

## 结论

壳在启动前会探测端口并自动换端口，所以问题不是「9881 被占而没处理」，而是**探测与 Python 真正 bind 之间存在几十秒空窗**，叠加**多个启动入口并发**、**多开时的进程收编**、**失败后没有可见错误态**，最终表现为「后端死、前端卡、拉不起」。

## 根因

### 1. 探测与 bind 之间的空窗有几十秒，且多入口会并发抢同一端口

- `sidecar.rs:499-512` 用 `TcpListener::bind` 探测端口后立即释放；注释 `:500`、`:505` 认为竞态可忽略。
- 但 uvicorn 要等 `import torch`、`create_app` 与 lifespan 启动（`app.py:226-242`，含 `reap_orphan_train` 和预热线程）之后才 bind。已核实 uvicorn `Server.startup()` 顺序：先 `await lifespan.startup()`（server.py:104-108），再建监听。
- 多个入口会各自探测到「同一个空闲端口」：
  - `retry_prewarm` 没有重入保护（`commands.rs:240-251`）；`prewarm_flow` 只把 `PREWARM_ACTIVE` 置位，不拒绝并发（`lifecycle.rs:156-161`）。
  - `factory_reset` 另起 `prewarm_flow`（`commands.rs:690-693`）。
  - supervise 自动重启与手动启动互相竞争。
  - 随机端口 `free_tcp_port`（`sidecar.rs:506-512`）取自临时端口段，空窗里容易被别的外连占掉。
- 后启动的 sidecar bind 失败后退出；**退出码为 1**（server.py:179-182、config.py:537-539 均为 `logger.error` + `sys.exit(1)`）。`STARTUP_FAILURE = 3`（main.py:43）只在 `server.started` 仍为 False 的其他路径生效，不能当作端口冲突的判据。

### 2. 壳不是单实例，第二个壳会杀掉第一个壳的后端

- `system.rs:111-126` 的互斥体只创建、不检查 `ERROR_ALREADY_EXISTS`；`lib.rs` 也未装 single-instance 插件（Cargo.toml 无该依赖）。
- 第二个壳进入预热会执行 `reap_orphans()`（`lifecycle.rs:440-467`），匹配命令行含 `-m adr.server` 的所有 python 进程，**不判断父进程是否存活**，因此会杀掉另一个壳或手动启动的开发服务。
- 第一个壳的 supervise 随后自动重启，又和第二个壳抢端口，互相打架。开机自启 + 手动点开、或升级后旧壳未退，都会触发。

### 3. 壳判断「后端挂了」太慢；放弃后没有错误页

- `wait_healthy`（`lifecycle.rs:519-537`）只轮询 HTTP，不看子进程是否已退出；sidecar 因 bind 失败几秒内退出后，壳仍白等满 180 秒，期间只显示「引擎加载中…」。
- supervise 连续失败超过 4 次（`failures > MAX_FAILURES`，`lifecycle.rs:336-347`）时只 `update_status` 后 `return`，不导航。
  - 注意：每轮重试前已经 `navigate(loading.html)`（`:350-351`），所以放弃时窗口停在 **loading 页**，而 loading 页有 `__adrStatus`（`loading.html:165`），文案可见——不是停在控制台页。
  - 真正无提示的是**引擎假死**（进程不退出）：`try_wait` 永远为 `None`，运行期没有任何健康监控，页面会一直卡在控制台。
- supervise 重启失败时直接 `return`（`:362`），之后没有任何自动重试。

### 4. 「拉不起」：重启路径不清理，也不排除失败端口

- supervise 重启（`lifecycle.rs:350-363`）与 `launch_blocking`（`sidecar.rs:107-110`）都不调用 `reap_orphans`，重试时也不排除上次失败的端口。
- 重试仍是「先探 9881，被占才随机」，条件不变就会再失败一次。
- `launch_console` 的 `LAUNCH_IN_PROGRESS` 在 `map_err(..)?` 提前返回时不会复位（`commands.rs:68-83`）：启动线程 panic 后，后续进入控制台一律返回「已有控制台启动流程进行中」。

## 修改建议

### 后端（Python）

- **在 `uvicorn` 之前先 bind，并把 socket 交给 Server（Windows 可用）。**
  - **不要用 `uvicorn.run(fd=...)`**：uvicorn 的 fd 分支是 `socket.fromfd(fd, AF_UNIX, SOCK_STREAM)`（config.py:518-519），`fromfd` 仅 Unix，Windows 会失败。
  - 正确做法是用 `Server.run(sockets=[sock])`，预绑定 socket 会被直接复用（server.py:104-193）；预绑定后 uvicorn 不会再自行设置 `SO_REUSEADDR`，因此需要自己设 `SO_EXCLUSIVEADDRUSE`。
  - 重 import（`from adr.server.app import create_app`）要挪到 bind 之后，空窗才会真正归零。

```python
sock = _bind_early(args.addr, args.port)   # bind + listen, SO_EXCLUSIVEADDRUSE
try:
    from adr.server.app import create_app   # 重 import 放这里
    server = uvicorn.Server(uvicorn.Config(create_app(), access_log=access_log))
    server.run(sockets=[sock])
finally:
    sock.close()
```

  - bind 失败时打印固定标记并退出固定码，壳据此识别端口冲突：

```python
except OSError as e:
    print(f"[ADR] PORT_IN_USE {args.addr}:{args.port} {e}", file=sys.stderr, flush=True)
    raise SystemExit(98)
```

- **可选**：`--port-file <path>`，bind 成功后写实际端口，壳读文件而不必再自行探测。
- **`adr/core/doctor.py:416-427`**：自检写死 9881，应改为读实际监听端口（`ADR_PORT` 环境变量或壳传入），否则动态端口下永远误报。

### 壳（Rust）

1. `wait_healthy` 同时监视子进程：`child.try_wait()` 返回 `Some` 立刻失败，并把 `server.log` 末尾几行回传界面。
2. 单实例：优先加 `tauri-plugin-single-instance`；不加依赖则检查 `CreateMutexW` 后的 `GetLastError() == ERROR_ALREADY_EXISTS`。
3. 启动互斥：用一个全局 `static START_LOCK: Mutex<()>` 或 CAS 标志，包住 `prewarm_flow`、`launch_blocking`、supervise 重启；`retry_prewarm` 也要加重入保护。
4. 启动失败自动换端口重试（建议最多 3 次）：失败端口记入黑名单，重试前先 `reap_orphans`，再选端口；Python 返回端口冲突退出码时不计入普通崩溃重启计数。
5. supervise 放弃时必须导航到错误页：`navigate(prewarm.html)` + `eval_prewarm("failed", ...)`，给「重试 / 打开日志目录」入口；重启失败的 `None => return` 同样处理。
6. `LAUNCH_IN_PROGRESS` 改成 RAII 守卫，任何返回路径（含 `?`）都会复位。
7. `reap_orphans` 收窄：只杀父进程已不存在的，或命令行带本壳标记（如 sidecar 启动时加 `--shell-pid <壳 PID>`）。

### 前端

- `loading.html:172-177`：「返回启动器」只在文案含「失败/超时/错误」时出现；建议加 15–20 秒兜底定时器，无论文案如何都亮出返回入口。
- `prewarm.html:797-802`：`retry_prewarm` 是阻塞到预热结束的 invoke，期间按钮隐藏且无取消入口；建议后端改「触发即返回」，前端靠 `__adrPrewarm` 推送更新。
- 控制台页：`pro.html` 没有后端失联提示；`easy.html:458-461`、`call.html:582-585` 已轮询 `/api/adr/v1/health` 并展示启动失败原因，但都没有统一的断线遮罩。建议在共享脚本里对 health 做 3 秒超时轮询，连续 3 次失败弹出「引擎已断开 → 返回启动器」。

## 本地复现与验证

1. **复现冲突**：先 `python -m http.server 9881 --bind 127.0.0.1` 占住，再启动壳，应看到「9881 被占用, 改用端口 N」。
2. **复现空窗抢占**：点「预热重试」后 5 秒内再点一次；或监视 `server.log`，在端口选定后立刻占住该端口。
   - 预期现状：日志出现 uvicorn 的 `error while attempting to bind`，随后 supervise 记录 `pid=... 退出, code=1`，界面停在「引擎加载中」直到 180 秒超时。
3. **复现多开**：连续双击两次壳，预期第二个壳的 `reap` 日志杀掉第一个壳的 sidecar。
4. **修复后验收**：bind 失败 5 秒内给出明确提示；自动换端口重试成功；5 次失败后出现错误页；多开只唤起已有窗口。

## 排查时看哪几处日志

- 壳与 sidecar 合并日志：`<数据目录>\logs\server.log`（新机默认 `%LOCALAPPDATA%\ADR\data\logs`，数据目录在 F 盘等自定义位置时随之变化）。
  - 搜 `error while attempting to bind`、`10048`（端口占用）、`10013`（权限，常见于 Hyper-V 保留段）。
  - 搜 `[server ...] pid=... 退出, code=...` 与 `[reap ...]`。
- Python 应用日志：`<数据目录>\logs\adr.log`。
- 端口占用：`netstat -ano | findstr :9881`；保留段：`netsh int ipv4 show excludedportrange`。
- 多壳/残留：`tasklist | findstr /i "ADR python"`；`Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" | select ProcessId,CommandLine`。

## 覆盖率

- 精读：`sidecar.rs`（512 行）、`lifecycle.rs`（537 行）、`commands.rs`（695 行）、`lib.rs`（168 行）、`adr/server/__main__.py`（231 行）、`app.py:215-265`、`loading.html`（213 行）、`prewarm.html:725-835`、`launcher.html:1280-1350 / 1805-1945`。
- 定向 grep：`system.rs` 互斥体、`windows.rs` 的 `update_status`/`navigate`、`adr/server/static` 的 `__adrStatus` 与 health 轮询、全仓 `9881`。
- 外部资料：uvicorn 0.3x 源码（server.py / config.py / main.py，随 runtime 安装）。
- 未看：`native.py` 的 `/engine/restart` 竞态、`console.py` 孤儿训练回收、`app-shell.js` 完整轮询、`pro/easy/call.html` 断线细节、`config.rs` 的 `service_port`/`env_overrides`。
- 全部为静态阅读，未运行代码；「根因」是推断出的最可能链路，需按上面的复现步骤确认。

## 复核记录（2026-11-28，基于 `3929263`）

已逐条核对源码，以下判断**成立**：空窗竞态与多入口并发；互斥体不判重、无单实例插件；`reap_orphans` 按 `-m adr.server` 全杀；`wait_healthy` 只看 HTTP 180 秒；放弃后只 `update_status`；重启路径不回收孤儿、不排除端口；`LAUNCH_IN_PROGRESS` 在 `?` 提前返回漏复位；doctor 写死 9881。

已修正原稿 4 处：
1. `uvicorn.run(fd=...)` 在 Windows 不可用 → 改 `Server.run(sockets=[sock])`。
2. bind 失败退出码为 **1**，不是 `STARTUP_FAILURE=3`；壳识别需自定义退出码或 stderr 标记。
3. 「放弃后停在控制台页、提示丢失」不准确 → 实际停在 loading 页且文案可见；真正的缺口是运行期假死无监控。
4. 控制台页并非全无提示 → `easy`/`call` 已有 `/health` 轮询，仅 `pro` 缺失统一断线提示。

## 修复进展（2026-11-28）

已改：

- 后端早绑定：`adr/server/__main__.py` 在重 import 前 `bind`，失败打 `[ADR] PORT_IN_USE` 并以 `98` 退出；socket 交给 `Server.run(sockets=[sock])`。
  - 实测：端口被占时 8 秒退出、码 98；正常启动 6 秒 `/health` 返回 200。
- 壳探活同时监视子进程：进程退出立刻失败并取到退出码；`98` 触发换端口重试（最多 3 次），失败端口加入黑名单，成功后退避清空。
- supervise 放弃 / 自动重启失败：导航到 `prewarm.html` 并 `__adrPrewarm("failed", ...)`，用户有重试入口。
- `LAUNCH_IN_PROGRESS` 改为 RAII 守卫（含 `?` 提前返回与 panic 展开都会复位）；`retry_prewarm` 增加预热重入保护。
- `loading.html` 增加 18 秒兜底「返回启动器」按钮。
- `build_installer.ps1 -DryRun` 不再改写版本面（stamp 传 `--dry-run`），避免干跑冲掉显式构建号。

未做（仍建议；2027-01-01 复核更新）：

- 单实例：**已修（2027-01-01 复核）**——未引入 `tauri-plugin-single-instance`，改走判重方案：
  `system.rs:111-132` 在 `CreateMutexW` 后检查 `ERROR_ALREADY_EXISTS`，`lib.rs:91-112` 打包态检测到
  已有实例时激活旧窗口并直接退出，双开不再抢端口/收编。
- `reap_orphans` 收窄到「父进程已退出」或带 `--shell-pid` 标记（未修，`lifecycle.rs:618-649`
  仍按命令行含 `-m adr.server` 全杀）。
- 运行期假死监控：**部分实现**——`commands.rs:416-480` `engine_status()` 在 Ready 下探测
  `/health`，连续 ≥3 次失败才报 `stopped`（查询式，前端主动拉取）；无自动导航/统一断线遮罩，
  `pro.html` 仍缺（`easy`/`call` 已有轮询展示）。
- `doctor.py` 读取实际监听端口（未修，`doctor.py:452-474` 端口自检仍写死 9881，动态端口下误报）。
- `prewarm.html` 重试改非阻塞（未修，`prewarm.html:802-807` 仍为阻塞到预热结束的 invoke）；
  `pro.html` 断线遮罩（未修）。
