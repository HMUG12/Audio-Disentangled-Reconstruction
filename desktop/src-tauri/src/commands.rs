//! Tauri 命令层 (M2 拆分, 批次131): 前端 `window.__TAURI__.core.invoke` 的入口。
//!
//! 从 `lib.rs` 原样迁出, 签名/返回形状逐字不变 (前端零改动)。命令只做参数解包、
//! 门禁校验与转发, 真正的活儿在 `sidecar` / `lifecycle` / `config` / `system`。
//! `account.rs` / `update.rs` 的命令仍留在各自模块, 在 `lib.rs` 统一注册。

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tauri::{AppHandle, Manager, State};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

use crate::account;
use crate::config::{
    adr_data_dir, reload_shell_config, shell_config, shell_settings_path, ShellSettings,
};
use crate::lifecycle::{
    kill_current, prewarm_flow, prewarm_flow_preacquired, proc_log, Phase,
    ServerState, PREWARM_ACTIVE,
};
use crate::sidecar::{
    console_key_query, find_repo_root, launch_blocking, server_log_path,
};
use crate::system::{
    autostart_cmd_value, brand_is_raptor_lake, local_lan_ip, query_cpu_brand, setup_done_flag,
    setup_flag_path, terms_agreed_flag, terms_flag_path,
};
#[cfg(windows)]
use crate::system::{CREATE_NO_WINDOW, RUN_KEY, RUN_VALUE};
use crate::windows::{app_page, navigate, shell_origin_param, update_status};

/// 防重入互斥: UIA 单击也可能双投递 (相隔数秒的两个独立事件, JS 层 launching
/// 挡不住)。两次并发 launch_blocking 会双 spawn 引擎: kill_current 的
/// swap→store 窗口让第二个 kill_current 静默通过, 双 spawn 抢探活, 输家流程
/// 被别人引擎的 200 响应误判成功。Rust 侧 CAS 对一切事件来源免疫。
static LAUNCH_IN_PROGRESS: AtomicBool = AtomicBool::new(false);

/// 复位 `LAUNCH_IN_PROGRESS` 的 RAII 守卫: 落盘即释放。
/// 旧实现只在函数末尾手动 store(false), `spawn_blocking().await.map_err(..)?`
/// 提前返回时会被跳过 — 启动线程 panic 后所有控制台入口永久报"进行中"。
struct LaunchGuard;
impl Drop for LaunchGuard {
    fn drop(&mut self) {
        LAUNCH_IN_PROGRESS.store(false, Ordering::Release);
    }
}

/// 启动指定控制台 (阻塞到探活通过并完成导航, 前端转 loading 态)。
/// expose = 调用模式: 服务监听 0.0.0.0 供局域网调用 (默认仅 127.0.0.1)。
#[tauri::command]
pub(crate) async fn launch_console(
    app: AppHandle,
    mode: String,
    expose: Option<bool>,
    tab: Option<String>,
) -> Result<String, String> {
    if !matches!(mode.as_str(), "pro" | "easy" | "call") {
        return Err(format!("未知控制台模式: {mode}"));
    }
    // 批次101: 本地账号门禁 — 未登录不进控制台 (纯前端遮罩可被绕过, 壳侧兜一道)
    if !account::logged_in() {
        return Err("请先在启动器登录本地账号".into());
    }
    // 审计 S1: 仍用内置默认口令时拒绝进控制台, 强制先改密 (设置页可改)
    if account::using_default_password() {
        return Err("当前仍在使用内置默认口令，请先在「设置 → 账号」修改密码".into());
    }
    // P0 门禁: 条款/首启/预热未完成时不放行控制台, 避免出现半成品界面
    if !terms_agreed_flag() || !setup_done_flag() {
        return Err("请先完成首次启动配置".into());
    }
    if PREWARM_ACTIVE.load(Ordering::Relaxed) {
        return Err("引擎正在预热，请等待完成后进入控制台".into());
    }
    if LAUNCH_IN_PROGRESS
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        // 已有启动流程在跑 (用户从加载页返回后又点了一次): 弹"进行中"错误会让
        // 人以为坏了, 且不知道要等多久。统一送回加载页 — 首个流程探活成功后
        // 会导航进控制台, 两边的目标一致。
        let window = app.get_webview_window("main");
        navigate(&window, &app_page(&window, "loading.html"));
        update_status(&window, "引擎正在启动, 请稍候…");
        return Ok("starting".into());
    }
    // 防重入窗口只需覆盖启动过程本身 (双投递的第二发落在 600ms + 探活窗口内)。
    // 守卫在函数退出 (含 `?` 提前返回 / panic 展开) 时自动复位。
    let _guard = LaunchGuard;
    // 探活最长 180s, 放到阻塞线程池, 避免卡住 async runtime
    let result = tauri::async_runtime::spawn_blocking(move || {
        launch_blocking(app, mode, expose.unwrap_or(false), tab)
    })
    .await
    .map_err(|e| format!("内部任务失败: {e}"))?;
    result
}

/// 控制台热通道健康探测: 最多 3 次 (4s 超时 + 0.5s 间隔, 约 13s 上限)。
///
/// 旧实现只探一次 2s: Python 服务在长任务 (模型预热/合成/训练收尾) 里短暂
/// 饥饿一次就判死, 于是走 `launch_blocking` — 杀掉**仍在工作**的引擎再重启,
/// 界面停在加载页数十秒甚至几分钟, 表现为"进控制台动不动卡死"。
/// 多次重试把偶发抖动与真正挂死区分开。
///
/// 2026-12-05 实测 (dev 引擎, 合成压测 1020 次探针): /health 负载下最大
/// 2052ms — 2s 超时会在真实合成中误杀活跃引擎, 提到 4s。引擎真死时
/// (进程退出) connection refused 立即失败, 冷启动不会被这 3 次重试拖慢。
fn probe_console_health(base: &str) -> Option<(bool, bool)> {
    for i in 0..3 {
        if i > 0 {
            std::thread::sleep(Duration::from_millis(500));
        }
        if let Some(state) = crate::lifecycle::engine_ready_state(base) {
            return Some(state);
        }
    }
    None
}

/// 轻量 JSON GET (可选 X-API-Key, 超时按秒)。查询失败/非 JSON → None。
fn get_json(url: &str, key: &str, timeout_secs: u64) -> Option<serde_json::Value> {
    let mut req = ureq::get(url).timeout(Duration::from_secs(timeout_secs));
    if !key.is_empty() {
        req = req.set("X-API-Key", key);
    }
    let body = req.call().ok()?.into_string().ok()?;
    serde_json::from_str(&body).ok()
}

/// shell.json / 环境变量里的首个 API key (与 Python 侧一致: 逗号分隔取第一个非空)。
/// 便携版首次启动 shell.json 可能还没有 key, 但 sidecar 会继承壳进程的
/// ADR_TTS_API_KEY — 不读 env 会让守卫全部 401, 守卫等于失效。
fn api_key() -> String {
    let raw = shell_config()
        .api_key
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("ADR_TTS_API_KEY").ok())
        .unwrap_or_default();
    raw.split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or_default()
        .to_string()
}

/// 本地训练状态文件 (与 Python `console.py` 的 OUTPUT_DIR 同源)。
/// 便携版: `<exe 旁>/runtime/output/train_state.json`;
/// 开发态: `<仓库根>/output/train_state.json`。
fn train_state_file() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(base) = exe.parent() {
            let runtime = base.join("runtime");
            if runtime.join("python").join("python.exe").is_file() {
                return Some(runtime.join("output").join("train_state.json"));
            }
        }
    }
    find_repo_root().map(|r| r.join("output").join("train_state.json"))
}

/// 读本地训练状态 (Python 每次状态变更原子写入)。文件缺失/损坏 → None。
fn local_train_state() -> Option<String> {
    let body = std::fs::read_to_string(train_state_file()?).ok()?;
    let v: serde_json::Value = serde_json::from_str(&body).ok()?;
    v.get("state")?.as_str().map(str::to_string)
}

/// 本地状态显示正在训练 → Some(中文原因)。
///
/// 2026-12-06 实测事故: 训练收尾/门禁打分把 CPU 打满时, `/train/status` 与
/// `/health` 的 2s 查询都可能超时, 旧守卫据此 fail-open, 重启直接杀掉 sidecar
/// 和训练。状态文件是同步小文件读取, 不受服务负载影响, 作为第一判据。
fn local_train_reason() -> Option<String> {
    match local_train_state().as_deref() {
        Some("running") | Some("starting") => {
            Some("当前正在训练, 请先在控制台停止训练或等待完成".into())
        }
        _ => None,
    }
}

/// 训练进行中 (含排队)? (2026-12-06)
///
/// 训练期间引擎按设计未就绪 (`reset_engine("train")` 把显存让给训练), 但控制台
/// 本身可用 — 专业台训练页能看进度/日志并停止训练。没有这个判断时
/// `enter_console` 会卡在 `navigate_when_engine_ready` 最多 150s 后弹回预热页,
/// 训练多久就进不去控制台多久。
///
/// 只认 running/starting/排队; 查询失败重试一次, 仍失败才按"没训练"处理 —
/// 长任务把服务饿住时误判"空闲"会让控制台走冷启动, 直接杀掉训练进程树。
fn train_active(base: &str) -> bool {
    if let Some(s) = local_train_state() {
        if s == "running" || s == "starting" {
            return true;
        }
    }
    let url = format!("{}/api/adr/v1/train/status", base.trim_end_matches('/'));
    let key = api_key();
    for i in 0..2 {
        if i > 0 {
            std::thread::sleep(Duration::from_millis(600));
        }
        if let Some(v) = get_json(&url, &key, 3) {
            let state = v.get("state").and_then(|s| s.as_str()).unwrap_or("");
            let queued = v.get("queue_depth").and_then(|n| n.as_u64()).unwrap_or(0);
            return state == "running" || state == "starting" || queued > 0;
        }
    }
    false
}

/// 中断性操作前的占用检查 (2026-12-06)。
///
/// 重启/恢复初始/重试预热/安装更新都会杀 sidecar 或退出壳 — 正在跑的训练与
/// 合成会直接丢进度。返回 Some(中文原因) 表示应当拒绝; 服务不可达时返回
/// None (进程已经不在, 不存在可打断的活)。
pub(crate) fn busy_reason(base: &str) -> Option<String> {
    // 1) 本地训练状态文件优先 (同步小文件, 不受服务负载影响)。
    if let Some(reason) = local_train_reason() {
        return Some(reason);
    }
    let key = api_key();
    // 2) HTTP 兜底: 老版本 sidecar 不写状态文件; 队列信息只在内存里。
    // 同步 Tauri 命令跑在主线程: 单次 2s 上限, 正常空闲/进程已死时毫秒级返回,
    // 只有服务活着但被长任务饿住才会走到满超时 (宁可慢一点也不能误杀训练)。
    let train_url = format!("{}/api/adr/v1/train/status", base.trim_end_matches('/'));
    if let Some(v) = get_json(&train_url, &key, 2) {
        let state = v.get("state").and_then(|s| s.as_str()).unwrap_or("");
        let queued = v.get("queue_depth").and_then(|n| n.as_u64()).unwrap_or(0);
        if state == "running" || state == "starting" {
            return Some("当前正在训练, 请先在控制台停止训练或等待完成".into());
        }
        if queued > 0 {
            return Some(format!("当前有 {queued} 个训练任务排队, 请先取消或等待完成"));
        }
    }
    // 3) 合成占用: 合成期间服务正常响应, 重试一次避免瞬时超时误放行。
    let health_url = format!("{}/api/adr/v1/health", base.trim_end_matches('/'));
    for i in 0..2 {
        if i > 0 {
            std::thread::sleep(Duration::from_millis(500));
        }
        if let Some(v) = get_json(&health_url, "", 2) {
            let busy = v.get("synth_busy").and_then(|n| n.as_u64()).unwrap_or(0);
            let queued = v.get("queue_depth").and_then(|n| n.as_u64()).unwrap_or(0);
            if busy > 0 || queued > 0 {
                return Some(format!(
                    "当前有 {busy} 个合成任务正在运行、{queued} 个排队, 请等合成结束后再操作"
                ));
            }
            break;
        }
    }
    None
}

/// 中断性操作的统一守卫: 有训练/合成 → Some(中文原因)。
///
/// base_url 为空 (如刚 factory_reset / 服务未启动) 时仍然检查本地训练状态
/// 文件 — 训练期间被清 base_url 也不能放行重启/重置。
pub(crate) fn interrupt_guard(app: &AppHandle) -> Option<String> {
    let state: State<ServerState> = app.state();
    let base = state.base_url.lock().unwrap_or_else(|e| e.into_inner()).clone();
    match base {
        Some(b) if !b.trim().is_empty() => busy_reason(&b),
        _ => local_train_reason(),
    }
}

/// 进入控制台: pro/easy/call 优先走热通道 (服务常驻且 expose 一致 → 直接导航,
/// 秒进); 服务不可用 / expose 切换 → 回落 launch_console 冷启动。
#[tauri::command]
pub(crate) async fn enter_console(
    app: AppHandle,
    mode: String,
    expose: Option<bool>,
    tab: Option<String>,
) -> Result<String, String> {
    let expose = expose.unwrap_or(false);
    // 快捷跳转白名单: 与 pro.html 页签一致, 非 pro 模式一律忽略
    let tab = tab.filter(|t| matches!(t.as_str(), "ov" | "train" | "tts" | "models"));
    // 批次101: 本地账号门禁 (热通道同样拦)
    if !account::logged_in() {
        return Err("请先在启动器登录本地账号".into());
    }
    // 审计 S1: 默认口令不放行 (与 launch_console 同口径)
    if account::using_default_password() {
        return Err("当前仍在使用内置默认口令，请先在「设置 → 账号」修改密码".into());
    }
    // P0 门禁: 条款 / 首启 / 预热任一项未完成都不放行
    if !terms_agreed_flag() || !setup_done_flag() {
        return Err("请先完成首次启动配置".into());
    }
    if PREWARM_ACTIVE.load(Ordering::Relaxed) {
        return Err("引擎正在预热，请等待完成后进入控制台".into());
    }
    let state: State<ServerState> = app.state();
    let pid = state.pid.load(Ordering::Relaxed);
    let base = state.base_url.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(base) = base {
        // 热通道前提: 守护进程登记的 pid 仍存活 + 监听模式与请求一致。
        // pid==0 表示 supervise 已判定退出: 控制台页由服务自身提供, 探活没有
        // 意义, 直接冷启动 (而不是先卡 5s 再失败)。
        let expose_same = state.expose.load(Ordering::Relaxed) == expose;
        if pid != 0 && expose_same {
            // 探测放阻塞线程池, 不在 async runtime 上同步阻塞
            let b = base.clone();
            let mut probe = tauri::async_runtime::spawn_blocking(move || probe_console_health(&b))
                .await
                .unwrap_or(None);
            let mut training_hint = false;
            if probe.is_none() {
                // 2026-12-06: 3 次 4s 都失败 ≠ 真死 — 训练收尾 (CPU 门禁打分打满
                // 一个核) / 大合成能把 /health 饿到十几秒。再做一次长探活; 引擎
                // 真死时 connection refused 立即返回, 这发不会拖慢冷启动。
                let b2 = base.clone();
                probe = tauri::async_runtime::spawn_blocking(move || {
                    crate::lifecycle::engine_ready_state_timeout(
                        &b2, Duration::from_secs(15))
                })
                .await
                .unwrap_or(None);
                if probe.is_some() {
                    proc_log("console", &format!("{base} 短探活超时, 长探活恢复 → 热通道进入"));
                }
            }
            if probe.is_none() {
                // 探活全失败时最后确认训练状态: 训练/排队中宁可直接导航进控制台
                // (页面会自行轮询), 也不能冷启动 — launch_blocking 会整树杀进程。
                let tb = base.clone();
                training_hint = tauri::async_runtime::spawn_blocking(move || train_active(&tb))
                    .await
                    .unwrap_or(false);
                if training_hint {
                    proc_log("console", "训练/排队中且 /health 无响应 → 直接进入 (不杀进程)");
                    probe = Some((false, false));
                }
            }
            if let Some((engine_ready, _)) = probe {
                let sop = shell_origin_param(&app.get_webview_window("main"));
                let tab_q = match (&mode[..], tab.as_deref()) {
                    ("pro", Some(t)) => format!("&tab={t}"),
                    _ => String::new(),
                };
                let target = match mode.as_str() {
                    "pro" => format!("{base}/pro?desktop=1{sop}{tab_q}"),
                    "easy" => format!("{base}/easy?desktop=1{sop}"),
                    _ => format!("{base}/call?desktop=1{sop}"),
                };
                // 批次66: 导航带 api_key (返回值/托盘提示仍用不含 key 的 target)
                // 安全复审 #2: key 走片段 (#adr_k=), 查询串只留版本缓存破除参数
                // _v: 版本缓存破除 (防覆盖安装后命中 WebView2 旧控制台页缓存)
                let nav_url = format!("{target}&_v={}{}", env!("CARGO_PKG_VERSION"),
                                      console_key_query());
                // 2026-11-28: 只要引擎尚未就绪就不能直接导航 — 服务启动到
                // 预热线程把阶段置为 loading 之间有短暂空窗 (engine_loading
                // 仍为 false), 直接进控制台就是"引擎未加载"。failed 阶段也走
                // 同一入口: 轮询立即看到 failed → 退回预热页并弹报警横幅。
                if !engine_ready && !training_hint {
                    // 训练占用引擎 ≠ 控制台不可用: 训练页要看进度/停止训练,
                    // 合成页会提示"训练占用引擎, 暂不可合成"。直接放行, 不再
                    // 让用户卡在预热页等训练结束。
                    let tb = base.clone();
                    let training = tauri::async_runtime::spawn_blocking(move || train_active(&tb))
                        .await
                        .unwrap_or(false);
                    if training {
                        proc_log("console", "训练进行中, 引擎未就绪但控制台可用 → 直接进入");
                    } else {
                        crate::lifecycle::navigate_when_engine_ready(
                            app.clone(), base.clone(), nav_url);
                        return Ok(target);
                    }
                }
                let window = app.get_webview_window("main");
                navigate(&window, &nav_url);
                return Ok(target);
            }
            proc_log(
                "console",
                &format!("{base} 短/长探活均无响应 (pid={pid}), 判定不可用 → 冷启动"),
            );
        } else {
            proc_log(
                "console",
                &format!("热通道跳过 (pid={pid}, expose 一致={expose_same}) → 冷启动"),
            );
        }
    }
    launch_console(app, mode, Some(expose), tab).await
}

/// launcher.html 每次加载时调用 (含从控制台返回): 更新托盘态。
/// 服务常驻预热 (启动即拉起), 不再杀进程 — pro/easy 返回启动器后可秒进。
/// 远程控制台页 (http://127.0.0.1:P) 不在 capability 授权范围内, 无法走 IPC,
/// 其返回按钮是纯 location 导航回本页, 因此统一由本页 (本地 origin) 收尾。
#[tauri::command]
pub(crate) fn on_launcher_ready(app: AppHandle) {
    let state: State<ServerState> = app.state();
    let tip = if state.phase() == Phase::Ready {
        "ADR Studio — 引擎已预热 (启动器)"
    } else {
        "ADR Studio — 引擎加载中 (启动器)"
    };
    if let Some(t) = app.tray_by_id("adr-tray") {
        let _ = t.set_tooltip(Some(tip));
    }
}

/// 启动器顶栏引擎状态: 未启动 / 加载中 / 已预热。
///
/// 2026-11-28: 仅看壳状态机不够 — 训练会重置 Python 侧引擎 (`engine_reset`),
/// 但壳仍停在 Ready, 界面报"正常"而引擎实际未加载。这里在 Ready 时补一次
/// `/health` 探测: 服务不可达 → stopped; 可达但 engine_ready=false → loading。
///
/// 2026-12-05 掉线误报修复: 合成压测实测 /health 负载下最大 2052ms (GIL/
/// CUDA 争用), 旧实现单次 1.5s 超时就把 phase 打成 "stopped" → 启动器弹
/// 「引擎已离线」。现在:
///   - 探测超时 1.5s → 3s;
///   - **连续失败 ≥3 次**才报 stopped (约 4.5s+ 持续不可达), 单次抖动保持
///     原状态; 任一次成功即清零。引擎真死 (connection refused) 也是秒级
///     失败, 3 轮 ≈ 4.5s, 与前端 5s 掉线防抖节奏一致, 不会拖慢真实掉线的
///     提示。
static HEALTH_FAILS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[tauri::command]
pub(crate) async fn engine_status(app: AppHandle) -> serde_json::Value {
    let (phase, base) = {
        let state: State<ServerState> = app.state();
        let phase = match state.phase() {
            Phase::Stopped => "stopped",
            Phase::Starting | Phase::Prewarming => "loading",
            Phase::Ready => "ready",
        };
        let base = state.base_url.lock().unwrap_or_else(|e| e.into_inner()).clone();
        (phase, base)
    };
    if phase != "ready" {
        HEALTH_FAILS.store(0, Ordering::Relaxed);
        return serde_json::json!({ "phase": phase });
    }
    let Some(base) = base else {
        return serde_json::json!({ "phase": "stopped" });
    };
    let url = format!("{}/api/adr/v1/health", base.trim_end_matches('/'));
    let probe: Option<bool> = tauri::async_runtime::spawn_blocking(move || {
        let resp = ureq::get(&url).timeout(Duration::from_millis(3000)).call().ok()?;
        let body = resp.into_string().unwrap_or_default();
        // 老版本 /health 没有 engine_ready 字段 → 视为就绪 (保持原行为)
        Some(
            serde_json::from_str::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| v.get("engine_ready").and_then(|x| x.as_bool()))
                .unwrap_or(true),
        )
    })
    .await
    .unwrap_or(None);
    let phase = match probe {
        Some(true) => {
            HEALTH_FAILS.store(0, Ordering::Relaxed);
            "ready"
        }
        Some(false) => {
            HEALTH_FAILS.store(0, Ordering::Relaxed);
            "loading" // 服务在, 引擎被重置/预热中
        }
        None => {
            // 2026-12-05: 连续 3 次探测失败才判 stopped; 前两次保持 ready,
            // 消掉合成/训练负载下偶发的探活抖动 (实测最大 2052ms)。
            let fails = HEALTH_FAILS.fetch_add(1, Ordering::Relaxed) + 1;
            if fails >= 3 { "stopped" } else { "ready" }
        }
    };
    serde_json::json!({ "phase": phase })
}

/// 启动器仪表盘数据: 壳侧代取 `/system/stats` (带 shell.json 的 API Key)。
/// 页面直接 fetch 会受 CSP / CORS / 鉴权配置影响 (用户实测链路不刷新),
/// 走 IPC + 壳内 HTTP 与预热轮询同一通道, 稳定可达。
#[tauri::command]
pub(crate) async fn engine_stats(app: AppHandle) -> Result<serde_json::Value, String> {
    let base = {
        let state: State<ServerState> = app.state();
        let v = state.base_url.lock().unwrap_or_else(|e| e.into_inner()).clone();
        v
    }
    .ok_or_else(|| "引擎未就绪".to_string())?;
    let url = format!("{}/api/adr/v1/system/stats", base.trim_end_matches('/'));
    let key = shell_config()
        .api_key
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or_default()
        .to_string();
    tauri::async_runtime::spawn_blocking(move || {
        let mut req = ureq::get(&url).timeout(Duration::from_secs(2));
        if !key.is_empty() {
            req = req.set("X-API-Key", &key);
        }
        let body = req
            .call()
            .map_err(|e| format!("stats 请求失败: {e}"))?
            .into_string()
            .map_err(|e| format!("读取 stats 失败: {e}"))?;
        serde_json::from_str::<serde_json::Value>(&body)
            .map_err(|e| format!("解析 stats 失败: {e}"))
    })
    .await
    .map_err(|e| format!("内部任务失败: {e}"))?
}

/// 用户强制放行 (预热页失败/超时的「仍要进入」): 跳启动器, 引擎继续后台加载。
#[tauri::command]
pub(crate) fn skip_prewarm(app: AppHandle) {
    // 批次61: 条款门禁 — 未同意首启条款时「仍要进入」不放行 (条款视图下该按钮
    // 本就不可达, 此处为纯防御兜底, 防止未来 UI 变动绕过条款流)。
    if !terms_agreed_flag() {
        return;
    }
    // 批次101: 首启配置门禁 — 未完成首启配置时同样不放行 (配置项需在引擎
    // 启动前落定: 设备走向 / 线程上限 / 数据目录都是 sidecar 启动时的环境注入)。
    if !setup_done_flag() {
        return;
    }
    // 批次102: 本机账号登录门禁 — 未登录不放行 (登录已前移到预热页首屏,
    // 「仍要进入」是引擎失败时的兜底, 同样不能绕过登录)。
    if !account::logged_in() {
        return;
    }
    let state: State<ServerState> = app.state();
    // 服务确实在跑 (pid != 0) 才标 Ready (批次40): 服务已被杀/从未启动时
    // 标 Ready 会谎报就绪 (launcher 顶栏/托盘显示失真); 导航保留 —
    // launcher 里 enter_console 按 base_url+探活自行冷启动兜底。
    if state.pid.load(Ordering::Relaxed) != 0 {
        state.set_phase(Phase::Ready);
    }
    let window = app.get_webview_window("main");
    navigate(&window, &app_page(&window, "launcher.html"));
}

/// 预热页「重试」: 杀现服务重新走完整预热流程。
#[tauri::command]
pub(crate) fn retry_prewarm(app: AppHandle) -> Result<(), String> {
    // 2026-12-06: 重试 = 杀现服务重起 — 训练/合成在跑时拒绝, 否则直接丢进度。
    if let Some(reason) = interrupt_guard(&app) {
        return Err(reason);
    }
    // 重入保护: 预热流程可能持续数分钟, 连点两次会并发起两个 sidecar
    // 抢同一端口 (端口冲突的典型来源之一)。
    if PREWARM_ACTIVE.swap(true, Ordering::Relaxed) {
        return Err("引擎正在预热，请等待完成".into());
    }
    // 立即返回: 预热可能持续数分钟, 命令一直 await 会让调用方长时间"转圈"、
    // 拿不到即时反馈。流程在后台线程跑, 进度由 prewarm 页轮询显示。
    // PREWARM_ACTIVE 已置位, 流程结束 (含 panic) 由 PrewarmFlag 复位。
    std::thread::spawn(move || {
        let state: State<ServerState> = app.state();
        kill_current(&state); // 置 Stopped (批次37 状态机), 预热流程内再转 Starting
        let window = app.get_webview_window("main");
        navigate(&window, &app_page(&window, "prewarm.html"));
        std::thread::sleep(Duration::from_millis(600));
        // 标记已在上面 swap 置位: 用 preacquired 变体执行预热体, 避免被
        // prewarm_flow 自身的判重挡掉 (批次132)。
        prewarm_flow_preacquired(app);
    });
    Ok(())
}

/// 整软件重启 (发布版): 退出当前进程并重新拉起自身 — 环境变量、页面资源
/// 全部重新加载, 比"只重启后台服务"更彻底, 也省掉两套重启路径的差异。
///
/// 开发模式返回 "dev" 而不是重启: `npm run dev` 的页面来自 vite dev server,
/// 重启后的新进程会脱离 tauri-cli 管理, vite 随之退出, 页面加载失败。前端
/// 收到 "dev" 后退回 retry_prewarm (只重启 sidecar), 保证开发实例可用。
#[tauri::command]
pub(crate) fn restart_app(app: AppHandle) -> Result<String, String> {
    // 2026-12-06: 重启会杀 sidecar / 退出壳 — 训练或合成在跑时拒绝。
    if let Some(reason) = interrupt_guard(&app) {
        return Err(reason);
    }
    if cfg!(debug_assertions) {
        return Ok("dev".into());
    }
    // 先杀掉 sidecar: 新进程会自己拉起, 残留旧进程会抢同一端口。
    {
        let state: State<ServerState> = app.state();
        kill_current(&state);
    }
    app.restart(); // 拉起新进程后 exit, 不返回
}

/// loading 页「返回启动器」按钮: 导航回 launcher (批次28 复审 P1,
/// 逻辑对齐托盘 home 菜单项)。未注册时 invoke 会 rejected, 前端需自行 catch 兜底。
///
/// 2026-11-28: 不再杀服务 — 训练/引擎重载期间点「返回启动器」会把 python
/// 一起杀掉 (表现: 后端直接崩坏、训练中断、通知无反应)。服务本就常驻预热,
/// 回启动器只换页面, 引擎继续在后台加载完成。
#[tauri::command]
pub(crate) fn back_to_launcher(app: AppHandle) -> Result<(), String> {
    // P0 门禁: 首启 / 登录 / 预热未完成时不允许回启动器 (避免跳过引导与半成品导航)
    if !terms_agreed_flag() || !setup_done_flag() || !account::logged_in() {
        return Err("首次配置尚未完成，请先完成引导".into());
    }
    let window = app.get_webview_window("main");
    navigate(&window, &app_page(&window, "launcher.html"));
    Ok(())
}

/// 批次102: 登录成功后进启动器。
/// 用途: 登录已前移到预热页首屏 (壳启动即弹), 但预热流程 (prewarm_flow)
/// 只在"本次启动里"守登录门禁 — 登出后从预热页重新登录时, 该流程早已结束,
/// 需要本命令在登录成功后主动导航到启动器。三道门禁 (条款 / 首启配置 / 登录)
/// 与 prewarm_flow 保持同口径。
#[tauri::command]
pub(crate) fn enter_launcher(app: AppHandle) -> Result<(), String> {
    if !terms_agreed_flag() {
        return Err("请先同意使用条款".into());
    }
    if !setup_done_flag() {
        return Err("请先完成首次启动配置".into());
    }
    if !account::logged_in() {
        return Err("请先登录本机账号".into());
    }
    // 预热流程仍在跑 (引擎就绪后守登录门禁) → 由它统一导航, 这里不再跳一次。
    if PREWARM_ACTIVE.load(Ordering::Relaxed) {
        return Ok(());
    }
    let window = app.get_webview_window("main");
    navigate(&window, &app_page(&window, "launcher.html"));
    Ok(())
}

/// GSV 必需权重 (与 adr/core/doctor.py _GSV_REQUIRED 同口径)。
const GSV_REQUIRED: [&str; 6] = [
    "gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
    "gsv-v2final-pretrained/s2G2333k.pth",
    "chinese-hubert-base/pytorch_model.bin",
    "chinese-roberta-wwm-ext-large/pytorch_model.bin",
    "chinese-roberta-wwm-ext-large/tokenizer.json",
    "sv/pretrained_eres2netv2w24s4ep4.ckpt",
];

/// 权重根目录: 便携态 = <exe旁>/runtime, 开发态 = 仓库根 (adr/cli.py 标记)。
fn models_root() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(base) = exe.parent() {
            let rt = base.join("runtime");
            if rt.join("third_party").is_dir() {
                return Some(rt);
            }
        }
    }
    find_repo_root()
}

/// 批次102: 首启向导 ⑨ 检查模型 — 只查本地文件是否存在, 不联网不下载。
#[tauri::command]
pub(crate) fn check_models() -> serde_json::Value {
    let dir = models_root().map(|b| {
        b.join("third_party")
            .join("gpt_sovits")
            .join("GPT_SoVITS")
            .join("pretrained_models")
    });
    let missing: Vec<String> = match dir.as_ref() {
        Some(d) => GSV_REQUIRED
            .iter()
            .filter(|f| !d.join(f).is_file())
            .map(|f| f.to_string())
            .collect(),
        None => GSV_REQUIRED.iter().map(|f| f.to_string()).collect(),
    };
    serde_json::json!({
        "dir": dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default(),
        "found": GSV_REQUIRED.len() - missing.len(),
        "total": GSV_REQUIRED.len(),
        "missing": missing,
        "ready": missing.is_empty(),
    })
}

// ---------------------------------------------------------------------------
// 设置中心命令 (批次48): launcher.html 设置模态框经 invoke 调用
// ---------------------------------------------------------------------------

/// 读取设置 (进程内缓存, 启动时已从盘加载)。
#[tauri::command]
pub(crate) fn load_shell_settings() -> ShellSettings {
    shell_config()
}

/// 保存设置: 写 %LOCALAPPDATA%\ADR\shell.json + 刷新缓存。
/// 环境变量注入在下次 sidecar 启动时生效 (前端提示"重启引擎后生效")。
#[tauri::command]
pub(crate) fn save_shell_settings(settings: ShellSettings) -> Result<(), String> {
    let path = shell_settings_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("创建配置目录失败: {e}"))?;
    }
    // 敏感字段 (api_key) 落盘加密: Windows 下 DPAPI 绑定当前用户, 不写明文
    let mut disk = settings.clone();
    if let Some(k) = disk.api_key.as_deref() {
        let t = k.trim();
        if !t.is_empty() {
            disk.api_key = Some(crate::config::seal_secret(t));
        }
    }
    let body = serde_json::to_string_pretty(&disk).map_err(|e| e.to_string())?;
    // 批次132: 原子写 (同目录 .tmp + rename) — 直写时断电/崩溃会留下半截
    // JSON, 下次启动 reload_shell_config 解析失败回落默认值 = 设置全丢。
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, body).map_err(|e| format!("写入 shell.json 失败: {e}"))?;
    std::fs::rename(&tmp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("替换 shell.json 失败: {e}")
    })?;
    reload_shell_config();
    proc_log("settings", &format!("shell.json 已保存: {}", path.display()));
    Ok(())
}

/// 局域网调用信息: 出口 IP + 当前服务地址 + 本次 expose 状态。
/// 还批次 45 Review 的债: key 输入框旁展示 LAN IP:端口与可复制完整 URL。
#[tauri::command]
pub(crate) fn lan_info(app: AppHandle) -> serde_json::Value {
    let state: State<ServerState> = app.state();
    serde_json::json!({
        "ip": local_lan_ip().unwrap_or_default(),
        "url": state.base_url.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        "expose": state.expose.load(Ordering::Relaxed),
    })
}

/// 壳常用路径 (设置页展示 + 打开按钮数据源)。
#[tauri::command]
pub(crate) fn app_paths() -> serde_json::Value {
    serde_json::json!({
        "data_dir": adr_data_dir().map(|p| p.to_string_lossy().into_owned()),
        "log_dir": server_log_path().parent().map(|p| p.to_string_lossy().into_owned()),
        "shell_json": shell_settings_path().to_string_lossy(),
    })
}

/// 开机自启状态 (HKCU Run 注册表查询; 非 Windows 恒 false)。
#[tauri::command]
#[cfg(windows)]
pub(crate) fn autostart_get() -> bool {
    let mut cmd = Command::new("reg");
    cmd.args(["query", RUN_KEY, "/v", RUN_VALUE]);
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[tauri::command]
#[cfg(not(windows))]
pub(crate) fn autostart_get() -> bool {
    false
}

/// 开/关开机自启: reg add / delete HKCU Run 键, 值为壳 exe 全路径。
#[tauri::command]
#[cfg(windows)]
pub(crate) fn autostart_set(enable: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("解析 exe 路径失败: {e}"))?;
    let mut cmd = Command::new("reg");
    if enable {
        cmd.args([
            "add", RUN_KEY, "/v", RUN_VALUE, "/t", "REG_SZ",
            "/d", &autostart_cmd_value(&exe), "/f",
        ]);
    } else {
        cmd.args(["delete", RUN_KEY, "/v", RUN_VALUE, "/f"]);
    }
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd.output().map_err(|e| format!("reg.exe 执行失败: {e}"))?;
    if !out.status.success() {
        // delete 时键不存在也算成功 (幂等)
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !enable && stderr.contains("unable to find") {
            return Ok(());
        }
        return Err(format!("注册表操作失败: {}", stderr.trim()));
    }
    proc_log("settings", &format!("开机自启 → {enable}"));
    Ok(())
}

#[tauri::command]
#[cfg(not(windows))]
pub(crate) fn autostart_set(_enable: bool) -> Result<(), String> {
    Err("仅支持 Windows".into())
}

/// 用系统默认程序打开目标: 目录 (日志/数据/配置) 或 HTTPS 链接 (Releases 页)。
/// 批次116 (审计 R5-LIB-01): 收紧信任边界 —— URL 只放行 https; 本地目标只放行
/// 已存在的**目录**。原先 https/http 与任意存在的文件都放行, 前端一旦被注入
/// (见 R5-FE-01) 就能借壳执行任意本地可执行文件 (`open::that` 对 .exe 是直接运行)。
#[tauri::command]
pub(crate) fn open_path(path: String) -> Result<(), String> {
    let target = path.trim();
    if target.starts_with("https://") {
        return open::that(target).map_err(|e| format!("打开失败: {e}"));
    }
    if target.contains("://") {
        return Err("仅支持 https 链接".into());
    }
    let p = PathBuf::from(target);
    if !p.is_dir() {
        return Err(format!("路径不存在或不是目录: {target}"));
    }
    open::that(&p).map_err(|e| format!("打开失败: {e}"))
}

/// 左栏「使用文档」/ 快捷条: 读取本地 Markdown, 由启动器内置文档抽屉渲染
/// (不再调用系统程序打开文件)。路径由壳侧解析 (前端不可传任意路径);
/// kind 白名单与控制台文档中心 `/api/adr/v1/docs` 的 `DOC_CATALOG` 完全一致。
#[tauri::command]
pub(crate) fn read_docs(kind: Option<String>, lang: Option<String>) -> Result<String, String> {
    let en = lang
        .as_deref()
        .map(|s| s.trim().eq_ignore_ascii_case("en"))
        .unwrap_or(false);
    let rel = match kind.as_deref().unwrap_or("guide") {
        "quickstart" => {
            if en { "docs/en/quickstart.md" } else { "README.md" }
        }
        "guide" => {
            if en { "docs/en/guide.md" } else { "docs/guide.md" }
        }
        // faq 是启动器早期入口, 与 troubleshooting 同篇
        "troubleshooting" | "faq" => {
            if en { "docs/en/troubleshooting.md" } else { "docs/troubleshooting.md" }
        }
        "api" => {
            if en { "docs/en/tts-api-spec.md" } else { "docs/tts-api-spec.md" }
        }
        other => return Err(format!("未知文档: {other}")),
    };
    let root = find_repo_root()
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            let base = exe.parent()?.to_path_buf();
            if base.join("docs").is_dir() { Some(base) } else { None }
        })
        .ok_or("未找到本地文档目录 (仅开发版/随附 docs 的安装版提供)")?;
    std::fs::read_to_string(root.join(rel)).map_err(|e| format!("读取文档失败: {e}"))
}

/// CPU 自动兼容检测结果 (批次57): launcher 在勾选框旁提示"已自动启用"。
/// 纯查询不落日志 (cpu_auto_compat 起引擎时已留档)。
#[tauri::command]
pub(crate) fn cpu_compat_auto() -> bool {
    query_cpu_brand().map(|b| brand_is_raptor_lake(&b)).unwrap_or(false)
}

/// 前端查询: 是否已同意首启条款 (prewarm.html 加载时调用, 决定展示条款页还是步骤流)。
#[tauri::command]
pub(crate) fn terms_agreed() -> bool {
    terms_agreed_flag()
}

/// 前端「同意」: 写标记文件 (内容含毫秒时间戳, 便于审计追溯)。
#[tauri::command]
pub(crate) fn agree_terms() -> Result<(), String> {
    let p = terms_flag_path()
        .ok_or_else(|| "数据目录不可用, 无法记录条款同意状态".to_string())?;
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    std::fs::write(&p, format!("agreed_at={ts}\n"))
        .map_err(|e| format!("写入条款标记失败: {e}"))
}

/// 前端「拒绝」: 落日志留痕后退出 (禁止性条款, 拒绝即不可用)。
#[tauri::command]
pub(crate) fn reject_terms(app: AppHandle) {
    proc_log("terms", "用户拒绝使用条款, 应用退出");
    app.exit(0);
}

/// 前端查询: 首启配置是否已完成 (prewarm.html 据此决定展示向导还是步骤流)。
#[tauri::command]
pub(crate) fn setup_done() -> bool {
    setup_done_flag()
}

/// 前端「保存并继续」/「跳过使用默认」: 写完成标记 (内容含毫秒时间戳)。
#[tauri::command]
pub(crate) fn complete_setup() -> Result<(), String> {
    let p = setup_flag_path()
        .ok_or_else(|| "数据目录不可用, 无法记录首启配置状态".to_string())?;
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    std::fs::write(&p, format!("done_at={ts}\n"))
        .map_err(|e| format!("写入首启配置标记失败: {e}"))
}

/// 扫 PATH 找可执行文件 (只认 PATH 里的显式目录并回绝对路径, 避免被 cwd 劫持)。
fn find_on_path(exe: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let cand = dir.join(exe);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// 便携运行时目录 (exe 旁的 runtime/); 不存在 → None。
fn portable_runtime() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?.join("runtime");
    if dir.is_dir() { Some(dir) } else { None }
}

/// P0: 首启环境自检 (纯本地, 不联网)。前端据此展示通过/告警项。
///
/// 解析顺序与 `sidecar::resolve_runtime` / `adr/server/audio_codec.py` 保持一致:
/// 便携运行时优先, 开发态 (有仓库根) 才回退 `ADR_DESKTOP_PYTHON` / `.venv` /
/// PATH 里的系统 Python 与 ffmpeg — 避免开发环境实际可用却误报为 X。
///
/// 环境自检 (同步做 PATH 扫描 + 可能拉起 nvidia-smi, 耗时可达数秒)。
/// 2026-11-28: 改 async + 阻塞线程池 — 命令行同步版会占住 UI 线程,
/// 点「环境自检」时整窗短暂无响应。
#[tauri::command]
pub(crate) async fn env_check() -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(env_check_blocking)
        .await
        .unwrap_or_else(|e| {
            serde_json::json!({
                "checks": [{"id": "internal", "name": "自检", "ok": false,
                            "detail": format!("自检任务失败: {e}"), "required": true}],
                "ready": false,
            })
        })
}

fn env_check_blocking() -> serde_json::Value {
    let repo = find_repo_root();
    let rt = portable_runtime();

    // Python: 便携 → 显式指定 → 仓库 .venv → PATH (仅开发态)
    let py: Option<(PathBuf, &str)> = rt
        .as_ref()
        .map(|r| (r.join("python").join("python.exe"), "便携运行时"))
        .filter(|(p, _)| p.is_file())
        .or_else(|| {
            let p = std::env::var("ADR_DESKTOP_PYTHON").ok()?;
            let p = PathBuf::from(p.trim());
            if p.is_file() { Some((p, "指定解释器")) } else { None }
        })
        .or_else(|| {
            let p = repo.as_ref()?.join(".venv").join("Scripts").join("python.exe");
            if p.is_file() { Some((p, "项目虚拟环境")) } else { None }
        })
        .or_else(|| {
            // 打包态无仓库根 → 不回落 PATH (与 sidecar 同口径)
            repo.as_ref()?;
            find_on_path("python.exe").map(|p| (p, "系统 Python"))
        });

    // ffmpeg / ffprobe: 便携 → 仓库 third_party → PATH
    let tool = |name: &str| -> Option<PathBuf> {
        rt.as_ref()
            .map(|r| r.join("bin").join(name))
            .filter(|p| p.is_file())
            .or_else(|| {
                let p = repo.as_ref()?.join("third_party").join("gpt_sovits").join(name);
                if p.is_file() { Some(p) } else { None }
            })
            .or_else(|| find_on_path(name))
    };
    let ff = tool("ffmpeg.exe");
    let fp = tool("ffprobe.exe");
    let ff_detail = match &ff {
        Some(p) if fp.is_none() => format!("{} (缺少 ffprobe, 部分格式切片不可用)", p.display()),
        Some(p) => p.display().to_string(),
        None => "未找到内置或 PATH 中的 ffmpeg".into(),
    };

    let models = check_models();
    let data = adr_data_dir();
    let data_ok = data.as_ref().map(|d| {
        std::fs::create_dir_all(d).is_ok()
            && std::fs::write(d.join(".write_check"), b"ok")
                .map(|_| std::fs::remove_file(d.join(".write_check")).is_ok())
                .unwrap_or(false)
    }).unwrap_or(false);
    let gpu = crate::update::has_nvidia_gpu();

    let checks = serde_json::json!([
        {"id": "python", "name": "Python 运行时", "ok": py.is_some(),
         "detail": py.as_ref()
             .map(|(p, src)| format!("{src} · {}", p.display()))
             .unwrap_or_else(|| "未找到便携运行时或系统 Python".into()),
         "required": true},
        {"id": "ffmpeg", "name": "ffmpeg", "ok": ff.is_some(),
         "detail": ff_detail,
         "required": true},
        {"id": "models", "name": "底模权重", "ok": models["ready"].as_bool().unwrap_or(false),
         "detail": format!("{}/{} 已就位", models["found"], models["total"]),
         "required": false},
        {"id": "data", "name": "数据目录可写", "ok": data_ok,
         "detail": data.map(|d| d.display().to_string()).unwrap_or_else(|| "数据目录不可用".into()),
         "required": true},
        {"id": "gpu", "name": "NVIDIA 显卡", "ok": gpu,
         "detail": if gpu {
             "已检测到（是否启用 CUDA 以引擎自检为准）".into()
         } else { "未检测到，将使用 CPU".to_string() },
         "required": false},
    ]);
    let ready = checks.as_array().map(|a| a.iter().all(|c| {
        c["ok"].as_bool().unwrap_or(false) || !c["required"].as_bool().unwrap_or(true)
    })).unwrap_or(false);
    serde_json::json!({"checks": checks, "ready": ready})
}

/// P0: 恢复初始状态 — 清空设置与引导标记, 保留模型 / 声音档案 / 训练产物 / 日志。
#[tauri::command]
pub(crate) fn factory_reset(app: AppHandle) -> Result<(), String> {
    // 2026-12-06: 恢复初始会杀 sidecar 并清空状态 — 训练/合成在跑时拒绝。
    // 必须放在清 base_url 之前, 否则守卫自己查不到服务。
    if let Some(reason) = interrupt_guard(&app) {
        return Err(reason);
    }
    {
        let state: State<ServerState> = app.state();
        *state.base_url.lock().unwrap_or_else(|e| e.into_inner()) = None;
        state.set_phase(Phase::Stopped);
    }

    // 首启标记 + 设置文件; 条款标记与本地账号保留 (避免重复同意/丢失账号)
    if let Some(p) = setup_flag_path() {
        let _ = std::fs::remove_file(p);
    }
    if let Some(d) = adr_data_dir() {
        let _ = std::fs::remove_file(d.join("settings.json"));
    }
    let _ = std::fs::remove_file(shell_settings_path());
    reload_shell_config();

    if let Some(t) = app.tray_by_id("adr-tray") {
        let _ = t.set_tooltip(Some("ADR Studio — 已恢复初始设置"));
    }
    let window = app.get_webview_window("main");
    navigate(&window, &app_page(&window, "prewarm.html"));
    // 重新走一遍预热流程 (它会先等首启完成, 再拉起引擎)。
    // 批次132: 杀进程与起流程必须在**同一条**后台线程里按序执行 —
    // 旧实现 kill 线程与新预热线程并发, kill 可能晚于新 sidecar 写 pid
    // 而把它杀掉; 且旧预热流程结束后 PrewarmFlag 会清掉新流程的标记。
    let h = app.clone();
    std::thread::spawn(move || {
        {
            let state: State<ServerState> = h.state();
            kill_current(&state);
        }
        // 旧流程轮询到 base_url 变化后会自行退出 (500ms 粒度), 最多等 10s;
        // 等不到也由 prewarm_flow 的 swap 判重兜底 (不会双拉 sidecar)。
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while PREWARM_ACTIVE.load(Ordering::Relaxed)
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(100));
        }
        prewarm_flow(h);
    });
    Ok(())
}
