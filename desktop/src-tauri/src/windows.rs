//! 主窗口 / 托盘 / 页面导航 (M2 拆分, 批次131)。
//!
//! 从 `lib.rs` 原样迁出, 行为不变: 主窗口代码创建 (替代 tauri.conf.json windows),
//! 以便挂 `on_download` — WebView2 对网页 a[download] 默认静默取消下载
//! (控制台"下载音频"失败根因); 托盘菜单提供 显示/返回启动器/浏览器打开/退出。

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use tauri::{
    App, AppHandle, Manager, WebviewWindow,
    menu::{Menu, MenuItem},
    tray::TrayIconBuilder,
};

use crate::lifecycle::{shutdown_server, PREWARM_ACTIVE};
use crate::system::{setup_done_flag, terms_agreed_flag};

/// 一条桌面横幅通知。`detail` 是具体信息行 (退出码 / 日志路径 / 触发时间等),
/// 与正文分开展示 — 用户不必打开控制台就知道"发生了什么、去哪里看"。
#[derive(Clone, serde::Serialize)]
pub(crate) struct NoticePayload {
    title: String,
    body: String,
    detail: String,
    level: String,
}

/// 通知队列: 多条同时到达时按序逐条显示, 不互相覆盖。
static NOTICE_QUEUE: Mutex<VecDeque<NoticePayload>> = Mutex::new(VecDeque::new());
/// 当前是否有一条通知正在显示 (决定要不要继续从队列取)。
static NOTICE_SHOWING: AtomicBool = AtomicBool::new(false);
/// 当前显示中的通知内容 (notify.html 初始化时读取)。
static NOTICE_PAYLOAD: Mutex<Option<NoticePayload>> = Mutex::new(None);
/// 通知代次: 新通知刷新代次, 旧的兜底计时器据此失效。
static NOTICE_GEN: AtomicU64 = AtomicU64::new(0);

/// WebView2 前端资源 origin (Windows)。
/// 导航一律用绝对地址: 当前页面可能停在远端控制台 (http://127.0.0.1:P),
/// 相对路径会指到远端 origin 上导致 404。
#[cfg(windows)]
const TAURI_ORIGIN: &str = "http://tauri.localhost";
#[cfg(not(windows))]
const TAURI_ORIGIN: &str = "tauri://localhost";

/// WebView2 启动参数: 主窗与通知窗**必须完全一致**。
///
/// 通知窗没有用户手势, 需要 `--autoplay-policy=no-user-gesture-required`
/// 才能自动播放提示音; 但同进程内两套 WebView2 环境参数不一致时, 第二个
/// 环境创建会失败并返回 HRESULT 0x8007139F (ERROR_INVALID_STATE), 用户侧
/// 表现就是"通知无效无反应"。因此两个窗口都传同一份参数 (含 Tauri 默认的
/// disable-features, 避免丢失默认行为)。
///
/// 同时关闭后台节流: 主窗最小化/被遮挡时 Chromium 会把定时器降到 1s~1min,
/// 甚至判定窗口被遮挡(invisibility), 导致启动器轮询卡住、训练完成/失败等
/// 顶部桌面通知长时间弹不出来 (Tauri 的 background_throttling 在 Windows
/// 上不生效, 只能靠 WebView2 参数)。
#[cfg(windows)]
const BROWSER_ARGS: &str = "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection,CalculateNativeWinOcclusion \
                            --autoplay-policy=no-user-gesture-required \
                            --disable-background-timer-throttling \
                            --disable-renderer-backgrounding \
                            --disable-backgrounding-occluded-windows";

/// 主窗口逻辑尺寸: 目标 1040×640, 按主屏工作区收敛 (下限 980×520)。
///
/// 1040×640 是启动器/设置页版面完整显示的目标值; 但 1366×768 @125% 缩放
/// 的工作区只有约 1093×582, 640 高的窗口会超到屏幕底边之外, 控制台页面
/// 底部的按钮点不到。按工作区自动降高后, 配合 app-shell.css 的短视口
/// 压缩样式, 小屏也能完整看到内容。
fn fit_main_size(app: &App) -> (f64, f64) {
    const TARGET: (f64, f64) = (1040.0, 640.0);
    const FLOOR: (f64, f64) = (980.0, 520.0);
    let Some(mon) = app.primary_monitor().ok().flatten() else {
        return TARGET;
    };
    let scale = mon.scale_factor();
    let work = mon.work_area();
    let work_w = work.size.width as f64 / scale;
    let work_h = work.size.height as f64 / scale;
    if !(work_w > 0.0 && work_h > 0.0) {
        return TARGET;
    }
    // 预留窗口边框/标题栏 (~48) 与边距, 避免贴边或被任务栏压住
    let w = TARGET.0.min((work_w - 24.0).max(FLOOR.0));
    let h = TARGET.1.min((work_h - 56.0).max(FLOOR.1));
    (w, h)
}

/// 创建主窗口 (prewarm.html 首屏) 并注册下载事件。
pub(crate) fn create_main_window(app: &App) -> tauri::Result<()> {
    // 批次100: 用 App 相对路径而不是硬编码 origin — dev 下 tauri dev 会把
    // frontendDist 挂到内置 dev server 并注入 build.devUrl (此时嵌入资源表
    // 为空, 访问 tauri protocol 会 "asset not found: prewarm.html"),
    // WebviewUrl::App 由 tauri 按 devUrl/tauri protocol 自动解析。
    // 尺寸: 1040×640 是版面完整显示的目标值 (启动器卡片单行 998px,
    // 设置页 920px 内容列)。但 1366×768 @125% 缩放下工作区只有约 1093×582,
    // 640 高窗口会被屏幕底边/任务栏裁掉 —— 控制台底部按钮点不到 (用户反馈
    // "最低界面显示不完全")。这里按主屏工作区收敛初始/最小尺寸, 大屏仍是
    // 1040×640; 小屏下探到 980×520, 由页面短视口样式保证内容可用。
    let (init_w, init_h) = fit_main_size(app);
    let builder = tauri::webview::WebviewWindowBuilder::new(
        app,
        "main",
        tauri::WebviewUrl::App("prewarm.html".into()),
    )
    .title("ADR Studio")
    .inner_size(init_w, init_h)
    .min_inner_size(init_w, init_h)
    .center();
    #[cfg(windows)]
    let builder = builder.additional_browser_args(BROWSER_ARGS);
    builder
    .on_download(|webview, event| match event {
        tauri::webview::DownloadEvent::Requested { destination, .. } => {
            // blob: 下载建议名可能缺失, 统一落系统下载目录; 文件名优先取
            // WebView2 建议名 (含 a[download] 属性), 缺失时用时间戳兜底
            let name = destination
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis())
                        .unwrap_or(0);
                    format!("adr_audio_{ts}.wav")
                });
            let dir = webview
                .app_handle()
                .path()
                .download_dir()
                .unwrap_or_else(|_| std::env::temp_dir());
            *destination = dir.join(name).into();
            true // 允许下载
        }
        tauri::webview::DownloadEvent::Finished { path, .. } => {
            // 2026-12-06: 下载完成必须给反馈 — 此前静默落盘到系统下载目录,
            // 用户不知道文件去了哪, 反复点击攒下大量重复文件。
            let app = webview.app_handle();
            match path {
                Some(p) if p.exists() => {
                    let name = p.file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "文件".into());
                    let dir = p.parent().map(|d| d.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    desktop_notice(
                        app,
                        "下载完成",
                        &format!("{name} 已保存到\n{dir}"),
                        "ok",
                    );
                }
                _ => desktop_notice(app, "下载失败", "文件未能保存", "err"),
            }
            true
        }
        _ => true, // non_exhaustive 枚举兜底
    })
    .build()?;
    Ok(())
}

/// 创建桌面置顶通知窗 (无边框 / 透明 / 不抢焦点 / 不进任务栏)。
/// 2026-11-28: 改为"桌面顶端全宽横幅" — 尺寸在 place_notice 里按主屏宽度重设。
fn build_notice_window(app: &AppHandle) -> tauri::Result<WebviewWindow> {
    let builder = tauri::webview::WebviewWindowBuilder::new(
        app,
        "notify",
        tauri::WebviewUrl::App("notify.html".into()),
    )
    .title("ADR 通知")
    .inner_size(1280.0, 108.0)
    .resizable(false)
    .decorations(false)
    .transparent(true)
    .shadow(false)          // 去掉系统窗口阴影, 避免透明窗口外圈像一条边框
    .always_on_top(true)
    .skip_taskbar(true)
    .focused(false)
    .visible(false);
    // 参数必须与主窗一致 (见 BROWSER_ARGS): 不一致会导致本窗创建失败。
    #[cfg(windows)]
    let builder = builder.additional_browser_args(BROWSER_ARGS);
    builder.build()
}

/// 贴主屏顶端、铺满整宽 (置顶横幅, 高度 96)。
fn place_notice(win: &WebviewWindow) {
    const H: f64 = 108.0;
    let Some(mon) = win.primary_monitor().ok().flatten() else {
        let _ = win.set_size(tauri::LogicalSize::new(1280.0, H));
        let _ = win.set_position(tauri::LogicalPosition::new(0.0, 0.0));
        return;
    };
    let scale = mon.scale_factor();
    let lw = mon.size().width as f64 / scale;
    // 从 (0,0) 起铺满主屏宽度: 任务栏默认在底部, 顶部不留缝也不压任务栏
    let _ = win.set_size(tauri::LogicalSize::new(lw, H));
    let _ = win.set_position(tauri::LogicalPosition::new(0.0, 0.0));
}

/// 通知窗创建锁: WebView2 并发创建会返回 HRESULT 0x8007139F
/// ("组或资源的状态不是执行请求操作的正确状态"), 通知直接静默丢失。
static NOTICE_BUILD_LOCK: Mutex<()> = Mutex::new(());

/// 取通知窗 (没有就建一个隐藏窗)。
///
/// 2026-11-28: 改为启动时预建、运行期只 show/hide — 原先每条通知都新建
/// WebView2 窗口, 偶发 0x8007139F 创建失败, 用户侧表现就是"通知无效无反应"。
pub(crate) fn ensure_notice_window(app: &AppHandle) -> Option<WebviewWindow> {
    if let Some(w) = app.get_webview_window("notify") {
        return Some(w);
    }
    let _guard = NOTICE_BUILD_LOCK.lock();
    if let Some(w) = app.get_webview_window("notify") {
        return Some(w);
    }
    match build_notice_window(app) {
        Ok(w) => Some(w),
        Err(e) => {
            crate::lifecycle::proc_log("notice", &format!("创建通知窗失败: {e}"));
            None
        }
    }
}

/// 弹一条桌面置顶通知 (壳隐藏到托盘时同样可见)。
/// `level`: err / warn / ok / info
pub(crate) fn desktop_notice(app: &AppHandle, title: &str, body: &str, level: &str) {
    desktop_notice_ex(app, title, body, "", level);
}

/// 带具体信息行的通知: `detail` 显示在正文下方 (退出码 / 日志路径 / 时间等)。
pub(crate) fn desktop_notice_ex(
    app: &AppHandle,
    title: &str,
    body: &str,
    detail: &str,
    level: &str,
) {
    let level = match level {
        "err" | "warn" | "ok" | "info" => level,
        _ => "info",
    };
    {
        let mut q = NOTICE_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        // 队列上限 8 条: 服务反复崩溃时也不会无限堆积, 只保留最近的提醒。
        if q.len() >= 8 {
            q.pop_front();
        }
        q.push_back(NoticePayload {
            title: title.to_string(),
            body: body.to_string(),
            detail: detail.to_string(),
            level: level.to_string(),
        });
    }
    pump_notice(app);
}

/// 取队列中的下一条并显示; 队列空则隐藏窗口。
/// Rust 是唯一的队列消费者, 页面只负责"显示一条, 结束时回调 notify_close"。
fn pump_notice(app: &AppHandle) {
    if NOTICE_SHOWING.swap(true, Ordering::SeqCst) {
        return; // 已有通知在显示, 新通知排队等待
    }
    let next = NOTICE_QUEUE.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
    let Some(payload) = next else {
        NOTICE_SHOWING.store(false, Ordering::SeqCst);
        if let Some(w) = app.get_webview_window("notify") {
            let _ = w.hide();
        }
        return;
    };
    if let Ok(mut p) = NOTICE_PAYLOAD.lock() {
        *p = Some(payload.clone());
    }
    let gen = NOTICE_GEN.fetch_add(1, Ordering::SeqCst) + 1;
    let Some(win) = ensure_notice_window(app) else {
        NOTICE_SHOWING.store(false, Ordering::SeqCst);
        return;
    };
    place_notice(&win);
    let _ = win.show();
    // 用 JSON 传完整内容 (含 detail), 页面无需再读命令。
    let json = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into());
    let _ = win.eval(&format!(
        "window.__adrNotify && window.__adrNotify(JSON.parse({}));",
        js_quote(&json)
    ));
    // 页面 8s 自动关; Rust 侧 12s 兜底 (期间来新通知会刷新代次, 旧计时器失效)。
    // 只隐藏不销毁: 销毁后下次再建 WebView2 是失败高发点。
    let handle = app.clone();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(12));
        if NOTICE_GEN.load(Ordering::SeqCst) == gen {
            finish_notice(&handle);
        }
    });
}

/// 当前通知结束: 复位显示标记并立即取队列里的下一条。
fn finish_notice(app: &AppHandle) {
    NOTICE_SHOWING.store(false, Ordering::SeqCst);
    if let Ok(mut p) = NOTICE_PAYLOAD.lock() {
        *p = None;
    }
    pump_notice(app);
}

/// notify.html 初始化时读取当前通知内容。
#[tauri::command]
pub(crate) fn notify_payload() -> Option<NoticePayload> {
    NOTICE_PAYLOAD.lock().ok().and_then(|p| p.clone())
}

/// notify.html 关闭按钮 / 自动消失时调用 (隐藏复用, 不销毁窗口)。
#[tauri::command]
pub(crate) fn notify_close(app: AppHandle) {
    finish_notice(&app);
}

/// 点击桌面通知 → 唤起并聚焦主窗口 (最小化 / 隐藏到托盘时也能恢复)。
#[tauri::command]
pub(crate) fn notify_focus_main(app: AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
    // 隐藏当前条并继续排队中的下一条 (与 notify_close 同一条收尾路径)
    finish_notice(&app);
}

/// 前端弹出提示时同步弹一条桌面通知 (与托盘「测试桌面通知」同一套窗口 /
/// 2s 警示音 / 点击唤起主窗)。窗口隐藏到托盘时同样可见。
#[tauri::command]
pub(crate) fn notify_show(
    app: AppHandle,
    title: String,
    body: String,
    detail: Option<String>,
    level: Option<String>,
) {
    desktop_notice_ex(
        &app,
        &title,
        &body,
        detail.as_deref().unwrap_or(""),
        level.as_deref().unwrap_or("info"),
    );
}

/// 模拟一条报错通知 (托盘菜单「测试桌面通知」用)。
pub(crate) fn demo_notice(app: &AppHandle) {
    desktop_notice_ex(
        app,
        "合成失败（模拟）",
        "这条通知在窗口最小化到托盘后仍会置顶显示。真实任务失败、引擎掉线时也会这样提醒。",
        "演示 · 托盘菜单触发 · 多条通知会依次显示",
        "err",
    );
}

/// P0 门禁: 条款 / 首启 / 登录 / 预热全部完成后, 才允许从托盘跳启动器或控制台。
fn tray_nav_ready() -> bool {
    terms_agreed_flag()
        && setup_done_flag()
        && crate::account::logged_in()
        && !PREWARM_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// 门禁未通过时: 只把预热页显示出来, 不暴露半成品导航。
fn show_prewarm(app: &tauri::AppHandle, hint: &str) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.set_focus();
        navigate(&Some(w.clone()), &app_page(&Some(w), "prewarm.html"));
    }
    if let Some(t) = app.tray_by_id("adr-tray") {
        let _ = t.set_tooltip(Some(hint));
    }
}

/// 系统托盘 (显示主窗口 / 返回启动器 / 测试通知 / 退出)。
pub(crate) fn create_tray(app: &App) -> tauri::Result<()> {
    let show_i = MenuItem::with_id(app, "show", "显示主窗口", true, None::<&str>)?;
    let home_i = MenuItem::with_id(app, "home", "返回启动器", true, None::<&str>)?;
    let notice_i = MenuItem::with_id(app, "notice", "测试桌面通知（模拟报错）", true, None::<&str>)?;
    let quit_i = MenuItem::with_id(app, "quit", "退出", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show_i, &home_i, &notice_i, &quit_i])?;
    let mut tray = TrayIconBuilder::with_id("adr-tray")
        .menu(&menu)
        .tooltip("ADR Studio — 就绪")
        .on_menu_event(|app, event| match event.id.as_ref() {
            "show" => {
                if let Some(w) = app.get_webview_window("main") {
                    let _ = w.show();
                    let _ = w.set_focus();
                }
            }
            "home" => {
                if !tray_nav_ready() {
                    show_prewarm(app, "ADR Studio — 首启或预热尚未完成");
                    return;
                }
                // 2026-11-28: 只导航, 不杀服务。训练 / 引擎重载期间点"返回
                // 启动器"会把 python 杀掉, 用户看到的就是"后端直接崩坏"。
                // 服务常驻预热, 回启动器只是换页面。
                let window = app.get_webview_window("main");
                navigate(&window, &app_page(&window, "launcher.html"));
            }
            "notice" => {
                // 任意状态都能测: 窗口隐藏到托盘时也应置顶显示
                demo_notice(app);
            }
            "quit" => {
                // 2026-12-06: 训练/合成中退出会结束 sidecar 与训练子进程树 (丢进度),
                // 与重启/重置一致先拦截并说明原因; 用户需先在控制台停止训练。
                if let Some(reason) = crate::commands::interrupt_guard(app) {
                    if let Some(w) = app.get_webview_window("main") {
                        let _ = w.show();
                        let _ = w.set_focus();
                    }
                    desktop_notice(app, "无法退出", &reason, "warn");
                    return;
                }
                // 退出必须在 UI 线程之外收尾: 先请求退出事件循环 (界面立即消失),
                // 服务进程在后台线程里 kill (taskkill 最长 4s, 见 kill_tree)。
                // 硬兜底: 5s 后进程仍在 → 强制结束, 避免驱动挂死时"退出无效"。
                let h = app.clone();
                std::thread::spawn(move || shutdown_server(&h));
                app.exit(0);
                std::thread::spawn(|| {
                    std::thread::sleep(std::time::Duration::from_secs(5));
                    std::process::exit(0);
                });
            }
            _ => {}
        });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
}

/// 在加载页上更新状态文本 (JSON 引号转义, 无注入风险)。
pub(crate) fn update_status(window: &Option<WebviewWindow>, text: &str) {
    if let Some(w) = window {
        let _ = w.eval(&format!(
            "window.__adrStatus && window.__adrStatus({});",
            js_quote(text)
        ));
    }
}

/// 应用前端页面的 origin (批次100)。
///
/// `tauri dev` 在 frontendDist 为目录时会把它挂到内置 dev server 上, 并把
/// ``build.devUrl`` 注入编译期配置 (TAURI_CONFIG) — 这种情况下嵌入资源表为空,
/// 硬编码 tauri protocol origin 会 "asset not found"。运行时以配置里的 devUrl
/// 为准, 没有 devUrl (打包 / 无 dev server) 时回退 tauri protocol origin。
pub(crate) fn app_origin(window: &Option<WebviewWindow>) -> String {
    let dev_url = window
        .as_ref()
        .and_then(|w| w.config().build.dev_url.clone());
    match dev_url {
        Some(u) => u.as_str().trim_end_matches('/').to_string(),
        None => TAURI_ORIGIN.to_string(),
    }
}

/// 应用页面 (prewarm/loading/launcher) 的绝对地址, 见 [`app_origin`]。
pub(crate) fn app_page(window: &Option<WebviewWindow>, page: &str) -> String {
    format!("{}/{}", app_origin(window), page.trim_start_matches('/'))
}

/// 控制台页「返回启动器」用的壳 origin 查询串 (批次101)。
/// 控制台页是远程 origin (127.0.0.1:P), 拿不到壳的 IPC, 只能靠查询参数回传
/// 壳地址: dev 下壳在内置 dev server (http://127.0.0.1:1645), 打包态在
/// tauri protocol origin。控制台页硬编码 tauri.localhost 在 dev 下会命中空
/// 资源表 → "asset not found: launcher.html"。
/// 非 http(s) 形态 (macOS/Linux 的 tauri://) 返回空串 → 控制台页回落到原逻辑。
pub(crate) fn shell_origin_param(window: &Option<WebviewWindow>) -> String {
    let origin = app_origin(window);
    if !(origin.starts_with("http://") || origin.starts_with("https://")) {
        return String::new();
    }
    let enc: String = origin
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b':' | b'/' => {
                (b as char).to_string()
            }
            _ => format!("%{:02X}", b),
        })
        .collect();
    format!("&shell_origin={enc}")
}

/// 把窗口导航到目标页 (必须是绝对 URL, 见 TAURI_ORIGIN 注释)。
///
/// 页面可挂 `window.__adrNav(url)` 做退场动画: 返回 true 表示由页面接管,
/// 稍后再自行 `location.replace`; 未挂载或返回 false 时立即跳转 (原行为)。
pub(crate) fn navigate(window: &Option<WebviewWindow>, url: &str) {
    if let Some(w) = window {
        let u = js_quote(url);
        let _ = w.eval(&format!(
            "(function(){{try{{if(window.__adrNav&&window.__adrNav({u}))return;}}catch(e){{}}location.replace({u});}})();"
        ));
    }
}

pub(crate) fn js_quote(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}
