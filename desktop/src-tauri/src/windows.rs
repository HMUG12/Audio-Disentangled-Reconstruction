//! 主窗口 / 托盘 / 页面导航 (M2 拆分, 批次131)。
//!
//! 从 `lib.rs` 原样迁出, 行为不变: 主窗口代码创建 (替代 tauri.conf.json windows),
//! 以便挂 `on_download` — WebView2 对网页 a[download] 默认静默取消下载
//! (控制台"下载音频"失败根因); 托盘菜单提供 显示/返回启动器/浏览器打开/退出。

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use tauri::{
    App, AppHandle, Manager, State, WebviewWindow,
    menu::{Menu, MenuItem},
    tray::TrayIconBuilder,
};

use crate::lifecycle::{kill_current, shutdown_server, ServerState, PREWARM_ACTIVE};
use crate::system::{setup_done_flag, terms_agreed_flag};

/// 桌面置顶通知的当前内容 (标题, 正文, 等级)。notify.html 初始化时读取,
/// 复用窗口时由 Rust `eval` 触发重新读取。
static NOTICE_PAYLOAD: Mutex<Option<(String, String, String)>> = Mutex::new(None);
/// 通知代次: 新通知刷新代次, 旧的兜底计时器据此失效。
static NOTICE_GEN: AtomicU64 = AtomicU64::new(0);

/// WebView2 前端资源 origin (Windows)。
/// 导航一律用绝对地址: 当前页面可能停在远端控制台 (http://127.0.0.1:P),
/// 相对路径会指到远端 origin 上导致 404。
#[cfg(windows)]
const TAURI_ORIGIN: &str = "http://tauri.localhost";
#[cfg(not(windows))]
const TAURI_ORIGIN: &str = "tauri://localhost";

/// 创建主窗口 (prewarm.html 首屏) 并注册下载事件。
pub(crate) fn create_main_window(app: &App) -> tauri::Result<()> {
    // 批次100: 用 App 相对路径而不是硬编码 origin — dev 下 tauri dev 会把
    // frontendDist 挂到内置 dev server 并注入 build.devUrl (此时嵌入资源表
    // 为空, 访问 tauri protocol 会 "asset not found: prewarm.html"),
    // WebviewUrl::App 由 tauri 按 devUrl/tauri protocol 自动解析。
    tauri::webview::WebviewWindowBuilder::new(
        app,
        "main",
        tauri::WebviewUrl::App("prewarm.html".into()),
    )
    .title("ADR Studio")
    // 尺寸: 1040×640 是版面能完整显示的最小值 (启动器 4 张卡片单行 998px,
    // 设置页 920px 内容列; 加上标题栏后仍能放进 1360×768 一类小屏工作区)。
    // 启动即最小界面, 允许放大, 但不允许再缩。
    .inner_size(1040.0, 640.0)
    .min_inner_size(1040.0, 640.0)
    .center()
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
        tauri::webview::DownloadEvent::Finished { .. } => true,
        _ => true, // non_exhaustive 枚举兜底
    })
    .build()?;
    Ok(())
}

/// 创建桌面置顶通知窗 (无边框 / 透明 / 不抢焦点 / 不进任务栏)。
fn build_notice_window(app: &AppHandle) -> tauri::Result<WebviewWindow> {
    let builder = tauri::webview::WebviewWindowBuilder::new(
        app,
        "notify",
        tauri::WebviewUrl::App("notify.html".into()),
    )
    .title("ADR 通知")
    .inner_size(372.0, 148.0)
    .resizable(false)
    .decorations(false)
    .transparent(true)
    .shadow(false)          // 去掉系统窗口阴影, 避免透明窗口外圈像一条边框
    .always_on_top(true)
    .skip_taskbar(true)
    .focused(false)
    .visible(false);
    // 通知窗没有用户点击手势, WebView2 默认会拦截自动播放 → 警示音失效。
    #[cfg(windows)]
    let builder = builder.additional_browser_args("--autoplay-policy=no-user-gesture-required");
    builder.build()
}

/// 贴主屏右上角 (从顶部向下弹出, 避开任务栏与窗口标题区)。
fn place_notice(win: &WebviewWindow) {
    let (w, _h) = (372.0, 148.0);
    let Some(mon) = win.primary_monitor().ok().flatten() else {
        let _ = win.set_position(tauri::LogicalPosition::new(16.0, 16.0));
        return;
    };
    let scale = mon.scale_factor();
    let size = mon.size();
    let lw = size.width as f64 / scale;
    let x = (lw - w - 18.0).max(0.0);
    let y = 14.0;
    let _ = win.set_position(tauri::LogicalPosition::new(x, y));
}

/// 弹一条桌面置顶通知 (壳隐藏到托盘时同样可见)。
/// `level`: err / warn / ok / info
pub(crate) fn desktop_notice(app: &AppHandle, title: &str, body: &str, level: &str) {
    let level = match level {
        "err" | "warn" | "ok" | "info" => level,
        _ => "info",
    };
    if let Ok(mut p) = NOTICE_PAYLOAD.lock() {
        *p = Some((title.to_string(), body.to_string(), level.to_string()));
    }
    let gen = NOTICE_GEN.fetch_add(1, Ordering::SeqCst) + 1;
    let win = match app.get_webview_window("notify") {
        Some(w) => w,
        None => match build_notice_window(app) {
            Ok(w) => w,
            Err(e) => {
                crate::lifecycle::proc_log("notice", &format!("创建通知窗失败: {e}"));
                return;
            }
        },
    };
    place_notice(&win);
    let _ = win.show();
    let _ = win.eval("window.__adrNotify && window.__adrNotify();");
    // 页面 8s 自动关; Rust 侧 12s 兜底销毁 (期间来新通知会刷新代次, 旧计时器失效)
    let handle = app.clone();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(12));
        if NOTICE_GEN.load(Ordering::SeqCst) == gen {
            if let Some(w) = handle.get_webview_window("notify") {
                let _ = w.destroy();
            }
        }
    });
}

/// notify.html 初始化时读取当前通知内容。
#[tauri::command]
pub(crate) fn notify_payload() -> Option<(String, String, String)> {
    NOTICE_PAYLOAD.lock().ok().and_then(|p| p.clone())
}

/// notify.html 关闭按钮 / 自动消失时调用 (destroy 不走关窗拦截)。
#[tauri::command]
pub(crate) fn notify_close(app: AppHandle) {
    if let Some(w) = app.get_webview_window("notify") {
        let _ = w.destroy();
    }
}

/// 点击桌面通知 → 唤起并聚焦主窗口 (最小化 / 隐藏到托盘时也能恢复)。
#[tauri::command]
pub(crate) fn notify_focus_main(app: AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
    if let Some(n) = app.get_webview_window("notify") {
        let _ = n.destroy();
    }
}

/// 前端弹出提示时同步弹一条桌面通知 (与托盘「测试桌面通知」同一套窗口 /
/// 2s 警示音 / 点击唤起主窗)。窗口隐藏到托盘时同样可见。
#[tauri::command]
pub(crate) fn notify_show(app: AppHandle, title: String, body: String, level: Option<String>) {
    desktop_notice(&app, &title, &body, level.as_deref().unwrap_or("info"));
}

/// 模拟一条报错通知 (托盘菜单「测试桌面通知」用)。
pub(crate) fn demo_notice(app: &AppHandle) {
    desktop_notice(
        app,
        "合成失败（模拟）",
        "这条通知在窗口最小化到托盘后仍会置顶显示。真实任务失败、引擎掉线时也会这样提醒。",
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

/// 系统托盘 (显示主窗口 / 返回启动器 / 浏览器打开 / 退出)。
pub(crate) fn create_tray(app: &App) -> tauri::Result<()> {
    let show_i = MenuItem::with_id(app, "show", "显示主窗口", true, None::<&str>)?;
    let home_i = MenuItem::with_id(app, "home", "返回启动器", true, None::<&str>)?;
    let web_i = MenuItem::with_id(app, "web", "在浏览器打开控制台", true, None::<&str>)?;
    let notice_i = MenuItem::with_id(app, "notice", "测试桌面通知（模拟报错）", true, None::<&str>)?;
    let quit_i = MenuItem::with_id(app, "quit", "退出", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show_i, &home_i, &web_i, &notice_i, &quit_i])?;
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
                let state: State<ServerState> = app.state();
                kill_current(&state);
                if let Some(t) = app.tray_by_id("adr-tray") {
                    let _ = t.set_tooltip(Some("ADR Studio — 引擎已停止"));
                }
                let window = app.get_webview_window("main");
                navigate(&window, &app_page(&window, "launcher.html"));
            }
            "web" => {
                if !tray_nav_ready() {
                    show_prewarm(app, "ADR Studio — 首启或预热尚未完成");
                    return;
                }
                let state: State<ServerState> = app.state();
                let url = state.base_url.lock().unwrap().clone();
                if let Some(url) = url {
                    let _ = open::that(url);
                } else {
                    show_prewarm(app, "ADR Studio — 引擎尚未就绪");
                }
            }
            "notice" => {
                // 任意状态都能测: 窗口隐藏到托盘时也应置顶显示
                demo_notice(app);
            }
            "quit" => {
                shutdown_server(app);
                app.exit(0);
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
