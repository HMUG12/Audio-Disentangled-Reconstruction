"""批次73 审计回归: 客户端更新链 (壳 update.rs / 启动器 / 预热页) + 包型互提示
+ 预热失败原因透传。批次76 追加: 更新链信任边界 (#3)。"""
import hashlib
import importlib.util
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UPDATE_RS = REPO / "desktop" / "src-tauri" / "src" / "update.rs"
LIB_RS = REPO / "desktop" / "src-tauri" / "src" / "lib.rs"
# M2 壳层模块化: Tauri 命令实现已拆到 commands.rs (lib.rs 只留装配)
COMMANDS_RS = REPO / "desktop" / "src-tauri" / "src" / "commands.rs"
LAUNCHER = REPO / "desktop" / "src" / "launcher.html"
PREWARM = REPO / "desktop" / "src" / "prewarm.html"
BUILD_RUNTIME = REPO / "scripts" / "build_runtime.ps1"
TAURI_CONF = REPO / "desktop" / "src-tauri" / "tauri.conf.json"
SIGNER = REPO / "scripts" / "sign_update_manifest.py"


# ===== 壳: 命令注册 =====
def test_shell_registers_update_commands():
    src = LIB_RS.read_text(encoding="utf-8")
    assert "mod update;" in src
    for cmd in ("update::check_update", "update::download_update",
                "update::install_update", "update::package_hint"):
        assert cmd in src


# ===== 壳: SHA256 是硬门槛, 主备双源 =====
def test_update_sha256_is_hard_gate():
    src = UPDATE_RS.read_text(encoding="utf-8")
    assert "缺少 sha256" in src       # 清单无校验值 → 拒绝下载
    assert "fallback_url" in src      # 主链失败切备用源
    # 下载/安装链一律走本地文件, 不碰业务接口 (防后续误改成边下边写数据目录)
    assert "/api/adr/v1/" not in src


def test_update_installer_waits_for_shell_exit():
    """Inno 安装器带 AppMutex (批次72): 壳未退出时 /VERYSILENT 会被互斥体
    静默中止 — 助手脚本必须先等壳进程消失, 再拉起安装包。"""
    src = UPDATE_RS.read_text(encoding="utf-8")
    fn = src[src.index("fn spawn_installer"):]
    fn = fn[: fn.index("#[cfg(not(windows))]")]
    assert "tasklist" in fn and "VERYSILENT" in fn
    assert fn.index("goto wait") < fn.index("VERYSILENT")


# ===== 启动器: 更新横幅 / 模态框 / 进度回调接线 =====
def test_launcher_update_wiring():
    src = LAUNCHER.read_text(encoding="utf-8")
    for token in ('"check_update"', '"download_update"', '"install_update"',
                  '"package_hint"', "window.__adrUpdate"):
        assert token in src
    # 设置中心「检查更新」不再打开网页, 改走壳内更新链
    assert 'st-update").addEventListener("click", () => runUpdateCheck(true))' in src
    # 下载完成才允许安装 (按钮初始禁用, 由 __adrUpdate/download 结果解锁)
    assert 'id="upd-inst" disabled' in src


# ===== 预热页: 失败原因 + 复制诊断 =====
def test_prewarm_shows_failure_reason():
    src = PREWARM.read_text(encoding="utf-8")
    assert "window.__adrPrewarmError" in src
    assert 'id="btnCopyErr"' in src and 'id="errtx"' in src


# ===== 打包: 包型标记 =====
def test_build_runtime_writes_variant_marker():
    src = BUILD_RUNTIME.read_text(encoding="utf-8")
    assert "BUILD_VARIANT.txt" in src
    # 三包口径: cpu / gpu(cu130) / gpu-cu126(旧卡), 标记同时写进 runtime 根
    assert '$variantTag = if (-not $AllowCuda)' in src
    assert '"gpu-$CudaChannel"' in src
    assert 'CUDA_CHANNEL.txt' in src


# ===== Python 侧: 失败原因摘要 =====
def test_stage_error_only_when_failed(monkeypatch):
    from adr.models import gsv_engine

    monkeypatch.setattr(gsv_engine, "_STAGE", "loading")
    monkeypatch.setattr(gsv_engine, "_STAGE_ERROR", "boom")
    assert gsv_engine.stage_error() == ""
    monkeypatch.setattr(gsv_engine, "_STAGE", "failed")
    assert gsv_engine.stage_error() == "boom"


def test_error_summary_has_type_and_message():
    from adr.models import gsv_engine

    try:
        raise RuntimeError("权重文件缺失")
    except RuntimeError as e:
        txt = gsv_engine._error_summary(e)
    assert "RuntimeError" in txt and "权重文件缺失" in txt


def test_error_summary_truncates():
    from adr.models import gsv_engine

    txt = gsv_engine._error_summary(RuntimeError("x" * 5000))
    assert len(txt) <= 1201 and txt.startswith("…")


# ===== 批次76 (#3): 更新链信任边界 =====
def test_manifest_signature_is_mandatory():
    """清单是唯一信任根: 未签名/验签失败一律拒绝, 不降级、不跳过。"""
    src = UPDATE_RS.read_text(encoding="utf-8")
    assert "UPDATE_PUBKEY_HEX" in src and "ED25519" in src
    assert "更新清单未签名" in src
    assert "更新清单签名校验失败" in src
    # check / download / install 三个入口都必须经过验签函数
    assert src.count("fetch_verified_manifest(") >= 4   # 定义 1 处 + 3 个调用
    # 未验签的缓存不得用于给出任何下载地址
    assert "filter(|m| verify_manifest(m).is_ok())" in src


def test_package_choice_and_install_path_are_server_side():
    """前端不再回传 pkg / path: 包型、地址、哈希由壳从已验签清单取。"""
    src = UPDATE_RS.read_text(encoding="utf-8")
    assert re.search(
        r"pub async fn download_update\(\s*app: tauri::AppHandle,\s*version: Option<String>,?\s*\)",
        src,
    ), "download_update 不得再收前端传来的整个包对象"
    assert "pub fn install_update(app: tauri::AppHandle) -> Result<(), String>" in src
    assert "pkg: UpdatePackage" not in src
    assert "path: String" not in src
    # 安装前: 路径必须仍在 updates/ 内 + 重算 SHA256 比对
    assert "starts_with(&canon_dir)" in src
    assert "安装包校验不符" in src


def test_launcher_sends_only_version():
    src = LAUNCHER.read_text(encoding="utf-8")
    assert '"download_update", { version: updData.latest }' in src
    assert re.search(r'invoke\("install_update"\)', src)
    assert "updPkg" not in src
    assert "pkg: updPkg" not in src


def test_shell_sets_content_security_policy():
    """csp: null + withGlobalTauri 等于给注入脚本开绿灯; 至少要挡住外域。"""
    conf = json.loads(TAURI_CONF.read_text(encoding="utf-8"))
    csp = conf["app"]["security"]["csp"]
    assert isinstance(csp, str) and csp.strip()
    assert "default-src 'self'" in csp
    assert "connect-src" in csp and "ipc:" in csp
    # 本地 API / 音频预览必须放行, 否则页面哑火
    assert "http://127.0.0.1:*" in csp


def test_signer_payload_matches_rust_format():
    """签名脚本与 Rust signing_payload 必须逐字节一致, 否则全部清单验签失败。"""
    pytest = __import__("pytest")
    pytest.importorskip("cryptography")
    spec = importlib.util.spec_from_file_location("sign_update_manifest", SIGNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    manifest = {
        "version": " 1.4.0 ",
        "notes": "fix",
        "packages": [
            {
                "variant": "cpu",
                "name": "a.exe",
                "url": "https://x/a.exe",
                "sha256": "AB12",
                "size": 4096,
            }
        ],
    }
    notes_hash = hashlib.sha256(b"fix").hexdigest()
    assert mod.signing_payload(manifest).decode() == (
        f"adr-update-v1\n1.4.0\n{notes_hash}\ncpu|a.exe|https://x/a.exe||ab12|4096\n"
    )

    # 脚本读到的内置公钥必须与壳里的一致 (签错钥 = 客户端全部拒收)
    src = UPDATE_RS.read_text(encoding="utf-8")
    pk = re.search(r'UPDATE_PUBKEY_HEX:\s*&str\s*=\s*"([0-9a-f]{64})"', src).group(1)
    assert mod.embedded_pubkey() == pk


# ===== 批次106 (审计 R5-FE-01): shell_origin 必须经白名单归一 =====
def test_console_pages_sanitize_shell_origin():
    """查询串里的 shell_origin 是外部可控输入: 未经白名单直接进 href 时,
    `?shell_origin=javascript:...` 会变成同源脚本执行点, 外部站点则是开放重定向。"""
    static = REPO / "adr" / "server" / "static"
    i18n = (static / "i18n.js").read_text(encoding="utf-8")
    assert "function adrSafeShellOrigin" in i18n
    # 只放行 tauri 壳与回环地址, 其余协议/主机一律拒绝
    assert 'proto === "tauri:"' in i18n
    assert 'host === "tauri.localhost"' in i18n
    assert 'host === "127.0.0.1"' in i18n

    for page in ("pro.html", "easy.html", "call.html"):
        src = (static / page).read_text(encoding="utf-8")
        assert 'adrSafeShellOrigin(new URLSearchParams(location.search).get("shell_origin"))' in src, page
        assert '= new URLSearchParams(location.search).get("shell_origin")' not in src, page


# ===== 批次110 (审计 R5-FE-02): 后端错误体归一, 不许再显示 [object Object] =====
def test_console_pages_format_backend_error():
    """FastAPI 422 的 detail 是 errors() 数组, 旧的 `j.detail || "HTTP x"`
    会把它直接 String() 成 "[object Object]"; 统一走 adrErrMsg() 取字符串
    message / detail, 对象才序列化。"""
    static = REPO / "adr" / "server" / "static"
    i18n = (static / "i18n.js").read_text(encoding="utf-8")
    assert "function adrErrMsg" in i18n
    assert "JSON.stringify(d)" in i18n

    for page in ("pro.html", "easy.html", "call.html"):
        src = (static / page).read_text(encoding="utf-8")
        # 允许带版本查询 (?v=...) 破除升级后的 WebView 旧缓存
        assert '<script src="/i18n.js' in src, page
        assert "adrErrMsg(" in src, page
        # 旧写法: 数组 detail 会被当成字符串直接拼进 Error
        assert "j.detail ||" not in src, page
        assert "j.message || j.detail" not in src, page
        assert "errJ.detail ||" not in src, page


# ===== 批次113 (审计 R5-FE-03/06/07): 控制台错误可见 + 统一转义 =====
def test_console_error_surface_and_escaping():
    """call 页: 401 不再伪装成「没有档案」、补超时与取消、换音频释放 blob;
    后端文本不进 innerHTML; easy/pro 共用同一套 HTML 转义。"""
    static = REPO / "adr" / "server" / "static"
    i18n = (static / "i18n.js").read_text(encoding="utf-8")
    assert "function adrEsc" in i18n
    assert '"&#39;"' in i18n          # 单引号也转, 属性上下文才安全

    easy = (static / "easy.html").read_text(encoding="utf-8")
    assert 'replace(/</g, "&lt;")' not in easy
    assert "adrEsc(p.name)" in easy

    pro = (static / "pro.html").read_text(encoding="utf-8")
    assert "const esc = adrEsc;" in pro
    assert 'replace(/[&<>"]/g' not in pro

    call = (static / "call.html").read_text(encoding="utf-8")
    assert ".json()" in call and "call.err_auth" in call     # 401/403 有专门说明
    assert "new AbortController()" in call and "600000" in call
    assert "URL.revokeObjectURL(audioUrl)" in call
    assert '$("meta").innerHTML = I.t("call.meta_fail"' not in call
    assert '$("meta").textContent = I.t("call.meta_fail"' in call
    assert "adrEsc(row.status)" in call

    call_dict = (static / "i18n-call.js").read_text(encoding="utf-8")
    for key in ("call.err_auth", "call.err_profiles", "call.err_timeout",
                "call.err_aborted", "call.btn_cancel"):
        assert f'"{key}"' in call_dict, key


# ===== 批次114 (审计 R5-FE-08): 状态区 aria-live + label 关联 =====
def test_console_a11y_status_and_labels():
    """状态/错误区补 aria-live (读屏用户才听得到合成失败), 关键表单 label
    用 for 关联到输入框 (点标签即可聚焦)。"""
    static = REPO / "adr" / "server" / "static"
    for page, anchor in (
        ("pro.html", 'id="errline" role="alert" aria-live="assertive"'),
        ("pro.html", 'id="toast" role="status" aria-live="polite"'),
        ("easy.html", 'id="toast" role="status" aria-live="polite"'),
        ("call.html", 'id="meta" role="status" aria-live="polite"'),
    ):
        assert anchor in (static / page).read_text(encoding="utf-8"), page

    cases = {
        "pro.html": ("tExp", "tEp", "tRecipe", "tBind", "sText", "sSp",
                     "sSeed", "sFmt", "sLang", "sPromptLang", "sCut",
                     "sTopK", "sTopP", "sTemp"),
        "call.html": ("prof", "ref", "text", "tlang", "plang", "ptext", "cut",
                      "sm", "topk", "topp", "temp", "spd", "seed", "mt",
                      "t2s", "vits"),
    }
    for page, ids in cases.items():
        src = (static / page).read_text(encoding="utf-8")
        for fid in ids:
            assert f'for="{fid}"' in src, f"{page}: label 未关联 {fid}"
            assert f'id="{fid}"' in src, f"{page}: 缺输入框 id={fid}"


# ===== 批次116 (审计 R5-LIB-01): open_path 信任边界 =====
def test_open_path_rejects_files_and_plain_http():
    """open::that 对 .exe 是直接运行: 前端一旦被注入, 旧实现（放行 http/https
    任意 URL + 任意存在文件）等于任意本地程序执行。现在只放行 https 链接与
    已存在的目录。"""
    src = COMMANDS_RS.read_text(encoding="utf-8")
    fn = src[src.index("fn open_path(path: String)"):]
    fn = fn[: fn.index("/// CPU 自动兼容检测结果")]
    assert 'starts_with("https://")' in fn
    assert 'starts_with("http://")' not in fn
    assert "仅支持 https 链接" in fn
    assert "p.is_dir()" in fn
    assert "路径不存在或不是目录" in fn
    # 不得再出现「文件存在即放行」的老写法
    assert "p.exists()" not in fn


# ===== 批次115 (审计 R5-FE-05): 账号修改文案与校验同口径 =====
def test_launcher_account_hint_matches_validation():
    """设置中心提示必须与校验同口径: 改密要旧密码 + 用户名 + 新密码,
    不得再出现"密码留空 = 不修改"这种按提示操作必失败的文案。"""
    src = LAUNCHER.read_text(encoding="utf-8")
    assert "密码留空 = 不修改" not in src
    assert "改密必须验证旧密码" in src
    assert 'if (!old) { showToast("请先输入旧密码"); return; }' in src
    assert 'if (pass.length < 6) { showToast("请填写新密码（至少 6 位）"); return; }' in src
