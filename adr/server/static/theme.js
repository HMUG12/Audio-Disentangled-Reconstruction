/* theme.js — 控制台/桌面壳共用 UI 主题层。
 *
 * 用法: <head> 内、<style> 之前同步引入 (防闪烁):
 *   服务端页: <script src="/theme.js"></script>
 *   壳内页:   <script src="theme.js"></script>   (desktop/src/theme.js 为本文件逐字副本)
 *
 * 主题: <html data-theme="default|classic">, 春节时额外带 data-season="spring"
 *   default — 浅蓝手绘风 (与新图标一致), 缺省值
 *   classic — 各页原有配色 (各页 :root 变量取原值)
 *   spring  — 春节配色 (中国红 + 鎏金 + 暖白); 仅在除夕前 3 天 ~ 元宵节期间可用,
 *             映射到 data-theme="default" + data-season="spring", 复用浅色版式。
 * 存储: localStorage("adr.theme"); 非法/缺失 → "default"。
 *       春节期间默认主题会被自动切到 spring; 用户手动换回后记
 *       localStorage("adr.spring.optout") = 该届年份, 本届不再自动打断。
 * API:  window.adrTheme.get() / set(name) / toggle() / mountSwitch(host) / relabel() / onChange(fn)
 *       window.adrTheme.names() / springActive(now?) / springSeason(now?)
 *       切换时派发 window 事件 "adr-theme-change" (canvas 等 JS 绘制按需重绘)。
 * 切换按钮文案: 有 i18n.js 时走 I.t("common.theme_*"), 否则用下方同格式兜底字典。 */
"use strict";
(function () {
  const KEY = "adr.theme", OPT = "adr.spring.optout", PREV = "adr.theme.prev";
  const BASE = ["default", "classic"], SPRING = "spring", FALLBACK = "default";
  // 除夕 / 元宵(正月十五) 公历日期表 (本地时区)。硬编码避免引入农历依赖。
  // 更新年份时只需往这里补一行; 表外年份视为“没有春节窗口”。
  const FESTIVAL = {
    2025: ["2025-01-28", "2025-02-12"],
    2026: ["2026-02-16", "2026-03-03"],
    2027: ["2027-02-05", "2027-02-20"],
    2028: ["2028-01-25", "2028-02-09"],
    2029: ["2029-02-12", "2029-02-27"],
    2030: ["2030-02-02", "2030-02-17"],
    2031: ["2031-01-22", "2031-02-06"],
    2032: ["2032-02-10", "2032-02-25"],
    2033: ["2033-01-30", "2033-02-14"],
    2034: ["2034-02-18", "2034-03-05"],
    2035: ["2035-02-07", "2035-02-22"],
    2036: ["2036-01-27", "2036-02-11"],
    2037: ["2037-02-14", "2037-03-01"],
    2038: ["2038-02-03", "2038-02-18"],
    2039: ["2039-01-23", "2039-02-07"],
    2040: ["2040-02-11", "2040-02-26"]
  };
  const YEARS = [2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032,
    2033, 2034, 2035, 2036, 2037, 2038, 2039, 2040];

  function day(iso) {
    const p = iso.split("-").map(Number);
    return new Date(p[0], p[1] - 1, p[2], 0, 0, 0, 0);
  }
  // 除夕前 3 天 00:00 ~ 元宵次日 00:00 (end 为开区间)
  function springSeason(now) {
    const d = now instanceof Date ? now : new Date();
    for (let i = 0; i < YEARS.length; i++) {
      const y = YEARS[i], row = FESTIVAL[y];
      const start = day(row[0]);
      start.setDate(start.getDate() - 3);
      const end = day(row[1]);
      end.setDate(end.getDate() + 1);
      if (d >= start && d < end) return { year: y, start: start, end: end };
    }
    return null;
  }
  function springActive(now) { return !!springSeason(now); }
  function names(now) {
    return springActive(now) ? BASE.concat([SPRING]) : BASE.slice();
  }

  // 与 i18n.js I18N_COMMON 同键同文案 (壳内页无 i18n.js 时兜底)
  const LABELS = {
    "common.theme_default": ["主题：默认", "Theme: Default"],
    "common.theme_classic": ["主题：经典", "Theme: Classic"],
    "common.theme_spring": ["主题：春节", "Theme: Spring Festival"],
    "common.theme_title": ["切换配色主题（默认 / 经典 / 春节）",
      "Switch color theme (Default / Classic / Spring Festival)"],
  };
  const root = document.documentElement;

  function readStored() {
    try {
      const s = localStorage.getItem(KEY);
      if (s === SPRING) {
        // 窗口结束后遗留的 spring 视为无效: 优先恢复自动切换前的主题
        if (!springActive()) {
          const prev = localStorage.getItem(PREV);
          localStorage.removeItem(KEY);
          localStorage.removeItem(PREV);
          return BASE.indexOf(prev) >= 0 ? prev : null;
        }
        return SPRING;
      }
      return BASE.indexOf(s) >= 0 ? s : null;
    } catch (_) { return null; }
  }
  function readOpt() {
    try { return localStorage.getItem(OPT) || ""; } catch (_) { return ""; }
  }
  function writeKey(v) {
    try { localStorage.setItem(KEY, v); } catch (_) {}
  }
  function writeOpt(v) {
    try { localStorage.setItem(OPT, String(v)); } catch (_) {}
  }

  // 首次载入: 窗口内且用户本届没手动选过 → 自动切春节
  function initTheme() {
    const stored = readStored();
    const season = springSeason();
    if (season && stored !== SPRING && readOpt() !== String(season.year)) {
      // 记住节前主题, 元宵节后自动恢复
      if (BASE.indexOf(stored) >= 0) {
        try { localStorage.setItem(PREV, stored); } catch (_) {}
      }
      writeKey(SPRING);
      return SPRING;
    }
    return stored || FALLBACK;
  }
  let cur = initTheme();

  function apply(name) {
    if (name === SPRING) {
      // 复用 default 的浅色版式, 只换调色板
      root.setAttribute("data-theme", "default");
      root.setAttribute("data-season", SPRING);
    } else {
      root.setAttribute("data-theme", name);
      root.removeAttribute("data-season");
    }
  }
  apply(cur);

  // 主题外观变量: 追加到 <head>; spring 用更高优先级选择器覆盖各页默认色.
  const st = document.createElement("style");
  st.textContent =
    '[data-theme="default"]{--adr-pill-bg:#FFFFFF;--adr-pill-txt:#2B6CB0;' +
    '--adr-pill-line:#CFE3FA;--adr-pill-hover:#5EAAF7;--adr-pill-hover-txt:#1A202C}' +
    'html[data-season="spring"]{' +
    'color-scheme:light;' +
    '--bg:#FFF8F0;--card:#FFFFFF;--surface:#FFFFFF;--panel:#FFFFFF;--panel2:#FFFDF8;' +
    '--head-bg:#FFF8F0;--header-bg:rgba(255,248,240,.92);--field:#FFFDFB;--field-line:#EBC9B6;' +
    '--line:#F0D4C4;--tint:#FFF3E6;--tint2:#FDEBD8;--soft:#FFF3E6;--hover-line:#D4A017;' +
    '--txt:#3A1E1E;--sub:#8A6A5A;--dim:#9A7A68;--muted:#8A6A5A;--faint:#A88A78;' +
    '--strong:#4A2A24;--dsc:#8A6A5A;--arrow:#D4A017;--ic-bg:#FFF3E6;--h2:#9E1B1B;' +
    '--brand:#C62828;--brand-d:#9E1B1B;--brand-l:#E06A5A;--on-brand:#FFF8E7;' +
    '--green:#C62828;--green-d:#9E1B1B;--blue:#C62828;--accent:#C62828;--accent2:#D4A017;' +
    '--red:#C62828;--amber:#D4A017;--ok:#2F855A;--warn:#B7791F;--err:#C62828;--err-soft:#C62828;' +
    '--card-grad:#FFFFFF;--card-line:#F0D4C4;--card-shadow:0 8px 24px rgba(198,40,40,.14);' +
    '--card-hover-line:#D4A017;--card-hover-shadow:0 12px 30px rgba(198,40,40,.22);' +
    '--card-busy-line:#D4A017;--panel-grad:#FFFFFF;--panel-shadow:0 8px 24px rgba(198,40,40,.14);' +
    '--on-accent:#FFF8E7;--ring:rgba(198,40,40,.18);--glow1:rgba(198,40,40,.14);' +
    '--glow2:rgba(212,160,23,.12);--glow-op:.7;--scroll:#EBC9B6;--hover-bg:rgba(198,40,40,.06);' +
    '--brand-grad:linear-gradient(90deg,#C62828,#D4A017);--btn-bg:#FFFFFF;' +
    '--btn-g:linear-gradient(135deg,#C62828,#9E1B1B);--btn-g-shadow:0 6px 18px rgba(198,40,40,.28);' +
    '--nav-on-bg:rgba(198,40,40,.12);--nav-on-line:#C62828;--pri-bg:linear-gradient(135deg,#C62828,#9E1B1B);' +
    '--pri-txt:#FFF8E7;--pri-shadow:0 4px 12px rgba(198,40,40,.28);' +
    '--focus:#C62828;--focus-line:#C62828;' +
    '--sel-line:#EBC9B6;--sel-txt:#3A1E1E;--sel-shadow:0 4px 12px rgba(198,40,40,.24);--up-line:#E8C9A0;' +
    '--danger-line:#F5C2C2;--drop-line:#E8C9A0;--drop-hover:rgba(198,40,40,.05);' +
    '--log-bg:#FFFDF8;--log-line:#F0D4C4;--log-txt:#4A2A24;--row-line:#F7E4D6;--row-hover:rgba(198,40,40,.05);' +
    '--ok-bg:#FFF8E7;--ok-line:#E8C9A0;--no-bg:#FFF8F0;--no-line:#F0D4C4;' +
    '--run-bg:#FFF3E6;--run-line:#E8C9A0;--run-txt:#9E1B1B;' +
    '--toast-bg:#3A1E1E;--toast-txt:#FFF8E7;--toast-line:#E8C9A0;--toast-err-line:#9E1B1B;--toast-err-txt:#FFD9D9;' +
    '--pbar:linear-gradient(90deg,#D4A017,#C62828);' +
    '--rball:radial-gradient(circle at 34% 30%,#F6C96A,#D4A017 58%,#9E1B1B);' +
    '--rball-shadow:0 10px 30px rgba(198,40,40,.3);' +
    '--cv-track:#F7E4D6;--cv-text:#3A1E1E;--cv-label:#8A6A5A;--cv-grid:#F3E6DA;' +
    '--cv-line:#C62828;--cv-fill:rgba(198,40,40,.20);--cv-fill0:rgba(198,40,40,0);--cv-fill2:rgba(198,40,40,.18);' +
    '--cv-target:rgba(47,133,90,.6);--cv-base:rgba(158,27,27,.5);--cv-best:#D4A017;' +
    '--cv-g1:#C62828;--cv-g2:#D4A017;--cv-r1:#E8A0A0;--cv-r2:#9E1B1B;--cv-off:#C4A898;' +
    '--lg-gate:#C62828;--lg-base:#D4A017;--lg-target:#2F855A;' +
    '--dr-ok:#2F855A;--dr-warn:#D4A017;--dr-fail:#C62828;--dr-fixed:#9E1B1B;' +
    '--save-bg:#C62828;--save-line:#C62828;--save-txt:#FFF8E7;--save-hover:#B71C1C;' +
    '--save-shadow:0 4px 12px rgba(198,40,40,.28);--overlay:rgba(58,30,30,.62);' +
    '--modal-grad:linear-gradient(165deg,#FFFDF8,#FFF3E6);--modal-line:#EBC9B6;' +
    '--modal-shadow:0 24px 70px rgba(58,30,30,.25);' +
    '--code-bg:rgba(198,40,40,.06);--code-txt:#9E1B1B;--code-line:#E8C9A0;--code-hover:#FFF0E2;' +
    '--close-hover-bg:#FFF3E6;--sep:#F3DED0;--caret:#D4A017;' +
    '--back-bg:#FFFFFF;--back-txt:#C62828;--back-line:#E8C9A0;--back-hover:#C62828;' +
    '--back-hover-txt:#C62828;--h1:#C62828;--halo:rgba(198,40,40,.16);' +
    '--ring-top:#C62828;--status:#8A6A5A;--hint:#8A6A5A;' +
    '--chip-bg:#FFF4E5;--x:#8A6A5A;--x-hover:#3A1E1E;' +
    '--seg-on:#FFF3E6;--go-bg:#C62828;--go-txt:#FFF8E7;--go-shadow:0 4px 12px rgba(198,40,40,.28);' +
    '--copy-bg:#FFFFFF;--copy-line:#E8C9A0;' +
    '--active-line:#D4A017;--failed-line:#F5C2C2;--dot-bg:#FFF8F0;--dot-line:#EBC9B6;' +
    '--dot-txt:#8A6A5A;--dot-active-line:#C62828;--done-line:#E8C9A0;--done-bg:#FFF8E7;' +
    '--fail-dot-line:#F5C2C2;--fail-dot-bg:#FFF5F5;--retry-bg:#C62828;--retry-txt:#FFF8E7;' +
    '--retry-line:#C62828;--retry-shadow:0 4px 12px rgba(198,40,40,.28);--foot:#8A6A5A;--tbody:#4A2A24;' +
    '--agree-bg:#C62828;--agree-txt:#FFF8E7;--agree-line:#C62828;--spin:#C62828;' +
    '--agree-shadow:0 4px 12px rgba(198,40,40,.28);' +
    '--adr-pill-bg:#FFF4E5;--adr-pill-txt:#C62828;--adr-pill-line:#E8C9A0;' +
    '--adr-pill-hover:#D4A017;--adr-pill-hover-txt:#7A1F1F}' +
    'html[data-season="spring"] body{background-image:' +
    'radial-gradient(900px 360px at 50% -160px,rgba(198,40,40,.10),transparent 70%),' +
    'radial-gradient(700px 260px at 100% 0,rgba(212,160,23,.10),transparent 70%);' +
    'background-attachment:fixed}' +
    'html[data-season="spring"] .st-pane::-webkit-scrollbar-thumb,' +
    'html[data-season="spring"] .tbody::-webkit-scrollbar-thumb{background:#F0D4C4}' +
    'html[data-season="spring"] #enterLoad{background:rgba(255,248,240,.78)}' +
    'html[data-season="spring"] .btn:not(.pri):not(.danger){color:#C62828;border-color:#E8C9A0}' +
    'html[data-season="spring"] .btn:not(.pri):not(.danger):hover:not(:disabled){border-color:#C62828}';
  (document.head || root).appendChild(st);

  function lang() {
    if (typeof I === "object" && I && I.lang) return I.lang;
    try {
      const s = localStorage.getItem("adr_lang");
      if (s === "zh" || s === "en") return s;
    } catch (_) {}
    // 无 i18n 的壳内页: 跟随页面自身 <html lang> (壳页为中文)
    return (root.lang || "zh").toLowerCase().indexOf("en") === 0 ? "en" : "zh";
  }
  function t(k) {
    if (typeof I === "object" && I && typeof I.t === "function") {
      const s = I.t(k);
      if (s && s !== k) return s;
    }
    const e = LABELS[k];
    return e ? (lang() === "en" ? e[1] : e[0]) : k;
  }
  function relabel() {
    const b = document.getElementById("themeBtn");
    if (!b) return;
    b.textContent = t("common.theme_" + cur);
    b.title = t("common.theme_title");
    b.setAttribute("aria-label", b.title);
  }
  function set(name) {
    if (names().indexOf(name) < 0) return;
    cur = name;
    apply(name);
    writeKey(name);
    // 窗口内手动选择 = 本届不要再被自动切回
    const s = springSeason();
    if (s) writeOpt(s.year);
    relabel();
    try { window.dispatchEvent(new CustomEvent("adr-theme-change", { detail: { theme: name } })); } catch (_) {}
  }
  function toggle() {
    const list = names();
    const i = list.indexOf(cur);
    set(list[(i + 1) % list.length]);
  }
  // 与 i18n.js 语言按钮同款胶囊样式 (classic 取原值)
  function pill(b) {
    b.style.cssText = "background:var(--adr-pill-bg,#fff);color:var(--adr-pill-txt,#6b7280);"
      + "border:1.5px solid var(--adr-pill-line,#e5e9f2);border-radius:999px;"
      + "padding:8px 16px;font-size:13px;cursor:pointer;font-family:inherit;font-weight:600;"
      + "margin-left:10px;flex:none;transition:.15s";
    b.onmouseenter = () => {
      b.style.borderColor = "var(--adr-pill-hover,#10b981)";
      b.style.color = "var(--adr-pill-hover-txt,#1f2937)";
    };
    b.onmouseleave = () => {
      b.style.borderColor = "var(--adr-pill-line,#e5e9f2)";
      b.style.color = "var(--adr-pill-txt,#6b7280)";
    };
  }
  // 无 header 的页面: 右上角固定容器 (语言按钮也挂这里)
  function fixedHost() {
    let h = document.getElementById("adrSwitches");
    if (!h) {
      h = document.createElement("div");
      h.id = "adrSwitches";
      h.style.cssText = "position:fixed;top:16px;right:18px;z-index:98;display:flex;align-items:center";
      document.body.appendChild(h);
    }
    return h;
  }
  function mountSwitch(host) {
    let b = document.getElementById("themeBtn");
    if (!b) {
      b = document.createElement("button");
      b.id = "themeBtn";
      b.type = "button";
      pill(b);
      b.onclick = toggle;
    }
    (host || fixedHost()).appendChild(b);
    relabel();
    return b;
  }

  window.adrTheme = {
    get: () => cur,
    set: set,
    toggle: toggle,
    mountSwitch: mountSwitch,
    fixedHost: fixedHost,
    pill: pill,
    relabel: relabel,
    names: names,
    springActive: springActive,
    springSeason: springSeason,
    onChange: (fn) => window.addEventListener("adr-theme-change", () => { try { fn(cur); } catch (_) {} }),
  };
})();
