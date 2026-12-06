/* theme.js — 控制台/桌面壳共用 UI 主题层。
 *
 * 用法: <head> 内、<style> 之前同步引入 (防闪烁):
 *   服务端页: <script src="/theme.js"></script>
 *   壳内页:   <script src="theme.js"></script>   (desktop/src/theme.js 为本文件逐字副本)
 *
 * 主题: <html data-theme="default|classic">, 春节时额外带 data-season="spring",
 *   经典绿为 data-theme="default" + data-variant="green" (复用浅色版式换绿色系)
 *   default — 浅蓝手绘风 (与新图标一致), 缺省值
 *   classic — 各页原有配色 (各页 :root 变量取原值)
 *   green   — 经典绿 (森林绿 + 薄荷浅底, 老用户熟悉的绿色控制台)
 *   spring  — 春节配色 (中国红 + 鎏金 + 暖白); 仅在除夕前 3 天 ~ 元宵节期间可用,
 *             映射到 data-theme="default" + data-season="spring", 复用浅色版式,
 *             并叠加窗花边框 / 祥云角花 / 金色飘尘等节庆装饰 (纯 CSS, 不挡点击)。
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
  const BASE = ["default", "green", "classic"], SPRING = "spring", FALLBACK = "default";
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
    "common.theme_green": ["主题：经典绿", "Theme: Classic Green"],
    "common.theme_classic": ["主题：经典", "Theme: Classic"],
    "common.theme_spring": ["主题：春节", "Theme: Spring Festival"],
    "common.theme_title": ["切换配色主题（默认 / 经典绿 / 经典 / 春节）",
      "Switch color theme (Default / Green / Classic / Spring Festival)"],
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
      root.removeAttribute("data-variant");
    } else if (name === "green") {
      // 经典绿: 同样复用 default 浅色版式, 换绿色系 (data-variant 供注入样式覆盖)
      root.setAttribute("data-theme", "default");
      root.setAttribute("data-variant", "green");
      root.removeAttribute("data-season");
    } else {
      root.setAttribute("data-theme", name);
      root.removeAttribute("data-season");
      root.removeAttribute("data-variant");
    }
  }
  apply(cur);

  // 祥云角花 (内联 SVG, 不引入图片资源)
  const CLOUD_SVG = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 72 72'>"
    + "<g fill='none' stroke='#C9A227' stroke-width='1.5' stroke-linecap='round'>"
    + "<path d='M8 64V40c0-8 6-14 14-14h6'/>"
    + "<path d='M8 50c9 0 16-7 16-16V26'/>"
    + "<path d='M20 64V48c0-6 5-11 11-11h7'/>"
    + "<path d='M44 26c0-8 6-14 14-14h6'/>"
    + "<path d='M50 40c8 0 14-6 14-14V18'/>"
    + "</g></svg>";
  const CLOUD_URI = "data:image/svg+xml," + encodeURIComponent(CLOUD_SVG);

  // 主题外观变量: 追加到 <head>; spring 用更高优先级选择器覆盖各页默认色。
  const st = document.createElement("style");
  st.textContent = `
[data-theme="default"]{--adr-pill-bg:#FFFFFF;--adr-pill-txt:#2B6CB0;--adr-pill-line:#CFE3FA;--adr-pill-hover:#5EAAF7;--adr-pill-hover-txt:#1A202C}

/* ===== 经典绿: 森林绿 + 薄荷浅底 (复用 default 浅色版式) ===== */
html[data-variant="green"]{
  color-scheme:light;background-color:#F2FAF5;
  --bg:#F2FAF5;--card:#FFFFFF;--surface:#FFFFFF;--panel:#FFFFFF;--panel2:#F7FCF9;
  --head-bg:#F2FAF5;--header-bg:rgba(255,255,255,.92);--field:#FFFFFF;--field-line:#C9E5D6;
  --line:#D7EEE1;--tint:#EEF8F2;--tint2:#DFF2E8;--soft:#EEF8F2;--hover-line:#48BB78;
  --txt:#1A2E22;--sub:#5F7A6C;--dim:#718F80;--muted:#5F7A6C;--faint:#8AA698;
  --strong:#12241A;--dsc:#5F7A6C;--arrow:#2F855A;--ic-bg:#EEF8F2;--h2:#276749;
  --brand:#2F855A;--brand-d:#276749;--brand-l:#48BB78;--on-brand:#F0FFF6;
  --green:#2F855A;--green-d:#276749;--blue:#2F855A;--accent:#2F855A;--accent2:#48BB78;
  --red:#C53030;--amber:#B7791F;--ok:#2F855A;--warn:#B7791F;--err:#C53030;--err-soft:#C53030;
  --card-grad:linear-gradient(180deg,#FFFFFF,#F7FCF9);--card-line:#DDF2E6;
  --card-shadow:0 10px 28px rgba(47,133,90,.12),inset 0 1px 0 rgba(72,187,120,.30);
  --card-hover-line:#48BB78;--card-hover-shadow:0 16px 38px rgba(47,133,90,.18);
  --card-busy-line:#48BB78;--panel-grad:linear-gradient(180deg,#FFFFFF,#F7FCF9);
  --panel-shadow:0 8px 24px rgba(72,187,120,.15);
  --on-accent:#F0FFF6;--ring:rgba(72,187,120,.22);--glow1:rgba(72,187,120,.16);
  --glow2:rgba(47,133,90,.08);--glow-op:.7;--scroll:#BFDFCE;--hover-bg:rgba(72,187,120,.08);
  --brand-grad:linear-gradient(90deg,#2F855A,#48BB78);--btn-bg:#FFFFFF;
  --btn-g:linear-gradient(135deg,#38A169,#2F855A);--btn-g-shadow:0 8px 20px rgba(47,133,90,.28);
  --nav-on-bg:linear-gradient(135deg,#2F855A,#276749);--nav-on-line:#48BB78;
  --pri-bg:linear-gradient(135deg,#38A169,#2F855A);--pri-txt:#F0FFF6;
  --pri-shadow:0 4px 12px rgba(72,187,120,.3),inset 0 1px 0 rgba(220,255,235,.45);
  --focus:#48BB78;--focus-line:#48BB78;
  --sel-line:#C9E5D6;--sel-txt:#1A2E22;--sel-shadow:0 4px 12px rgba(47,133,90,.22);--up-line:#C9E5D6;
  --danger-line:#F5C2C2;--drop-line:#A7DCC0;--drop-hover:rgba(72,187,120,.06);
  --log-bg:#F7FCF9;--log-line:#D7EEE1;--log-txt:#2D3748;--row-line:#EFF7F2;--row-hover:rgba(72,187,120,.05);
  --ok-bg:#E6F6EC;--ok-line:#B5E0C4;--no-bg:#F2FAF5;--no-line:#D7EEE1;
  --run-bg:#EAF7F0;--run-line:#A7DCC0;--run-txt:#2F855A;
  --toast-bg:#FFFFFF;--toast-txt:#1A2E22;--toast-line:#D7EEE1;--toast-err-line:#F5C2C2;--toast-err-txt:#C53030;
  --pbar:linear-gradient(90deg,#48BB78,#2F855A);
  --rball:radial-gradient(circle at 34% 30%,#9FDFBD,#48BB78 58%,#276749);
  --rball-shadow:0 10px 30px rgba(47,133,90,.3);
  --cv-track:#DDF2E6;--cv-text:#1A2E22;--cv-label:#718F80;--cv-grid:#E7F4EE;
  --cv-line:#48BB78;--cv-fill:rgba(72,187,120,.22);--cv-fill0:rgba(72,187,120,0);--cv-fill2:rgba(72,187,120,.2);
  --cv-target:rgba(47,133,90,.6);--cv-base:rgba(47,133,90,.55);--cv-best:#B7791F;
  --cv-g1:#48BB78;--cv-g2:#2F855A;--cv-r1:#A7DCC0;--cv-r2:#276749;--cv-off:#A0AEC0;
  --lg-gate:#48BB78;--lg-base:#2F855A;--lg-target:#B7791F;
  --dr-ok:#2F855A;--dr-warn:#B7791F;--dr-fail:#C53030;--dr-fixed:#2F855A;
  --save-bg:linear-gradient(135deg,#38A169,#2F855A);--save-line:#48BB78;--save-txt:#F0FFF6;
  --save-hover:#2F855A;--save-shadow:0 4px 12px rgba(72,187,120,.3);
  --overlay:rgba(18,36,26,.5);--modal-grad:linear-gradient(165deg,#FFFFFF,#F2FAF5);
  --modal-line:#C9E5D6;--modal-shadow:0 24px 70px rgba(18,36,26,.22);
  --code-bg:#F0F7F3;--code-txt:#2F855A;--code-line:#C9E5D6;--code-hover:#E5F4EC;
  --close-hover-bg:#EEF8F2;--sep:#E7F4EE;--caret:#48BB78;
  --back-bg:#FFFFFF;--back-txt:#2F855A;--back-line:#C9E5D6;--back-hover:#48BB78;
  --back-hover-txt:#276749;--h1:#276749;--halo:rgba(72,187,120,.16);
  --ring-top:#2F855A;--status:#5F7A6C;--hint:#718F80;
  --chip-bg:#EEF8F2;--x:#718F80;--x-hover:#1A2E22;
  --seg-on:#EEF8F2;--go-bg:linear-gradient(135deg,#38A169,#2F855A);--go-txt:#F0FFF6;
  --go-shadow:0 8px 20px rgba(47,133,90,.28);--copy-bg:#FFFFFF;--copy-line:#C9E5D6;
  --active-line:#48BB78;--failed-line:#F5C2C2;--dot-bg:#F2FAF5;--dot-line:#C9E5D6;
  --dot-txt:#718F80;--dot-active-line:#2F855A;--done-line:#B5E0C4;--done-bg:#E6F6EC;
  --fail-dot-line:#F5C2C2;--fail-dot-bg:#FFF5F5;--retry-bg:linear-gradient(135deg,#38A169,#2F855A);
  --retry-txt:#F0FFF6;--retry-line:#48BB78;--retry-shadow:0 8px 20px rgba(47,133,90,.28);
  --foot:#718F80;--tbody:#2D4437;--agree-bg:linear-gradient(135deg,#38A169,#2F855A);
  --agree-txt:#F0FFF6;--agree-line:#48BB78;--spin:#2F855A;
  --agree-shadow:0 8px 20px rgba(47,133,90,.28);
  --adr-pill-bg:#FFFFFF;--adr-pill-txt:#2F855A;--adr-pill-line:#C9E5D6;--adr-pill-hover:#48BB78;--adr-pill-hover-txt:#12241A;
  --tag-txt:#2F855A;--tag-bg:#EEF8F2;--tag-line:#D7EEE1;--exp-hover:#2F855A;
  --ic-set-bg:#EEF8F2;--ic-set:#2F855A;--ic-pro-bg:#EEF8F2;--ic-pro:#48BB78;
  --ic-easy-bg:#EEF8F2;--ic-easy:#2F855A;--ic-call-bg:#EEF8F2;--ic-call:#2F855A;
  --shine:rgba(72,187,120,.08);
  --warn-bg:#FFFAF0;--warn-line:#F6E05E;
}
html[data-variant="green"] body{
  background-color:#F2FAF5;
  background-image:
    radial-gradient(900px 480px at 85% -10%,rgba(72,187,120,.14),transparent 60%),
    radial-gradient(800px 420px at -10% 110%,rgba(47,133,90,.10),transparent 60%);
  background-attachment:fixed;
}
html[data-variant="green"] .btn:not(.pri):not(.danger):not(.g){
  color:#2F855A;border-color:#A7DCC0;
}
html[data-variant="green"] .btn:not(.pri):not(.danger):not(.g):hover:not(:disabled){
  color:#276749;border-color:#48BB78;
}
html[data-variant="green"] ::-webkit-scrollbar-thumb{
  background:#BFDFCE;border-radius:6px;
}

/* ===== 春节: 暖白宣纸 + 中国红 + 鎏金 ===== */
html[data-season="spring"]{
  color-scheme:light;background-color:#FFF9F2;
  --bg:#FFF9F2;--card:#FFFDFA;--surface:#FFFDFA;--panel:#FFFDFA;--panel2:#FFF8EE;
  --head-bg:#FFF9F2;--header-bg:rgba(255,249,242,.94);--field:#FFFDF8;--field-line:#E8C9A0;
  --line:#EFD3BF;--tint:#FFF2E2;--tint2:#FBE4CB;--soft:#FFF2E2;--hover-line:#C9A227;
  --txt:#3B1F1F;--sub:#8B5E51;--dim:#9A7263;--muted:#8B5E51;--faint:#B08D7C;
  --strong:#4A2420;--dsc:#8B5E51;--arrow:#C9A227;--ic-bg:#FFF2E2;--h2:#8E1414;
  --brand:#B71C1C;--brand-d:#8E1414;--brand-l:#E05A4E;--on-brand:#FFF6E0;
  --green:#B71C1C;--green-d:#8E1414;--blue:#B71C1C;--accent:#B71C1C;--accent2:#C9A227;
  --red:#B71C1C;--amber:#C9A227;--ok:#2F7D5A;--warn:#B7791F;--err:#B71C1C;--err-soft:#B71C1C;
  --card-grad:linear-gradient(180deg,#FFFFFF,#FFFAF2);--card-line:#EFD3BF;
  --card-shadow:0 10px 28px rgba(140,20,20,.12),inset 0 1px 0 rgba(201,162,39,.35);
  --card-hover-line:#C9A227;--card-hover-shadow:0 16px 38px rgba(140,20,20,.18);
  --card-busy-line:#C9A227;--panel-grad:linear-gradient(180deg,#FFFFFF,#FFFAF2);
  --panel-shadow:0 10px 28px rgba(140,20,20,.12),inset 0 1px 0 rgba(201,162,39,.35);
  --on-accent:#FFF6E0;--ring:rgba(201,162,39,.22);--glow1:rgba(183,28,28,.16);
  --glow2:rgba(201,162,39,.14);--glow-op:.75;--scroll:#E8C9A0;--hover-bg:rgba(183,28,28,.06);
  --brand-grad:linear-gradient(90deg,#B71C1C,#C9A227);--btn-bg:#FFFDFA;
  --btn-g:linear-gradient(135deg,#D32F2F,#A31515);--btn-g-shadow:0 8px 20px rgba(160,20,20,.28);
  --nav-on-bg:linear-gradient(135deg,#B71C1C,#8E1414);--nav-on-line:#C9A227;
  --pri-bg:linear-gradient(135deg,#D32F2F,#A31515);--pri-txt:#FFF6E0;
  --pri-shadow:0 8px 20px rgba(160,20,20,.28),inset 0 1px 0 rgba(255,228,170,.45);
  --focus:#B71C1C;--focus-line:#C9A227;
  --sel-line:#E8C9A0;--sel-txt:#3B1F1F;--sel-shadow:0 4px 12px rgba(183,28,28,.22);--up-line:#E8C9A0;
  --danger-line:#F5C2C2;--drop-line:#E8C9A0;--drop-hover:rgba(183,28,28,.05);
  --log-bg:#FFFAF2;--log-line:#EFD3BF;--log-txt:#4A2420;--row-line:#F7E4D6;--row-hover:rgba(183,28,28,.05);
  --ok-bg:#FFF6E4;--ok-line:#E8C9A0;--no-bg:#FFF9F2;--no-line:#EFD3BF;
  --run-bg:#FFF2E2;--run-line:#E8C9A0;--run-txt:#8E1414;
  --toast-bg:#3B1F1F;--toast-txt:#FFF6E0;--toast-line:#E8C9A0;--toast-err-line:#8E1414;--toast-err-txt:#FFD9D9;
  --pbar:linear-gradient(90deg,#C9A227,#B71C1C);
  --rball:radial-gradient(circle at 34% 30%,#F6D27A,#C9A227 58%,#8E1414);
  --rball-shadow:0 10px 30px rgba(183,28,28,.3);
  --cv-track:#F7E4D6;--cv-text:#3B1F1F;--cv-label:#8B5E51;--cv-grid:#F3E6DA;
  --cv-line:#B71C1C;--cv-fill:rgba(183,28,28,.20);--cv-fill0:rgba(183,28,28,0);--cv-fill2:rgba(183,28,28,.18);
  --cv-target:rgba(47,125,90,.6);--cv-base:rgba(142,20,20,.5);--cv-best:#C9A227;
  --cv-g1:#B71C1C;--cv-g2:#C9A227;--cv-r1:#E8A0A0;--cv-r2:#8E1414;--cv-off:#C4A898;
  --lg-gate:#B71C1C;--lg-base:#C9A227;--lg-target:#2F7D5A;
  --dr-ok:#2F7D5A;--dr-warn:#C9A227;--dr-fail:#B71C1C;--dr-fixed:#8E1414;
  --save-bg:linear-gradient(135deg,#D32F2F,#A31515);--save-line:#E8B04B;--save-txt:#FFF6E0;
  --save-hover:#B71C1C;--save-shadow:0 8px 20px rgba(160,20,20,.28),inset 0 1px 0 rgba(255,228,170,.45);
  --overlay:rgba(59,31,31,.62);--modal-grad:linear-gradient(165deg,#FFFDF8,#FFF3E6);
  --modal-line:#E8C9A0;--modal-shadow:0 24px 70px rgba(59,31,31,.25);
  --code-bg:rgba(183,28,28,.06);--code-txt:#8E1414;--code-line:#E8C9A0;--code-hover:#FFF0E2;
  --close-hover-bg:#FFF2E2;--sep:#F3DED0;--caret:#C9A227;
  --back-bg:#FFFDFA;--back-txt:#B71C1C;--back-line:#E8C9A0;--back-hover:#B71C1C;
  --back-hover-txt:#B71C1C;--h1:#8E1414;--halo:rgba(183,28,28,.16);
  --ring-top:#B71C1C;--status:#8B5E51;--hint:#8B5E51;
  --chip-bg:#FFF2E2;--x:#8B5E51;--x-hover:#3B1F1F;
  --seg-on:#FFF2E2;--go-bg:linear-gradient(135deg,#D32F2F,#A31515);--go-txt:#FFF6E0;
  --go-shadow:0 8px 20px rgba(160,20,20,.28);--copy-bg:#FFFDFA;--copy-line:#E8C9A0;
  --active-line:#C9A227;--failed-line:#F5C2C2;--dot-bg:#FFF9F2;--dot-line:#E8C9A0;
  --dot-txt:#8B5E51;--dot-active-line:#B71C1C;--done-line:#E8C9A0;--done-bg:#FFF6E4;
  --fail-dot-line:#F5C2C2;--fail-dot-bg:#FFF5F5;--retry-bg:linear-gradient(135deg,#D32F2F,#A31515);
  --retry-txt:#FFF6E0;--retry-line:#E8B04B;--retry-shadow:0 8px 20px rgba(160,20,20,.28);
  --foot:#8B5E51;--tbody:#4A2420;--agree-bg:linear-gradient(135deg,#D32F2F,#A31515);
  --agree-txt:#FFF6E0;--agree-line:#E8B04B;--spin:#B71C1C;
  --agree-shadow:0 8px 20px rgba(160,20,20,.28);
  --adr-pill-bg:linear-gradient(135deg,#FFF7E8,#FFE9C9);--adr-pill-txt:#8E1414;
  --adr-pill-line:#E8B04B;--adr-pill-hover:#C9A227;--adr-pill-hover-txt:#6B0F0F;
  --tag-txt:#8E1414;--tag-bg:#FFF2E2;--tag-line:#E8C9A0;--exp-hover:#B71C1C;
  --ic-set-bg:#FFF2E2;--ic-set:#B71C1C;--ic-pro-bg:#FFF2E2;--ic-pro:#C9A227;
  --ic-easy-bg:#FFF2E2;--ic-easy:#B71C1C;--ic-call-bg:#FFF2E2;--ic-call:#B71C1C;
  --shine:rgba(183,28,28,.08);
}

/* 宣纸底纹: 柔和红金光晕 + 极淡的交叉纸纹 */
html[data-season="spring"] body{
  background-color:#FFF9F2;
  background-image:
    radial-gradient(1100px 520px at 50% -240px,rgba(183,28,28,.16),transparent 68%),
    radial-gradient(620px 360px at 100% 0%,rgba(201,162,39,.18),transparent 70%),
    radial-gradient(700px 420px at 0% 100%,rgba(183,28,28,.08),transparent 70%),
    repeating-linear-gradient(45deg,rgba(140,20,20,.030) 0 1px,transparent 1px 9px),
    repeating-linear-gradient(-45deg,rgba(201,162,39,.025) 0 1px,transparent 1px 11px),
    linear-gradient(180deg,#FFF9F2,#FFF3E6);
  background-attachment:fixed;
}

/* 卡片: 米白纸面 + 金色顶线 + 暖红投影 */
html[data-season="spring"] .card,
html[data-season="spring"] .hub-card,
html[data-season="spring"] .panel{
  background-image:linear-gradient(180deg,rgba(255,255,255,.98),rgba(255,250,242,.98));
  box-shadow:inset 0 1px 0 rgba(201,162,39,.42),0 10px 28px rgba(140,20,20,.12);
}
html[data-season="spring"] .hub-card:hover{
  box-shadow:inset 0 1px 0 rgba(201,162,39,.55),0 16px 38px rgba(140,20,20,.18);
}

/* 标题: 深红 + 金色笔触短线 + 菱形金印 */
html[data-season="spring"] .card h2,
html[data-season="spring"] .panel h2,
html[data-season="spring"] .st-sec{color:#8E1414;letter-spacing:.02em}
html[data-season="spring"] .card h2::before,
html[data-season="spring"] .panel h2::before{
  content:"";display:inline-block;width:8px;height:8px;margin-right:8px;border-radius:2px;
  background:linear-gradient(135deg,#B71C1C,#C9A227);transform:rotate(45deg);
}
html[data-season="spring"] .card h2::after{
  content:"";display:block;width:46px;height:3px;margin-top:7px;border-radius:3px;
  background:linear-gradient(90deg,#C9A227,#B71C1C 65%,rgba(183,28,28,0));
}

/* 顶部导航: 选中项像一枚红底金边的小印章 */
html[data-season="spring"] body[data-adr-page] .adr-topnav a:hover{
  background:rgba(183,28,28,.07);color:#8E1414;
}
html[data-season="spring"] body[data-adr-page] .adr-topnav a.on{
  background:linear-gradient(135deg,#B71C1C,#8E1414);color:#FFF6E0;
  box-shadow:0 4px 12px rgba(140,20,20,.22),inset 0 0 0 1px rgba(232,176,75,.5);
}

/* 启动器左侧栏: 金色分隔线 + 米白纸面 */
html[data-season="spring"] .rail{
  border-right-color:#E8C9A0;
  box-shadow:inset -1px 0 0 rgba(201,162,39,.28),6px 0 24px rgba(140,20,20,.06);
}
html[data-season="spring"] .rail-brand{color:#8E1414}
html[data-season="spring"] .rail-nav .r-doc:hover{color:#8E1414;background:rgba(183,28,28,.06)}

/* 输入框: 暖白纸面 + 金边焦点 */
html[data-season="spring"] input[type="text"],
html[data-season="spring"] input[type="number"],
html[data-season="spring"] input[type="password"],
html[data-season="spring"] select,
html[data-season="spring"] textarea{
  background-color:#FFFDF8;border-color:#E8C9A0;
  box-shadow:inset 0 1px 2px rgba(140,20,20,.05);
}
html[data-season="spring"] input:focus,
html[data-season="spring"] select:focus,
html[data-season="spring"] textarea:focus{
  border-color:#C9A227;outline:none;
  box-shadow:0 0 0 3px rgba(201,162,39,.18),inset 0 1px 2px rgba(140,20,20,.05);
}

/* 主按钮: 朱漆底 + 金边 + 内侧高光 */
html[data-season="spring"] .btn.g,
html[data-season="spring"] .btn.pri,
html[data-season="spring"] #save,
html[data-season="spring"] #st-save,
html[data-season="spring"] .st-jump,
html[data-season="spring"] .st-danger{
  border-color:#E8B04B;
  box-shadow:0 8px 20px rgba(160,20,20,.26),inset 0 1px 0 rgba(255,228,170,.5);
}
html[data-season="spring"] .st-danger{color:#B71C1C}
html[data-season="spring"] .btn:not(.pri):not(.danger):not(.g){
  color:#B71C1C;border-color:#E8C9A0;
}
html[data-season="spring"] .btn:not(.pri):not(.danger):not(.g):hover:not(:disabled){
  color:#8E1414;border-color:#C9A227;
}
html[data-season="spring"] .btn.w:not(.pri):not(.danger){
  color:#B71C1C;border-color:#E8C9A0;background:var(--surface,#FFFDFA);
}
html[data-season="spring"] .btn.w:not(.pri):not(.danger):hover:not(:disabled){
  color:#8E1414;border-color:#C9A227;background:#FFF7E8;
}

/* 滚动条: 金红渐变 */
html[data-season="spring"] ::-webkit-scrollbar-thumb{
  background:linear-gradient(180deg,#C9A227,#B71C1C);border-radius:8px;
}
html[data-season="spring"] ::-webkit-scrollbar-track{background:rgba(255,249,242,.8)}
html[data-season="spring"] .st-pane::-webkit-scrollbar-thumb,
html[data-season="spring"] .tbody::-webkit-scrollbar-thumb{
  background:linear-gradient(180deg,#E8C9A0,#C9A227);
}
html[data-season="spring"] .st-pane::-webkit-scrollbar-track,
html[data-season="spring"] .tbody::-webkit-scrollbar-track{background:transparent}
html[data-season="spring"] #enterLoad{background:rgba(255,249,242,.78)}

/* ===== 节庆装饰层: 顶栏红金线 / 窗花边框 / 祥云角花 / 金色飘尘 ===== */
#adr-spring-decor{
  position:fixed;inset:0;pointer-events:none;z-index:9990;overflow:hidden;
}
#adr-spring-decor .adr-spring-band{
  position:absolute;top:0;left:0;right:0;height:4px;
  background:linear-gradient(90deg,#7E0F0F,#B71C1C 22%,#C9A227 50%,#B71C1C 78%,#7E0F0F);
  box-shadow:0 0 22px rgba(183,28,28,.35);
}
#adr-spring-decor .adr-spring-band.bottom{top:auto;bottom:0;height:2px;opacity:.7}
#adr-spring-decor .adr-spring-frame{
  position:absolute;inset:7px;border:1px solid rgba(201,162,39,.55);border-radius:16px;
  box-shadow:inset 0 0 0 1px rgba(183,28,28,.10),inset 0 0 48px rgba(201,162,39,.06);
}
#adr-spring-decor .adr-spring-lattice{
  position:absolute;inset:0;opacity:.75;
  background-image:
    repeating-linear-gradient(0deg,rgba(183,28,28,.05) 0 1px,transparent 1px 56px),
    repeating-linear-gradient(90deg,rgba(183,28,28,.05) 0 1px,transparent 1px 56px),
    repeating-linear-gradient(45deg,rgba(201,162,39,.035) 0 1px,transparent 1px 40px),
    repeating-linear-gradient(-45deg,rgba(201,162,39,.035) 0 1px,transparent 1px 40px);
  -webkit-mask-image:radial-gradient(ellipse at 50% 0%,#000 0%,transparent 72%);
  mask-image:radial-gradient(ellipse at 50% 0%,#000 0%,transparent 72%);
}
#adr-spring-decor .adr-spring-corner{
  position:absolute;width:72px;height:72px;opacity:.5;
  background-image:url("${CLOUD_URI}");background-repeat:no-repeat;background-size:contain;
}
#adr-spring-decor .adr-spring-corner.tl{top:14px;left:14px}
#adr-spring-decor .adr-spring-corner.tr{top:14px;right:14px;transform:rotate(90deg)}
#adr-spring-decor .adr-spring-corner.br{bottom:14px;right:14px;transform:rotate(180deg)}
#adr-spring-decor .adr-spring-corner.bl{bottom:14px;left:14px;transform:rotate(270deg)}
#adr-spring-decor .adr-spring-dust{
  position:absolute;top:-12px;left:var(--x,10%);width:var(--s,4px);height:var(--s,4px);
  border-radius:50%;opacity:0;
  background:radial-gradient(circle,#F6D27A,#C9A227 60%,rgba(201,162,39,0));
  animation:adrSpringFall var(--d,16s) linear infinite;animation-delay:var(--delay,0s);
}
@keyframes adrSpringFall{
  0%{transform:translate3d(0,-16px,0) scale(.7);opacity:0}
  12%{opacity:.5}
  80%{opacity:.3}
  100%{transform:translate3d(var(--drift,18px),105vh,0) scale(1);opacity:0}
}
@media (max-width:620px){
  #adr-spring-decor .adr-spring-corner{width:52px;height:52px}
  #adr-spring-decor .adr-spring-frame{inset:5px;border-radius:12px}
  #adr-spring-decor .adr-spring-dust{display:none}
}
@media (prefers-reduced-motion:reduce){
  #adr-spring-decor .adr-spring-dust{display:none}
}
`;
  (document.head || root).appendChild(st);

  // 装饰 DOM (只挂在允许的页面; 通知/加载/预热这类小窗不挂)
  const DECOR_ID = "adr-spring-decor";
  function decorAllowed() {
    let p = "";
    try { p = (location.pathname || "").toLowerCase(); } catch (_) { return true; }
    return !/(notify|loading|prewarm)\.html$/.test(p);
  }
  function syncDecor() {
    if (!document.body) return;
    const on = cur === SPRING && decorAllowed();
    const old = document.getElementById(DECOR_ID);
    if (!on) {
      if (old && old.parentNode) old.parentNode.removeChild(old);
      return;
    }
    if (old) return;
    const d = document.createElement("div");
    d.id = DECOR_ID;
    d.setAttribute("aria-hidden", "true");
    d.innerHTML =
      '<i class="adr-spring-band"></i>' +
      '<i class="adr-spring-lattice"></i>' +
      '<i class="adr-spring-frame"></i>' +
      '<i class="adr-spring-corner tl"></i><i class="adr-spring-corner tr"></i>' +
      '<i class="adr-spring-corner bl"></i><i class="adr-spring-corner br"></i>' +
      '<i class="adr-spring-dust" style="--x:9%;--d:19s;--delay:-2s;--s:3px;--drift:24px"></i>' +
      '<i class="adr-spring-dust" style="--x:24%;--d:15s;--delay:-7s;--s:4px;--drift:-18px"></i>' +
      '<i class="adr-spring-dust" style="--x:47%;--d:22s;--delay:-11s;--s:3px;--drift:30px"></i>' +
      '<i class="adr-spring-dust" style="--x:68%;--d:17s;--delay:-4s;--s:4px;--drift:-24px"></i>' +
      '<i class="adr-spring-dust" style="--x:86%;--d:20s;--delay:-13s;--s:3px;--drift:20px"></i>' +
      '<i class="adr-spring-band bottom"></i>';
    document.body.appendChild(d);
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", syncDecor);
  } else {
    syncDecor();
  }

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
    syncDecor();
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
