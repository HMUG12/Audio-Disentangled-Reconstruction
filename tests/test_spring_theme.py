"""春节主题: 日期窗口 / 双副本一致 / 文案与文档白名单。

日期窗口是纯前端逻辑 (theme.js), 这里用 Node 直接执行同一份脚本做边界验证;
没有 Node 的环境跳过执行类断言, 只保留静态一致性检查。
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from adr.server.docs_api import DOC_CATALOG

REPO = Path(__file__).resolve().parents[1]
SERVER_THEME = REPO / "adr" / "server" / "static" / "theme.js"
DESKTOP_THEME = REPO / "desktop" / "src" / "theme.js"

_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[2], 'utf8');
const noop = function () {};
const el = { style: {}, textContent: '', setAttribute: noop, appendChild: noop, removeAttribute: noop };
const root = { lang: 'zh', setAttribute: noop, removeAttribute: noop, appendChild: noop };
const store = {
  _d: {},
  getItem: function (k) { return this._d[k] === undefined ? null : this._d[k]; },
  setItem: function (k, v) { this._d[k] = String(v); },
  removeItem: function (k) { delete this._d[k]; }
};
const win = { addEventListener: noop, dispatchEvent: noop };
const ctx = {
  window: win,
  document: {
    documentElement: root,
    head: { appendChild: noop },
    body: { appendChild: noop },
    createElement: function () { return el; },
    getElementById: function () { return null; }
  },
  localStorage: store,
  console: console,
  Date: Date,
  CustomEvent: function () {}
};
vm.runInNewContext(code, ctx);
const t = ctx.window.adrTheme;
function at(y, m, d, h) { return new Date(y, m - 1, d, h || 0, 0, 0, 0); }
function season(y, m, d, h) {
  const s = t.springSeason(at(y, m, d, h));
  return s ? s.year : null;
}
console.log(JSON.stringify({
  before: season(2027, 2, 1, 23),
  start: season(2027, 2, 2, 0),
  lastDay: season(2027, 2, 20, 23),
  after: season(2027, 2, 21, 0),
  summer: season(2027, 6, 1, 12),
  namesIn: t.names(at(2027, 2, 2, 12)),
  namesOut: t.names(at(2027, 2, 1, 12))
}));
"""


def test_theme_js_copies_are_identical():
    assert SERVER_THEME.read_bytes() == DESKTOP_THEME.read_bytes()
    text = SERVER_THEME.read_text(encoding="utf-8")
    assert "springSeason" in text and "data-season" in text
    assert "adr.spring.optout" in text


def test_spring_window_boundaries(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed; boundary check skipped")
    harness = tmp_path / "spring_harness.js"
    harness.write_text(_HARNESS, encoding="utf-8")
    proc = subprocess.run(
        [node, str(harness), str(SERVER_THEME)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    # 除夕 2027-02-05: 前 3 天 = 02-02 00:00 起; 元宵 02-20 全天; 02-21 起结束
    assert data["before"] is None
    assert data["start"] == 2027
    assert data["lastDay"] == 2027
    assert data["after"] is None
    assert data["summer"] is None
    # 只有窗口内才把春节列进可选主题
    assert "spring" in data["namesIn"]
    assert "spring" not in data["namesOut"]


_AUTO_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[2], 'utf8');
const noop = function () {};
function run(prefill, fixed) {
  const el = { style: {}, textContent: '', setAttribute: noop, appendChild: noop, removeAttribute: noop };
  const root = { lang: 'zh', setAttribute: noop, removeAttribute: noop, appendChild: noop };
  const store = {
    _d: Object.assign({}, prefill || {}),
    getItem: function (k) { return this._d[k] === undefined ? null : this._d[k]; },
    setItem: function (k, v) { this._d[k] = String(v); },
    removeItem: function (k) { delete this._d[k]; }
  };
  class FakeDate extends Date {
    constructor(...a) { if (a.length === 0) super(fixed); else super(...a); }
  }
  const win = { addEventListener: noop, dispatchEvent: noop };
  const ctx = {
    window: win,
    document: {
      documentElement: root,
      head: { appendChild: noop },
      body: { appendChild: noop },
      createElement: function () { return el; },
      getElementById: function () { return null; }
    },
    localStorage: store,
    console: console,
    Date: FakeDate,
    CustomEvent: function () {}
  };
  vm.runInNewContext(code, ctx);
  return { theme: ctx.window.adrTheme.get(), store: store._d };
}
console.log(JSON.stringify({
  emptyWindow: run({}, '2027-02-02T10:00:00'),
  preWindow: run({ 'adr.theme': 'classic' }, '2027-02-01T23:00:00'),
  autoFromClassic: run({ 'adr.theme': 'classic' }, '2027-02-02T00:00:00'),
  optout: run({ 'adr.theme': 'classic', 'adr.spring.optout': '2027' },
              '2027-02-02T00:00:00'),
  afterRestore: run({ 'adr.theme': 'spring', 'adr.theme.prev': 'classic' },
                    '2027-02-21T00:00:00'),
  duringSpring: run({ 'adr.theme': 'spring' }, '2027-02-10T12:00:00')
}));
"""


def test_spring_auto_switch_and_restore(tmp_path):
    """自动切换只在窗口内发生; 手动选过后本届不再打断; 节后恢复原主题。"""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed; auto-switch check skipped")
    harness = tmp_path / "spring_auto.js"
    harness.write_text(_AUTO_HARNESS, encoding="utf-8")
    proc = subprocess.run(
        [node, str(harness), str(SERVER_THEME)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    d = json.loads(proc.stdout.strip().splitlines()[-1])
    assert d["emptyWindow"]["theme"] == "spring"
    assert d["emptyWindow"]["store"]["adr.theme"] == "spring"
    assert d["preWindow"]["theme"] == "classic"
    assert d["autoFromClassic"]["theme"] == "spring"
    assert d["autoFromClassic"]["store"]["adr.theme.prev"] == "classic"
    # 用户本届手动选过 classic → 不再被自动切回
    assert d["optout"]["theme"] == "classic"
    # 元宵节后: spring 失效并恢复节前主题
    assert d["afterRestore"]["theme"] == "classic"
    assert "adr.theme" not in d["afterRestore"]["store"]
    assert d["duringSpring"]["theme"] == "spring"


def test_theme_labels_exist():
    i18n = (REPO / "adr" / "server" / "static" / "i18n.js").read_text(encoding="utf-8")
    assert "common.theme_spring" in i18n
    settings_i18n = (REPO / "adr" / "server" / "static" / "i18n-settings.js").read_text(
        encoding="utf-8")
    assert "settings.theme_spring" in settings_i18n


def test_settings_tutorial_in_catalog_and_files_exist():
    assert "settings" in DOC_CATALOG
    for rel in DOC_CATALOG["settings"].paths.values():
        assert (REPO / rel).is_file(), rel
