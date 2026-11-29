/* sfx.js — 内置界面音效（代码合成，不依赖音频文件）。
 *
 * 2026-11-28: 用户反馈顶部通知「错误 / 报警 / 完成」听感区分度不够。改为按
 * 「音高走向 + 节奏 + 音色」三个维度拉开差距的合成音（不再读 assets/sfx/*.wav）：
 *   ok     完成 : 上扬双音  659→988Hz  干净正弦，轻盈收尾
 *   err    错误 : 低沉下行  392→262Hz  柔和方波，沉重、"失败"
 *   warn   报警 : 高频四连  988Hz×3 + 1319Hz，急促、紧迫
 *   notify 提示 : 单音 1046Hz，中性提醒
 *   enter  进入 : 单短音 760Hz
 * 音量（存 localStorage，由启动器设置页的两个滑块写入，互不影响）：
 *   adr_sfx_vol     界面音效，默认 60（0–100）
 *   adr_notify_vol  顶部通知，默认 100（0–100）
 * 开关：localStorage["adr_sound"] !== "0"（默认开）。
 * 用法：ADR_SFX.play("ok") / ADR_SFX.playAlert("err", { ms: 700 })
 * 说明：浏览器自动播放策略下首次点击前的提示音可能被静默拒绝，这里统一
 *       catch，不影响交互。
 */
(function () {
  var RATE = 22050;
  // 每个音: [频率Hz, 时长ms, 间隔ms, 波形]
  var SCORES = {
    enter: [[760, 70, 0, "sine"]],
    ok: [[659.25, 110, 20, "sine"], [987.77, 190, 0, "sine"]],
    err: [[392, 160, 20, "square"], [261.63, 280, 0, "square"]],
    warn: [[987.77, 80, 55, "square"], [987.77, 80, 55, "square"],
           [987.77, 80, 55, "square"], [1318.51, 140, 0, "square"]],
    notify: [[1046.5, 130, 0, "sine"]],
  };
  var VOL_KEYS = { sfx: ["adr_sfx_vol", 60], notify: ["adr_notify_vol", 100] };
  var cache = {};   // 音名 -> blob URL
  var pool = {};    // kind:音名 -> Audio

  function enabled() {
    try { return localStorage.getItem("adr_sound") !== "0"; } catch (_) { return true; }
  }

  function clamp100(v) {
    v = Math.round(Number(v));
    if (!isFinite(v)) return NaN;
    return Math.max(0, Math.min(100, v));
  }

  function volume(kind) {
    var spec = VOL_KEYS[kind] || VOL_KEYS.sfx;
    try {
      var raw = localStorage.getItem(spec[0]);
      // 未设置过时 getItem 返回 null; 直接 Number(null) 会变成 0 → 默认静音。
      if (raw == null || raw === "") return spec[1];
      var v = clamp100(raw);
      if (!isNaN(v)) return v;
    } catch (_) {}
    return spec[1];
  }

  function setVolume(kind, v) {
    var spec = VOL_KEYS[kind] || VOL_KEYS.sfx;
    v = clamp100(v);
    if (isNaN(v)) v = spec[1];
    try { localStorage.setItem(spec[0], String(v)); } catch (_) {}
    return v;
  }

  // 合成一个音的采样: 4ms 起音包络 + 幂次衰减 (尾部归零, 不产生爆音)
  function render(name) {
    var notes = SCORES[name] || SCORES.notify;
    var total = 0;
    notes.forEach(function (n) { total += n[1] + n[2]; });
    var buf = new Float32Array(Math.round(total * RATE / 1000) + 1);
    var pos = 0;
    notes.forEach(function (n) {
      var freq = n[0], cnt = Math.round(n[1] * RATE / 1000);
      var attack = Math.max(1, Math.round(0.004 * RATE));
      for (var i = 0; i < cnt && pos + i < buf.length; i++) {
        var s = Math.sin(2 * Math.PI * freq * i / RATE);
        if (n[3] === "square") s = Math.tanh(3 * s); // 柔和方波: 更硬的音色
        var env = Math.min(1, i / attack) * Math.pow(1 - i / cnt, 1.8);
        buf[pos + i] += s * env * 0.9;
      }
      pos += Math.round((n[1] + n[2]) * RATE / 1000);
    });
    return toWav(buf);
  }

  // 16bit 单声道 PCM WAV -> blob URL (与 <audio> 播放路径一致, 兼容现有自动播放策略)
  function toWav(buf) {
    var n = buf.length, bytes = 44 + n * 2;
    var ab = new ArrayBuffer(bytes), dv = new DataView(ab);
    function ascii(off, s) {
      for (var i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
    }
    ascii(0, "RIFF"); dv.setUint32(4, bytes - 8, true); ascii(8, "WAVE");
    ascii(12, "fmt "); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true);
    dv.setUint16(22, 1, true); dv.setUint32(24, RATE, true);
    dv.setUint32(28, RATE * 2, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
    ascii(36, "data"); dv.setUint32(40, n * 2, true);
    for (var i = 0; i < n; i++) {
      var v = Math.max(-1, Math.min(1, buf[i]));
      dv.setInt16(44 + i * 2, v * 32767, true);
    }
    return URL.createObjectURL(new Blob([ab], { type: "audio/wav" }));
  }

  function el(kind, name) {
    var k = kind + ":" + name;
    var a = pool[k];
    if (!a) {
      cache[name] = cache[name] || render(name);
      a = pool[k] = new Audio(cache[name]);
    }
    return a;
  }

  // 界面音效 (音量取 adr_sfx_vol)
  function play(name) {
    if (!enabled()) return;
    var key = SCORES[name] ? name : (name === "info" ? "notify" : "ok");
    var v = volume("sfx") / 100;
    if (v <= 0) return;
    try {
      var a = el("ui", key);
      a.volume = v; a.loop = false; a.currentTime = 0;
      var p = a.play();
      if (p && p.catch) p.catch(function () {});
    } catch (_) { /* 非桌面环境或无音频设备 */ }
  }

  // 顶部通知音 (音量取 adr_notify_vol): 单次播放, 最长 0.8 秒
  // 2026-11-28: 用户反馈警报音太长 → 取消循环, 单次播完即止 (err 460ms / warn 545ms)
  function playAlert(name, opt) {
    if (!enabled()) return null;
    var key = name === "err" ? "err" : (name === "warn" ? "warn" : "ok");
    var v = volume("notify") / 100;
    if (v <= 0) return null;
    var a;
    try {
      a = el("alert", key);
      a.volume = v; a.loop = false; a.currentTime = 0;
      var p = a.play();
      if (p && p.catch) p.catch(function () {});
    } catch (_) { return null; }
    var ms = Math.min(800, (opt && opt.ms) || 700);
    clearTimeout(a._adrStop);
    a._adrStop = setTimeout(stop, ms);
    function stop() {
      clearTimeout(a._adrStop);
      try { a.pause(); a.currentTime = 0; } catch (_) {}
    }
    return { stop: stop };
  }

  function set(on) {
    try { localStorage.setItem("adr_sound", on ? "1" : "0"); } catch (_) {}
  }

  window.ADR_SFX = {
    play: play,
    playAlert: playAlert,
    set: set,
    enabled: enabled,
    volume: volume,
    setVolume: setVolume,
  };
})();
