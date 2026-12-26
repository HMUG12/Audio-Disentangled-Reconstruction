# Settings Tutorial (Beginner)

> Keywords: settings, buttons, configuration, tutorial, beginner, switch, input, microphone, recording, VRAM, port, key, API Key, notification, sound, theme, language, autostart, download, account, password, save, reset, Spring Festival

This tutorial explains one thing only: **what every button, switch and input box in Settings does, and how to fill it in**. No technical background needed — just follow along.

If the app is not installed yet, read Quick Start first. If something is failing, read Troubleshooting.

---

## 0. There are two "Settings" places

ADR Studio has two settings surfaces. They are not the same:

| Entry | Where to open it | What it controls |
| --- | --- | --- |
| **Global Settings** | The "Settings" button at the top right of the launcher | The whole app: engine, network, downloads, account, security, autostart |
| **Console Settings page** | "Settings" inside a console, or launcher → Global Settings → Appearance & Language → Synthesis defaults | The default sound result: voice, speed, export format |

In short: **Global Settings controls how the app runs; Console Settings controls how the voice comes out**.

Both pages have a Save button at the bottom. Save before closing, or your changes are lost.

---

## 1. Global Settings: all nine pages

Open the launcher → "Settings" at the top right. There are nine pages on the left.

### 1.1 Appearance & Language

| Control | What it does | How to choose |
| --- | --- | --- |
| **UI theme** | Changes the colors. | "Light blue (default)" is the cleanest; "Classic green" is the old palette; a "Spring Festival" option appears around Chinese New Year. |
| **Console language** | Chinese / English for the whole UI. | Pick what you prefer. |
| **UI sound effects** (checkbox) | Plays soft sounds on clicks, entering the console and engine-ready. | Uncheck if you like silence. |
| **UI sound volume** (slider) | Volume of those sounds. | Default 60%; you can preview while dragging. |
| **Top notification volume** (slider) | Volume of the desktop top "error / warning / done" banners, separate from UI sounds. | Default 100%. The two volumes do not affect each other. |
| **Synthesis defaults** (button) | Jumps to the console Settings page for default synthesis parameters. | Leave it alone if unsure. |

Note: sound switches and both volumes take effect **immediately**. Theme and language sync after you Save and refresh any open console page.

### 1.2 Engine & Concurrency

This page controls how much work runs at once and how much VRAM is used. Click "Restart engine" at the top after changing.

| Control | What it does | How to choose |
| --- | --- | --- |
| **Concurrency** | How many clips can be synthesized at once. Higher is faster but uses more VRAM. | "Auto (by hardware)" if unsure; "Low resource" or "Lean" on small GPUs. |
| **VRAM limit ratio** | Caps how much VRAM this app may use, so it does not starve other apps. | Empty = no limit; 0.6–0.8 when running several apps. |
| **Autopilot** | Adjusts batch size and scheduling from VRAM and load at runtime. | Keep it on; turn it off only if unstable. |
| **Streaming first-chunk length** | Maximum characters in the first streamed chunk. | Empty or 0 = default 14. Smaller starts faster. |
| **Long-sentence splitting** | Splits a long sentence without punctuation every N characters. | Empty or 0 = default 40. Smaller is safer; larger is smoother but uses more VRAM. |

### 1.3 Calls & Network

| Control | What it does | How to choose |
| --- | --- | --- |
| **Expose to LAN** | Lets other software on the same network connect to this PC. | Leave off for local-only use; turn on when another device must connect. |
| **LAN address / engine URL** | Shown after enabling; fill it into the other software. | The "Copy" link copies it. |
| **API Key** | Access key. Multiple keys are separated by commas. | Empty = no auth (fine for local-only); set one when exposing to LAN. |

After enabling LAN, the other side must send:

```text
Authorization: Bearer YOUR_KEY
```

### 1.4 Voice & Data

| Control | What it does | How to choose |
| --- | --- | --- |
| **Data directory** | Where voice profiles, models and training outputs live. | Empty = default (`%LOCALAPPDATA%\ADR\data`). |
| **Current + Open** | Shows the directory in use; "Open" opens it in Explorer. | Changing the directory does not migrate old files; copy them manually. |
| **Default voice profile** | The profile preselected for new synthesis. | Empty = choose every time; type or pick from the list. |

### 1.5 Download & Startup

| Control | What it does | How to choose |
| --- | --- | --- |
| **Model download source** | Where the pretrained base model is downloaded from. | In mainland China, choose "hf-mirror" for a steadier download. |
| **Start with Windows** | Opens ADR automatically after login. | Enable if you use it daily; leave off to save boot time. |
| **Download speed limit** | Caps download speed in MB/s. | Empty or 0 = unlimited; 5–20 if you do not want it to saturate your connection. |

Model downloads use the built-in multi-threaded resumable downloader; the thread count (1–16, default 4) lives in the console settings page under **Training & Downloads**. The first download from the Pro model library forces you to pick it once (default 4); saving on this settings page also counts as the first-time choice. Downloads and training both show speed and estimated time remaining. Model-library downloads try the hf-mirror mirror first and fall back to the official source automatically; a stale, unreachable proxy in the environment is bypassed for a direct connection; progress appears within seconds of clicking download, failures show the reason, and a model row resets after cancel or failure.

### 1.6 Safety & Protection

| Control | What it does | How to choose |
| --- | --- | --- |
| **Audit log** | Records upload, enrollment and synthesis events in `logs/audit.log`; no text or voiceprint plaintext. | Recommended on shared PCs. |
| **Tag distributed WAV as AI-generated** | Writes an "AI generated" marker into exported WAV files; on by default. | Usually keep it on. |
| **Password required to open Global Settings** | Asks for the local account password every time Settings opens. | Enable if others might change things; cannot be enabled until you have set your own local account password. |
| **Password required to export model packs** | Verifies the password on every model export. | On by default; turn it off if you do not need password protection. |

Both use the password from "Local account". The legacy built-in password is no longer accepted for sign-in, so set your own local password before enabling them.

### 1.7 Advanced

This page is for **troubleshooting**. Keep every item at its default unless you are debugging.

| Control | What it does | How to choose |
| --- | --- | --- |
| **Service port** | Internal service port. | 0 = default 9881 with automatic fallback; or set one manually. |
| **NUMBA cache directory** | Moves the cache when warmup hangs on numba. | Empty normally; set a writable folder only while debugging. |
| **Inference device** | GPU or CPU. | "Auto" by default; force CPU to diagnose GPU problems. |
| **CPU thread cap** | Maximum CPU threads. | 0 = PyTorch uses physical cores; lower it to save power. |
| **Log level** | How verbose logs are. | Keep INFO normally; DEBUG while debugging (much larger logs). |
| **Training data loader workers** | Worker processes for loading training data. | 0–2 on Windows; 0 = main process. |
| **t2s CUDA Graph acceleration** | About 3.77× faster but with quality loss. | Off by default; enable only if speed matters most. |
| **CPU compatibility mode** | Mitigates crashes on 13th/14th-gen Intel CPUs. | Off unless you see crashes; enabling lowers performance slightly. |

### 1.8 Local Account

| Control | What it does | How to use |
| --- | --- | --- |
| **Current account** | Shows the local login name. | Unlocks this PC only; never uploaded. |
| **Old password / username / new password** | Changes the local account. | Old password is required; new password at least 6 characters. |
| **Save account** | Applies the change. | Click after editing. |
| **Sign out** | Signs out of the local account. | Use when someone else takes over the PC. |

The password is stored on this machine only. The prefilled account is `ADR`, and you must set your own password on first use (the legacy built-in `Adr12345@` is no longer accepted for sign-in). Five wrong attempts lock sign-in for 60 seconds; resetting asks for the current password, or you can manually delete `.local_account` in your data folder and restart if it is truly lost.

### 1.9 Data & Reset

| Control | What it does | Note |
| --- | --- | --- |
| **Restore initial state** | Clears all settings, theme/language and onboarding, then runs first-start again. | Voice profiles, models, training outputs and logs are kept. |

---

## 2. Console Settings page: make the default voice better

Open "Settings" from the console, or jump from launcher → Global Settings → Appearance & Language → Synthesis defaults.

**These values only affect newly opened synthesis pages; they do not change the defaults of external API callers.** Click Save at the bottom when done.

### 2.1 Synthesis defaults

| Control | Plain explanation | Suggestion |
| --- | --- | --- |
| **Candidates (top_k)** | How many candidates to sample from. Larger is more flexible and slower. | Default 15; 10–15 for stability. |
| **Nucleus threshold (top_p)** | How much probability mass to keep. Smaller is more conservative. | Default 1.0; 0.9 for stability. |
| **Temperature** | Higher is more varied, lower is flatter. | Default 1.0; 0.8–1.0 for narration. |
| **Speed factor** | 1.0 is normal, above 1 is faster, below 1 is slower. | Default 1.0; try 0.9 or 1.1. |
| **Random seed** | -1 = random each time; a fixed number = reproducible results. | Fix it to reproduce the same take. |
| **Repetition penalty** | Reduces repeated sounds. Too high sounds stiff. | Default 1.35; raise slightly if repeats appear. |
| **Default export format** | WAV is lossless; MP3 / OGG are smaller. | WAV for yourself, MP3 for sharing. |
| **Streaming** | Off = return the complete audio at once; On / Auto = stream while generating. | Choose "Off" if unsure. |

### 2.2 Voice & Model

| Control | What it does | How to choose |
| --- | --- | --- |
| **Default voice profile** | Voice used by default for new synthesis. | Empty = follow the engine default. |
| **Default synthesis language** | Chinese / English; affects voice matching and pronunciation. | Match the language of your material. |

### 2.3 Interface

| Control | What it does | How to use |
| --- | --- | --- |
| **Theme** | Shows the current theme; click "Switch theme" to cycle. | A Spring Festival palette appears around Chinese New Year. |
| **Language** | Shows the current language; click "Switch language". | Applies immediately. |
| **Preview in the beginner console** | Opens the beginner console. | Preview only; does not change settings. |

### 2.4 Training & Downloads

| Control | What it does | How to choose |
| --- | --- | --- |
| **Allow CPU training** | Lets the training page run training on CPU when no usable NVIDIA GPU is available. | Off by default; while off the training page blocks the run with an explanation. Turn it on only if you have no NVIDIA card and must train here — CPU training is very slow (hours). |
| **Download threads** | How many parallel segments model downloads use, 1–16, default 4. Supports resume after interruption. | Raise it to 8 or more on a fast connection. Saving here once counts as the first-time choice, so later downloads no longer ask. |
| **Export author** | Default author name embedded in exported models (max 64 chars). | Use your name or usual handle; required for distribution models (`.adrmodel`), still editable in the export dialog. |

### 2.5 Security / Advanced / About

| Control | What it does |
| --- | --- |
| **Password required to export model packs** | Linked to the same switch in Global Settings; uses the local account password. |
| **UI motion** | Turning it off reduces transitions, smoother on remote desktops or low-end PCs. |
| **Onboarding completed** | Turning it off replays the beginner guide next time. |
| **About** | Shows API version, service name, settings schema version and last save time. |
| **Restore defaults / Save** | Restore defaults resets this page's synthesis values; Save writes them. |

---

## 3. When do changes take effect?

| Change | How it takes effect |
| --- | --- |
| Sound switches, both volumes | Immediately; no save needed. |
| Theme, language | After Save; refresh any open console page. |
| Synthesis defaults | After Save; applies to newly opened synthesis pages. |
| Training & Downloads (CPU training switch, download threads, export author) | After Save; applies to the next download / training run / export immediately. |
| Model download source and download limit (Download & Startup) | After Save; applies to the next model download (also read by the prewarm page). |
| Engine, advanced, port, inference device | After Save, click "Restart engine". |
| LAN access, API Key | After Save, restart the engine. |
| Account password | Immediately after "Save account". |

---

## 4. Common setups (copy these)

### 4.1 Modest PC, just want stable output

1. Global Settings → Engine & Concurrency → concurrency "Low resource (single)".
2. VRAM limit ratio `0.7`.
3. Leave streaming chunk and long-sentence splitting empty.
4. Advanced → keep t2s CUDA Graph off.
5. Save → Restart engine.

### 4.2 Let other software call it over LAN

1. Global Settings → Calls & Network → check "Expose to LAN".
2. Enter a memorable key, e.g. `my-adr-2026`.
3. Save → Restart engine.
4. Copy the engine URL into the other software and send `Authorization: Bearer my-adr-2026`.

### 4.3 Base model downloads are slow

1. Console Settings → Training & Downloads → raise **Download threads** to 8 or 12 (1–16, default 4).
2. Global Settings → Download & Startup → source "hf-mirror".
3. Clear the speed limit if needed.
4. Save and download again; the page shows speed and estimated time remaining, and an interrupted download resumes where it stopped.

### 4.4 Reproduce the same voice take

1. Console Settings → Synthesis defaults.
2. Set a fixed seed, e.g. `12345`.
3. Save.
4. The same text and voice will now be closer each time.

### 4.5 Port is occupied and the app will not start

1. Global Settings → Advanced → service port `0` (pick a free port automatically).
2. Or set an uncommon port such as `9888`.
3. Save → Restart engine.

---

## 5. Spring Festival theme: when it appears and how to turn it off

- **Appears automatically**: three days before Chinese New Year's Eve, the app switches to the Spring Festival palette (Chinese red + gold + warm white).
- **You can switch back**: during the festival, a "Spring Festival" option appears in Theme; choose Light blue or Classic to leave it.
- **Ends automatically**: after the Lantern Festival (the 15th day of the first lunar month), the option disappears and the previous theme returns.
- **Hands-off**: if you never touch the theme, it appears and disappears on its own.

No network is needed, and your voice profiles and models are untouched.

---

## 6. FAQ

**Why is there no "microphone" setting?**
Recording happens in the Pro console's Voice Cloning page, not in Settings. Settings only covers how the app runs and its defaults.

**I changed something and nothing happened.**
See section 3. Engine items need "Restart engine"; theme and language need a page refresh; temporary tweaks in the console are not saved automatically.

**I forgot the local account password.**
You can reset the account password on the warmup page. Voice profiles and training outputs are preserved.

**It says out of VRAM.**
Lower concurrency to "Low resource", set a VRAM limit, turn off CUDA Graph, or switch inference to CPU to get it running.

**I want a full factory reset.**
Global Settings → Data & Reset → Restore initial state. It only clears settings and onboarding, not your voices or models.

**Can I preview the Spring Festival palette early?**
No. It only appears automatically three days before Chinese New Year's Eve; the option is hidden at other times so it does not disturb daily use.

---

## 7. One-line summary

- How the app runs → **Launcher → Global Settings**.
- How the voice comes out → **Console → Settings**.
- When unsure → **keep the default**.
- After changes → **Save**; for engine items, also **Restart engine**.
