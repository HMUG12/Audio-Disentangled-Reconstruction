# User Guide

This guide assumes ADR Studio is already installed. It walks through the full workflow: signing in, choosing a console, creating a voice profile, training, synthesis, external integration, settings, and backup.

If you just want to hear something quickly, read [Quick Start](quickstart.md) first.

---

## 1. First launch and sign-in

### What happens after installation

The current preview is **1.3.2-Preview** (preview channel; features and interfaces may still change and it is not recommended for production use). The Windows installers come in three variants. They share the same AppId, so you can upgrade or switch variants in place without losing voices or base models; the installer removes the previous runtime tree so CUDA libraries from different channels never mix.

| Package | File name | Targets |
| --- | --- | --- |
| CPU | `ADR-Studio-1.3.2-Preview-x64-setup.exe` | No NVIDIA GPU; runs on any Windows PC |
| GPU (cu130) | `ADR-Studio-1.3.2-Preview-x64-gpu-setup.exe` | Turing and newer: RTX 20/30/40/50, GTX 16, T4, A10, A100, H100 |
| GPU legacy (cu126) | `ADR-Studio-1.3.2-Preview-x64-gpu-cu126-setup.exe` | Pascal/Volta/Maxwell: GTX 10 series, MX150/250/350, P106/P104/P102, V100 |

The first wizard page states the package variant and the GPUs it targets. See [Quick Start](quickstart.md) for selection guidance.

On the very first launch you will see:

1. **Terms of use** — you must accept before the engine starts.
2. **Setup wizard (3 steps)** — local account, device/performance, storage and privacy. “Use defaults” skips the details.
3. **Prewarm page** — downloads the ~2 GB base model and loads the engine. Progress, speed, estimated time remaining and stage are shown, and an interrupted download resumes where it stopped. The launcher appears only when both are done.
4. **Launcher** — three console cards, a quick-jump bar (Pro tabs / global settings / external API), and a **Docs** entry in the left rail. The first time you enter a new version, a one-time version introduction pops up (version animation, release highlights, and known issues); click **Get started** or close it. The **Maintenance** section in the left rail contains **Market** (not available yet — clicking shows a coming-soon notice), **Environment diagnostics**, **Quick self-check**, **Restart engine**, **Logs folder**, **Check for updates**, and **Feedback**.

Prewarm normally happens once. After that, ADR runs entirely offline.

### The local account

The account belongs to this computer only. It does not connect to any server:

- Default username: `ADR`
- You must set your own password on first use (at least 6 characters); the legacy built-in password `Adr12345@` is no longer accepted for sign-in

You can change it during setup or later in **Launcher → Settings → Local account**. Only a PBKDF2-derived value is stored, in `.local_account` inside your data folder. The plaintext password is never written to disk. Five consecutive wrong attempts lock sign-in for 60 seconds.

Sign-in only unlocks the local UI. It is unrelated to any cloud account. To reset a forgotten password, use the reset flow on the prewarm page (it asks for the current password); if the password is truly lost, delete `.local_account` in your data folder and restart. Voice profiles are unaffected.

> Source installs, `server.bat`, and Docker deployments have no sign-in page — they expose the HTTP API directly.

### Other ways to accept the terms

| Deployment | How to accept |
| --- | --- |
| Desktop app | Click “Accept” on the terms page |
| CLI / source | Add `--agree-terms` to the command |
| Server / Docker | Set `ADR_AGREE_TERMS=1` |

Without acceptance the service exits with code 2. The record is stored locally only.

---

## 2. Which console should I use?

All three consoles share the same engine and data. They differ in how much control they expose:

| Console | Path | Best for | What it does |
| --- | --- | --- | --- |
| **Easy** | `/easy` | First-time users, quick output | Pick a voice, type, listen. Three steps, no parameters |
| **Pro** | `/pro` | Training, tuning, monitoring | Overview, voice cloning, synthesis, model library |
| **Call** | `/call` | Integrating with other software | Two API endpoints, parameter docs, generated cURL / Python / JS, N.E.K.O reference table |

Rules of thumb:

- **Just want speech:** use Easy.
- **Want to train a voice, control epochs / VRAM recipe / speed / splitting:** use Pro.
- **Already comfortable, connecting N.E.K.O or your own app:** use Call.
- The index page (`/`) is only a hub. Every console has a **Docs** button in the header, plus language and theme switches.

---

## 3. Voice profiles

A voice profile is the central object in ADR: a reference recording, metadata, and optional fine-tuned weights.

### What is inside

```
data/voices/<profile-name>/
  ref.wav     clean single-speaker reference (3–10 s works; 1 min+ is better for creation)
  meta.json   prompt_text / t2s_weights / vits_weights / style / created_at, etc.
```

- Similarity depends mainly on `ref.wav` and the fine-tuned weights.
- Weight paths may point to ADR training output or to GPT-SoVITS weights you place yourself.
- The folder name is the profile name, and also the model ID seen by OpenAI-compatible clients and N.E.K.O.

### Creating a profile

From **Easy → Create a new voice**, or by importing a package in **Pro → Speech synthesis**:

1. Prepare a recording with **one speaker, a quiet room, and no background music**. Supported formats: `wav / mp3 / flac / m4a / ogg`. A minute or more is ideal; a few seconds is enough for a usable starting profile.
2. Choose the language spoken in the recording (Chinese / English / Japanese / Korean / Cantonese). This becomes the profile's default synthesis language.
3. Name it (up to 20 characters, unique).
4. Start learning. ADR slices, transcribes, extracts features, and builds the profile in the background. Failures show a reason and a retry button.

A new profile is zero-shot. To get closer to the original voice, train or continue training.

### Binding trained weights

There are three equivalent routes:

- **Easy:** select an existing voice → Create a new voice → tick **Improve an existing voice** → upload a new recording. It continues from the old weights and binds the new version back to the same profile. Previous versions are kept and can be rolled back.
- **Pro → Voice cloning:** fill in “Bind to voice profile after training”.
- **Manual:** point `t2s_weights` / `vits_weights` in the profile metadata at your own output.

### Export, import, rollback

- **Export package** is available in Easy and Pro. Pick a type and fill in the author name (prefilled from Settings → Export author, editable on export):
  - **Trainable source model (`.adrvoice`)**: reference audio + bound weights + metadata. Can be trained further, rolled back and exported again. Use it for backup or moving to another computer.
  - **Distribution model (`.adrmodel`)**: encrypted weights with an author signature and integrity check, intended for sharing with others. Once imported the profile is **locked**: it shows 🔒 and the author in lists, **cannot be trained, continued or rolled back, and cannot be exported again**, but can be deleted.
- **Import package** accepts `.adrvoice`, `.adrmodel` or `.zip`. It asks before overwriting an existing profile, and asks again if the weights are shared with another profile. A locked profile cannot be used for continued training or weight binding; the API rejects it as well.
- **Roll back** restores the previous weight version; the current version is pushed into history first, so you can step back repeatedly (not available for locked profiles).
- A voice package contains a voice model. **Only share it with people you trust.**

---

## 4. Training

Training is in **Pro → Voice cloning**.

### Before you start

- Training **requires an NVIDIA CUDA GPU by default**. Without a usable NVIDIA card the training page shows an **Allow CPU training** notice: it is off by default and starting training is blocked with an explanation; ticking it and confirming the “very slow” warning switches to CPU training (no half-precision, usually hours). When you can borrow an NVIDIA machine or cloud GPU, training there and importing the package is still recommended; CPU training lets you complete the flow on this machine if needed.
- The **Allow CPU training** choice is remembered after ticking it on the training page, and can also be changed in Settings → Training & Downloads.
- 4 GB of VRAM is the minimum; 8 GB is more comfortable. Close games, hardware-accelerated browsers, and other TTS services first.
- Upload clean recordings. ADR slices and transcribes them automatically. You can pick several recordings at once (up to **32 files** merged per training run, 500 MB per upload, formats `wav / mp3 / flac / m4a / ogg`), or append more in batches; if you no longer want the selected files, click **✕ Clear selected recordings** and start over.
- Before training, slices go through ASR review. If there are too few usable slices (by default at least 2 slices and at least 10 seconds of valid audio in total), the run is marked **Material rejected** rather than failed. Prefer a clean single-speaker recording of 1 minute or more with little background music; if you believe the review is overly strict, tick **Continue training even if the material check fails (not recommended)** in the training panel — however, with zero usable slices the run is still rejected even when ticked.

### Parameters

| Parameter | Meaning |
| --- | --- |
| Experiment name | Identifier for this run and its output folder |
| Epochs | 1–50, default 8. More is not always better on small datasets |
| VRAM recipe | `8GB+` (batch 4, faster) or `4GB` (batch 1, clips ≤10 s) |
| Bind after training | Auto-create a profile (recommended), do not bind, or bind to an existing profile |
| Quality gate | On by default; stops when similarity reaches 0.80 to avoid overfitting |
| Continue if material check fails | Off by default; when ticked, training continues even if ASR review fails, and results may be worse |
| Allow CPU training | Only shown when no usable NVIDIA GPU is detected; off by default. Tick and confirm to train on CPU (very slow) |

### What to watch

- **State / best similarity / zero-shot baseline** — tells you whether training actually beat the untrained voice.
- **Similarity curve** — one score per epoch, with the 0.80 target line.
- **Progress and ETA** — the UI estimates progress and time remaining from weight-checkpoint intervals (for example `ETA 00:12:30`); on CPU or slow cards the number grows noticeably.
- **Training log** — failures are usually explained in plain text.

Stop cancels both training and the quality gate. Outputs go to `output/`; logs go to the data folder's `logs/`.

> While training or synthesis is running, the desktop shell **blocks** **Restart engine / Factory reset / Install update / Retry prewarm** — these actions end the training process and lose progress. Stop training in the console or wait for synthesis to finish first.

Common failure causes: out of VRAM, recording too short or silent, disk full, a second training run already active (HTTP 409), or missing training scripts in an incomplete installation. See [Troubleshooting](troubleshooting.md).

**Material rejected** (too few usable slices from ASR review) is distinct from a training failure: the status shows “Rejected”. Prefer cleaner, longer single-speaker recordings; if you still want to proceed, tick **Continue training even if the material check fails (not recommended)**, but at least one usable slice is always required. When merging several recordings, use **✕ Clear selected recordings** if a file was picked by mistake.

If a training process crashes, is killed, or the PC loses power, the next start marks the unfinished run as “interrupted”, shows a one-time notice, and reaps any leftover process. Existing profiles and weights are unaffected; check the logs as prompted and train again.

---

## 5. Synthesis

### Pro console

1. Select a voice profile (refresh, export, import, roll back as needed).
2. Enter text.
3. Set common options: speed `0.5–2.0`, seed (`-1` for random), format `wav / mp3 / raw`.
4. Expand **Advanced parameters** to change text language, prompt language, sentence splitting (`cut0` none / `cut1` group of four / `cut3` by sentence / `cut5` by punctuation), `top_k`, and other sampling options.
5. Click **Synthesize**. The result can be played and downloaded.

The first request loads weights and may take tens of seconds; after that the model stays resident. Synthesis requests are serialized inside the engine, and the UI shows queue and busy state.

### Easy console

Pick a voice → type (language defaults to auto, so mixed Chinese/English works) → generate → play or save. Professional parameters are hidden.

### If it does not sound right

- Make sure the reference is clean, single-speaker, and music-free.
- Confirm the profile actually has trained weights bound (the Pro training page shows similarity).
- Do not send empty text or text made only of punctuation.
- See [Troubleshooting](troubleshooting.md) for more.

---

## 6. The Call console and external integration

### Where the service listens

By default ADR listens on `127.0.0.1:9881` (local only). To let other LAN devices call it, you must do **both**:

```powershell
$env:ADR_TTS_API_KEY = "<your-key>"     # comma-separated for multiple keys
python -m adr.server --addr 0.0.0.0
```

With the desktop app you don't need the command line: open **Launcher → Settings → Call & network**, turn on **Expose to LAN**, set an API key, save, and restart the engine. Otherwise any device that can reach the port can call it without authentication.

### API surfaces

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v3/tts/stream-input` | GPT-SoVITS api_v3 duplex streaming |
| `GET /api/v3/voices` | Voice list (ADR profiles) |
| `POST /v1/audio/speech` | OpenAI-compatible TTS |
| `GET /v1/models` | OpenAI-compatible model list (profiles) |
| `POST /api/v2/tts` | GSV api_v2 compatibility (N.E.K.O default) |
| `POST /api/adr/v1/tts` | ADR native API, synthesis by profile name |
| `GET /api/adr/v1/health` | Health and engine stage |

Full fields, error codes, and streaming byte format are in the [TTS API specification](tts-api-spec.md).

### Using the Call console

- Switch between **Native `/api/adr/v1/tts`** and **GSV-compatible `/api/v2/tts`** at the top.
- Fill in parameters on the left; generated cURL / Python / JS appears on the right.
- **Synthesize and preview** sends a real request to your local service.
- The N.E.K.O reference table mirrors the currently selected profile.

### N.E.K.O in four steps

1. Start ADR and confirm the port in the banner (default 9881).
2. In N.E.K.O, choose **GPT-SoVITS** as the TTS provider (OpenAI-compatible also works).
3. Set the API address to `http://127.0.0.1:9881`.
4. Refresh the voice list; ADR profiles appear.

The first synthesis is slow (cold start); subsequent requests stream quickly.

---

## 7. Settings: global defaults vs temporary values

The difference is simple: **will this change still apply after the next engine start, or only to the current request?**

### Global defaults (Launcher → Settings)

Desktop settings are injected into the local engine as **process environment variables**. They do not modify system environment variables, and they take effect **the next time the engine starts** after you click Save.

Settings use **left-side pages**: one category at a time, with the right pane scrolling on its own instead of one long page:

| Page | Settings | Effect |
| --- | --- | --- |
| Appearance & language | UI theme, console language, UI sounds | Shell and UI only; refresh once after saving. The page also links to synthesis defaults |
| Engine & concurrency | Concurrency level, GPU memory cap, autopilot, streaming first-chunk length, long-sentence split size | How many requests run at once, per-process VRAM cap, first-audio latency, and how long unpunctuated sentences are split |
| Call & network | Expose to LAN, API Key | Listening address plus auth; comma-separated keys, empty means no auth |
| Voice & data | Voice profile folder, default voice profile | `ADR_DATA_DIR` / `ADR_TTS_DEFAULT_PROFILE`; changing the folder does not move existing profiles |
| Download & startup | Model download source, autostart, download limit | HuggingFace or hf-mirror; shell behavior and base-model download |
| Safety & protection | Safety audit log, AI-generated WAV tag, protect settings, protect export | Audit records events only, no text or voiceprints; both password locks use the local account password |
| Advanced | Port, NUMBA cache, device, CPU threads, log level, dataloader workers, CUDA Graph, CPU compatibility | Troubleshooting and performance; keep defaults when unsure |
| Local account | Username, password, sign out | Stores only a PBKDF2-derived value; plaintext never touches disk |
| Data & reset | Restore initial state | Clears settings, theme/language and onboarding; models, profiles, training output and logs are kept |

These values are **shared by every console and every request**. For example, setting a default voice means callers that omit `profile` get that voice.

The console settings page (`/settings`, reachable from any console) also has a **Training & Downloads** card; its three settings apply to the next download / training run / export right after saving:

| Setting | Effect |
| --- | --- |
| Allow CPU training | Off by default; once on, the CPU training option on the training page is usable when no NVIDIA GPU is available (same switch as the training-page tick) |
| Download threads | 1–16, default 4; segmented multi-thread model download with resume support. The first download from the Pro model library forces you to choose once (cancelling postpones the download); saving here also counts as the first-time choice |
| Export author | Default author name embedded in exported models (max 64 chars); required for distribution models, editable in the export dialog |

### Temporary values (console parameters)

Parameters in Easy, Pro, and Call — speed, seed, format, language, splitting, `top_k`, the profile selected for this request — apply **only to that synthesis or training run**. They are not written back to settings and do not affect later requests.

Profile metadata sits in between: it is a **profile-level default**. Explicit request fields override profile values, which override the global default profile.

### Environment variables for source/server deployments

Without the desktop shell, environment variables provide the same global behavior:

```powershell
$env:ADR_DATA_DIR = "D:\ADR_data"
$env:ADR_TTS_DEFAULT_PROFILE = "my_voice"
$env:ADR_TTS_DEVICE = "cpu"            # auto / cuda / cpu
$env:ADR_TTS_API_KEY = "key-a,key-b"
$env:ADR_LOG_LEVEL = "DEBUG"
python -m adr.server -p 9881
```

---

## 8. Data folder, backup, and migration

### Where data lives

Priority order:

1. `ADR_DATA_DIR`
2. `F:/ADR_data` (legacy path, used if it exists)
3. `%LOCALAPPDATA%\ADR\data` (Windows default)

Typical contents:

```
data/voices/        voice profiles (ref.wav + meta.json + optional weights)
output/uploads/     raw recordings uploaded from the console
output/             training outputs and logs
logs/server.log     service log
tts_cache/          synthesis cache
.local_account      local account (desktop only)
```

**Base models are not in the data folder.** They live in the installation directory's model folder, managed by prewarm. The setup wizard's third page can show the location, check integrity, and open the folder.

### Three backup strategies

| Method | What it preserves | Best for |
| --- | --- | --- |
| Export `.adrvoice` | One profile's reference audio, weights, metadata (trainable source) | Moving to another computer, sharing with yourself |
| Export `.adrmodel` | One profile as a distribution model (encrypted weights + author), locked after import | Sharing with others without allowing re-training or re-export |
| Copy the whole data folder | All profiles, uploads, logs, cache, account | Full migration or machine backup |
| Copy only `data/voices/` | All voice profiles | Keeping voices without logs/cache |

Close ADR before copying; training or synthesis may be writing files.

### Moving to a new computer

1. Install the same version (CPU / GPU cu130 / GPU cu126 as appropriate).
2. Launch once, accept the terms, complete the account step, and let prewarm finish.
3. Close ADR. Copy `data/voices/` from the old machine into the new data folder, or import each `.adrvoice` / `.adrmodel` package.
4. Start ADR again. Profiles appear in the voice list and in `/api/adr/v1/profiles`.

Notes:

- Upgrading or reinstalling does not delete profiles in your data folder.
- Changing the profile folder in Settings does **not** migrate existing profiles; copy them manually.
- Move weight files and `ref.wav` together. `meta.json` alone is not enough.

---

## 9. Documentation center

- Open it from the **Docs** button in any console, the Docs card on the index page, or **Docs** in the desktop launcher's left rail. The launcher opens an **in-window drawer** (Quick start / User guide / Troubleshooting / Settings tutorial / TTS API reference / Connecting N.E.K.O / Device requirements) that renders local Markdown directly — no system app, fully offline; enter any console for the full docs center.
- All seven user-facing documents are bundled and readable offline; when online, **Check for updates** compares them with the official repository.
- All seven documents ship in Chinese and English; the language switch works both in the offline drawer and the online docs center (English is read from `docs/en/…`).
- Search is fuzzy and accepts everyday phrasing (“no sound”, “won't install”, “OOM”, “401”) and maps it to the right document.
- If the installation package is missing `docs/`, the center explicitly reports that no bundled documents were found rather than pretending everything is up to date.

---

## 10. The one-line workflow

**Install → sign in → create a voice in Easy → train and bind it in Pro → synthesize → integrate from Call when needed → export voice packages for backup.**

If something breaks, start with [Troubleshooting](troubleshooting.md).
