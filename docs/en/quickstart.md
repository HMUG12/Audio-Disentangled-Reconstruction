# Quick Start

ADR Studio is a local voice-cloning and text-to-speech workbench. You record or import a short voice sample, optionally fine-tune it, then synthesize speech — all on your own computer. Audio, text, and voice profiles never leave the machine.

## 1. Install

Three Windows installers are available:

| Package | File name | Use when |
| --- | --- | --- |
| **CPU** | `ADR-Studio-1.3.2-Preview-x64-setup.exe` | No NVIDIA GPU, or you are unsure |
| **GPU (cu130)** | `ADR-Studio-1.3.2-Preview-x64-gpu-setup.exe` | RTX 20/30/40/50, GTX 16, T4, A10, A100, H100 and newer |
| **GPU legacy (cu126)** | `ADR-Studio-1.3.2-Preview-x64-gpu-cu126-setup.exe` | GTX 10 series, MX150/250/350, P106/P104/P102, V100 and other Pascal/Volta/Maxwell cards |

How to choose:

- No NVIDIA GPU: use **CPU**.
- NVIDIA GPU of unknown generation: start with **GPU (cu130)**. After installing, check **Settings → Inference device** or the console overview; if it falls back to CPU, switch to the **legacy (cu126)** package.
- Known older card (GTX 10 series, MX series, P106, etc.): use the **legacy (cu126)** package directly.
- Not sure which to pick: run `scripts\ADRstudio设备检查 check-device.bat` from the source tree or install folder; it lists the GPU, driver version, current package, and recommended installer.

All three packages share the same AppId, so you can switch between them in place. Your voice profiles and downloaded base models are preserved; the installer removes the previous Python runtime tree so CUDA libraries from different channels never mix. The first wizard page states which package you are installing and which GPUs it targets.

> Current version: `1.3.2-Preview` (preview channel; features and interfaces may still change).

1. Download the installer from the Releases page and verify its SHA256 against the published value.
2. Run it. Installation is per-user and does not require administrator rights.
3. On first launch, accept the terms, complete the three-step setup wizard, then wait for the prewarm page.

> Silent install: `ADR-Studio-*-x64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="D:\ADR Studio"`

## 2. First launch and sign-in

The first run does three things:

1. Shows the terms. You must accept before the engine will start.
2. Asks for a **local account**. Username defaults to `ADR`, and you set your own password (the legacy built-in `Adr12345@` is not accepted). The password is stored only as a PBKDF2 hash in your data folder — no cloud account, no telemetry.
3. Prewarms the engine: downloads the ~2 GB base model, then loads it. Progress, speed and estimated time remaining are shown on the page, and an interrupted download resumes where it stopped. Only after this finishes does the launcher appear.
4. The first time you enter the launcher for a given version, a **version introduction** appears once (version animation, release highlights, and known issues). Click **Get started** or close it; it will not appear again for that version.
5. The **Maintenance** section in the left rail gives quick access to **Environment diagnostics**, **Quick self-check**, **Restart engine**, **Logs folder**, and more. **Market** is listed there but not available yet — clicking shows a coming-soon notice.

After that, ADR works fully offline. You can change the account later in **Launcher → Settings → Local account**.

Command-line and server deployments do not use this sign-in page. They require either `--agree-terms` or `ADR_AGREE_TERMS=1` before the service will start.

## 3. Choose a console

| Console | Path | Best for |
| --- | --- | --- |
| **Easy** | `/easy` | First-time users: pick a voice, type, listen |
| **Pro** | `/pro` | Training, parameter tuning, curves, model library |
| **Call** | `/call` | Connecting ADR to N.E.K.O or your own code |

Start with **Easy**. Switch to **Pro** when you want to train or fine-tune. Use **Call** when you are ready to integrate.

Every console has a **Docs** button in the header. Language and theme switches are there too.

## 4. Create your first voice

1. Open **Easy** and click **Create a new voice**.
2. Upload a recording: one speaker, quiet room, no music. `wav / mp3 / flac / m4a / ogg` are supported. One minute or more gives the best result.
3. Choose the language spoken in the recording. This sets the default synthesis language for the profile.
4. Name it and start learning. ADR slices, transcribes, and builds the profile in the background.
5. When it finishes, go back and type something to synthesize.

This gives you a zero-shot voice. To make it sound closer to the original, continue with training or use **Improve an existing voice**.

## 5. Train (optional but recommended)

Training lives in **Pro → Voice cloning**.

- Training requires an NVIDIA CUDA GPU by default. Without a usable NVIDIA card the training page offers **Allow CPU training** (off by default; tick and confirm — very slow).
- 4 GB of VRAM is enough; 8 GB is more comfortable.
- Choose 8 GB (batch 4) or 4 GB (batch 1, clips ≤10 s) depending on your card.
- Keep the quality gate on. It stops training automatically when similarity reaches 0.80.
- Bind the result to a voice profile so it is used for synthesis immediately.

You can stop at any time. The previous weight version is kept, and you can roll back from the Pro console.

## 6. Synthesize

In **Easy**, select the voice, type text, and click **Generate speech**.

In **Pro → Speech synthesis**, you can also control speed, seed, output format, language, sentence splitting, and sampling parameters. The first request loads the model and may take tens of seconds; later requests are fast.

## 7. Connect N.E.K.O

1. Start ADR and note the port in the startup banner (default `9881`).
2. In N.E.K.O, open speech synthesis and choose **GPT-SoVITS** as the provider (OpenAI-compatible also works).
3. Set the API address to `http://127.0.0.1:9881`.
4. Refresh the voice list. Your ADR profiles appear automatically.

For access from other devices on your LAN, set `ADR_TTS_API_KEY` **and** listen on `0.0.0.0`. Otherwise the service is reachable without authentication.

## 8. Where your data lives

In priority order:

1. `ADR_DATA_DIR` environment variable
2. `F:/ADR_data` (legacy path, used if it exists)
3. `%LOCALAPPDATA%\ADR\data`

Voice profiles are under `data/voices/<name>/` (`ref.wav` + `meta.json`). Logs are under `logs/`.

Back up a single voice by exporting a `.adrvoice` package (trainable source), or export a `.adrmodel` distribution package (encrypted + signed, locked after import), or copy the whole data folder while ADR is closed.

## 9. Documentation

Open the **Docs** drawer from any console. It contains all user-facing guides, works offline, and can check the official repository for updates when online.

Every document is available in both Chinese and English, and the language switch in the Docs drawer changes the content itself. Search also works with English phrases such as “no sound” or “OOM”.

If something goes wrong, read [Troubleshooting](troubleshooting.md). For the full workflow, read the [User Guide](guide.md).

## 10. Licensing and responsible use

ADR is licensed under AGPL-3.0-only. Commercial use is allowed under its terms. You must have explicit permission from the owner of any voice you clone, and you may not use ADR for fraud, impersonation, defamation, or evidence fabrication.
