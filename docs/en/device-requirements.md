# Device Support and Minimum Requirements

The current preview is **1.3.2-Preview** (preview channel; features and interfaces may still change). Three installers are published: `ADR-Studio-1.3.2-Preview-x64-setup.exe` (CPU), `ADR-Studio-1.3.2-Preview-x64-gpu-setup.exe` (GPU cu130) and `ADR-Studio-1.3.2-Preview-x64-gpu-cu126-setup.exe` (GPU legacy cu126). This page lists supported systems, what each feature needs, and the minimum / recommended configuration.

## 1. Supported systems

| System | Support | Notes |
| --- | --- | --- |
| Windows 10 | ✅ 1809 or newer (64-bit) | Recommended |
| Windows 11 | ✅ All versions (64-bit) | Recommended |
| Windows Server 2019 | ✅ | Requires the Desktop Experience feature and WebView2 Runtime |
| Windows Server 2022 / 2025 | ✅ | Requires the Desktop Experience feature and WebView2 Runtime |

Older Windows versions are not supported.

Server editions ship without desktop components, so the desktop shell cannot start. To use the desktop app on a server, install the Desktop Experience feature and Microsoft Edge WebView2 Runtime. Deployments that only use the HTTP API do not need the Desktop Experience.

## 2. Feature × hardware matrix

| Feature | NVIDIA CUDA | AMD / Intel GPU (Windows) | CPU only |
| --- | --- | --- | --- |
| Fine-tuning (s2 / s1) | ✅ Full support, 4 GB recipe verified | ❌ Not supported | ❌ Not supported |
| Data preparation (slice / ASR / features) | ✅ Supported | ⚠️ Slicing and ASR only; BERT / HuBERT features fall back to CPU | ✅ Works, slower, cached |
| Inference (batch / streaming) | ✅ Supported, ~1410 MB peak | ⚠️ Runs on the CPU path | ✅ Supported, short-text RTF ≈ 1.9x |
| Streaming TTS | ✅ First chunk ≈ 2.2 s | ⚠️ Same CPU path, slower first chunk | ✅ Works, slower first chunk than GPU |
| Speaker verification gate | ✅ Supported | ✅ Supported (pure CPU, device-independent) | ✅ Supported |
| One-click fine-tune script | ✅ Works | ⚠️ Data prep runs, then stops at the training step with a clear message | ⚠️ Same as above |

These conclusions come from a full dependency audit plus measurements (details in [gpu-compat.md](../gpu-compat.md), Chinese). AMD / Intel GPUs have no reliable training path on Windows; the machine is used for CPU inference and speaker verification only. Train on an NVIDIA machine or a cloud GPU, then copy the voice profile back.

## 3. NVIDIA compute capability and VRAM tiers

Consumer and professional cards both work as long as the driver supports CUDA. By compute-capability generation:

| GPU | Compute capability | Availability | Notes |
| --- | --- | --- | --- |
| P106-100 / P104 / P102, GTX 10 series, MX150/250/350 | sm_61 Pascal | ⚠️ | Only the cu126 legacy package works; the default cu130 GPU package has no sm_61 and falls back to CPU |
| MX450 / MX550 | sm_75 Turing | ✅ | Native; 2 GB/3 GB cards run on the lowest VRAM tier |
| RTX 20 / GTX 16 / T4 | sm_75 Turing | ✅ | Native |
| RTX 30 / A100 / A10 / A2000 | sm_80 / sm_86 Ampere | ✅ | Native (bf16 and FlashAttn available) |
| RTX 40 / L40 | sm_89 Ada | ✅ | Compat, runs the sm_86 cubin via backward compatibility |
| H100 / H200 | sm_90 Hopper | ✅ | Native |
| B200 / GB200 | sm_100 Blackwell | ✅ | Native |
| RTX 5090 / 5080 / 5070 | sm_120 Blackwell | ✅ | Native |

> The default GPU package on the website is built with cu130 (Turing through RTX 50).
> Pascal (P106/GTX 10/MX150-350) needs the cu126 legacy runtime:
> `scripts/build_runtime.ps1 -AllowCuda -CudaChannel cu126`. With the cu130 package
> such cards are treated as "driver visible but wheel lacks sm_61" and fall back to CPU;
> synthesis still works.

**Driver requirement**: both GPU packages ship CUDA 12/13 wheels and require a Windows
driver of at least **580** (cu130) or **560.76** (cu126). If your driver is still a CUDA 11.x
release such as 511.69 (the diagnostic reports
`The NVIDIA driver on your system is too old (found version 11060)`), the hardware and the
package are both fine—just update the NVIDIA driver. Pascal / Maxwell / Volta cards
(GTX 10 series, MX150/250/350, P106/P104/P102, V100, etc.) can install the **R580 branch
(580.00)**, the last NVIDIA Windows driver branch supporting these architectures,
which meets the cu126 requirement. Updating the driver does not require reinstalling the app
or the GPU package; reboot after installing. If the driver truly cannot be updated (e.g. an
OEM/policy-locked driver), the app falls back to CPU inference. See
[GPU compatibility](../gpu-compat.md) (Chinese).

Training recipes by VRAM:

| VRAM | Positioning | Recipe |
| --- | --- | --- |
| 2–3 GB | Inference only | Training not recommended; uses the lowest VRAM tier (batch 1, fp16, gradient checkpointing) |
| 4 GB | Minimum that can train | 4 GB recipe: batch 1, clips ≤10 s |
| 6 GB | Usable | 6 GB recipe, moderate batch |
| 8 GB and above | Recommended | 8 GB recipe, batch 4 |

Inference peaks around 1.4 GB of VRAM, so a 4 GB card synthesizes without issues. For out-of-VRAM troubleshooting, see [Troubleshooting](troubleshooting.md) section 3.

## 4. Minimum / recommended configuration

| Item | Minimum | Recommended |
| --- | --- | --- |
| CPU | 4 cores | 8 cores |
| Memory | 8 GB | 16 GB |
| Free disk | 10 GB | 20 GB |
| GPU | NVIDIA 4 GB (GPU build, training only; the CPU build needs no GPU for inference) | NVIDIA 8 GB+ |

Basis:

- Installer size (excluding base models and voice profiles): CPU about 450 MB; GPU (cu130) about 1.9 GB; GPU legacy (cu126) about 1.9 GB. All three share one install location and can be switched in place.
- The base model download is about 2 GB, roughly 4.35 GB once extracted.
- Inference peaks around 1.4 GB of VRAM.
- The 4 GB training recipe stays within a 4 GB card.
- Our measurement baseline is an RTX A2000 Laptop 8 GB with 64 GB of memory.

> The table combines measurements with dependency lower bounds; it is not per-card certification. What matters is that the workflow completes.

For inference only, the CPU build needs no discrete GPU. An NVIDIA card and the VRAM tier above are required only when training on the same machine (without a usable NVIDIA card you can still tick and confirm **Allow CPU training** on the training page to train on CPU — off by default and very slow).

### Which installer to pick

| Package | File name | GPUs |
| --- | --- | --- |
| CPU | `ADR-Studio-<version>-x64-setup.exe` | No NVIDIA GPU; runs on any Windows PC |
| GPU (cu130) | `ADR-Studio-<version>-x64-gpu-setup.exe` | Turing and newer: RTX 20/30/40/50, GTX 16, T4, A10, A2000, A100, H100, B200 |
| GPU legacy (cu126) | `ADR-Studio-<version>-x64-gpu-cu126-setup.exe` | Pascal/Volta/Maxwell: GTX 10 series, MX150/250/350, P106/P104/P102, V100 |

The two GPU packages use different CUDA channels (cu130 / cu126); their wheels are compiled for different architectures and cannot replace each other. If you pick the wrong one, the launcher shows a banner at the top—switch packages as prompted.

## 5. Typical scenarios

- **Inference only**: the CPU build is enough and runs without a discrete GPU; with an NVIDIA card, switch to the GPU build (cu126 legacy for older cards) for faster synthesis.
- **Train as well**: at least an NVIDIA 4 GB card with the 4 GB recipe (batch 1, clips ≤10 s); 8 GB and above can use the 8 GB recipe (batch 4) for better speed and stability.
- **AMD / Intel GPU only**: do CPU inference and speaker verification locally; prefer borrowing an NVIDIA machine or cloud GPU for training, then export and copy back the `.adrvoice` package. If you must train locally, tick and confirm **Allow CPU training** on the training page (off by default, very slow).
- **Train on a cloud GPU, then copy back**: a voice profile is weights plus reference audio and moves across machines; import the exported `.adrvoice` locally and no GPU is needed on the local machine.

## 6. Verify this machine

- From source: `python -m adr.cli check` prints the device capability tier (for example "Full features (NVIDIA CUDA)").
- Device check script: run `scripts/ADRstudio设备检查 check-device.bat` (Windows batch file under `scripts/` in the source tree or install folder; GBK encoded). It reports the GPU model, driver version, current package (CPU / cu130 / cu126), and recommended installer type without starting the app.
- Desktop app: in the launcher, open **Maintenance → Environment diagnostics** in the left rail and click **Run diagnostics**. Fixable items offer **Fix issues automatically**, and you can copy the full report. If the GPU compatibility item reports an old driver (`found version 11060`) or “CUDA kernel execution failed … driver too old or mismatched for CUDA”, update the NVIDIA driver as described above—no need to reinstall the app.
- API: `GET http://127.0.0.1:9881/api/adr/v1/health`; check whether `engine_stage` reaches `ready`. The stages are `queued → importing → downloading → loading → kernel → ready`, and `failed` on error.
- GPU: `nvidia-smi` must print the model, VRAM and driver version for the CUDA path to be usable. If the GPU compatibility item reports an old driver (`found version 11060`), update the NVIDIA driver as described above—no need to reinstall the app.
