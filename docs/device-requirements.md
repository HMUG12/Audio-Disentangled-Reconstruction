# 设备适配与最低要求

当前预览版本为 **1.3.2-Preview**（预览通道，功能与接口可能继续调整），发布三种安装包：`ADR-Studio-1.3.2-Preview-x64-setup.exe`（CPU）、`ADR-Studio-1.3.2-Preview-x64-gpu-setup.exe`（GPU cu130）、`ADR-Studio-1.3.2-Preview-x64-gpu-cu126-setup.exe`（GPU 旧卡 cu126）。本文说明支持的系统、各功能对硬件的要求，以及最低 / 推荐配置。

## 1. 支持的系统

| 系统 | 支持情况 | 说明 |
| --- | --- | --- |
| Windows 10 | ✅ 1809 及以上（64 位） | 推荐系统 |
| Windows 11 | ✅ 全部版本（64 位） | 推荐系统 |
| Windows Server 2019 | ✅ | 需安装「桌面体验」，并预装 WebView2 Runtime |
| Windows Server 2022 / 2025 | ✅ | 需安装「桌面体验」，并预装 WebView2 Runtime |

更早的 Windows 版本不再提供支持。

服务器系统默认没有桌面组件，桌面壳无法启动；安装 Server 时勾选「桌面体验」，并确认已安装 Microsoft Edge WebView2 Runtime。只使用 HTTP API 的部署方式不需要桌面体验。

## 2. 功能 × 硬件矩阵

| 功能 | NVIDIA CUDA | AMD / Intel GPU（Windows） | 纯 CPU |
| --- | --- | --- | --- |
| 微调训练（s2 / s1） | ✅ 全功能，4GB 配方实测 | ❌ 不支持 | ❌ 不支持 |
| 数据准备（切片 / ASR / 特征） | ✅ 支持 | ⚠️ 仅切片 + ASR 可跑；BERT / HuBERT 特征自动降级到 CPU | ✅ 可跑，较慢，有缓存 |
| 推理合成（整段 / 流式） | ✅ 支持，峰值约 1410MB | ⚠️ 走 CPU 路径 | ✅ 支持，短文本 RTF 约 1.9x |
| 流式 TTS | ✅ 首包约 2.2s | ⚠️ 同 CPU 路径，首包更慢 | ✅ 可用，首包慢于 GPU |
| 声纹门禁 | ✅ 支持 | ✅ 支持（纯 CPU 实现，设备无关） | ✅ 支持 |
| 一键微调脚本 | ✅ 可跑 | ⚠️ 数据准备可跑，到训练步明确中止并提示 | ⚠️ 同左 |

结论来自全仓依赖点审计与实测（详见 [gpu-compat.md](gpu-compat.md)）。AMD / Intel 显卡在 Windows 上没有可靠的训练路径，本机只用于 CPU 推理与声纹门禁；训练请换 NVIDIA 机器或云 GPU，训完把音色档案拷回。

## 3. NVIDIA 显卡算力与显存档位

消费卡和专业卡都可以，只要驱动支持 CUDA。按算力代际的适配情况：

| 显卡 | 算力 | 可用性 | 说明 |
| --- | --- | --- | --- |
| P106-100 / P104 / P102、GTX 10 系、MX150/250/350 | sm_61 Pascal | ⚠️ | 仅 cu126 旧卡包可用；cu130 包（官网默认 GPU 包）不含 sm_61，会自动回退 CPU |
| MX450 / MX550 | sm_75 Turing | ✅ | native，注意 2GB/3GB 显存按最低档位运行 |
| RTX 20 / GTX 16 / T4 | sm_75 Turing | ✅ | native |
| RTX 30 / A100 / A10 / A2000 | sm_80 / sm_86 Ampere | ✅ | native（bf16、FlashAttn 可用） |
| RTX 40 / L40 | sm_89 Ada | ✅ | compat，走 sm_86 cubin 向后兼容 |
| H100 / H200 | sm_90 Hopper | ✅ | native |
| B200 / GB200 | sm_100 Blackwell | ✅ | native |
| RTX 5090 / 5080 / 5070 | sm_120 Blackwell | ✅ | native |

> 官网默认 GPU 包基于 cu130（覆盖 Turing→RTX 50）。Pascal（P106/GTX 10/MX150-350）
> 需要 cu126 旧卡 runtime：`scripts/build_runtime.ps1 -AllowCuda -CudaChannel cu126`。
> 装成 cu130 包时会按「驱动可见但轮子不含 sm_61」处理，自动回退 CPU，合成仍可用。

**驱动版本要求**：两个 GPU 包都是 CUDA 12/13 轮子，Windows 驱动最低要求为 cu130 **≥ 580**、
cu126 **≥ 560.76**。驱动停留在 511.69 这类 CUDA 11.x 旧版本时（诊断会提示
`The NVIDIA driver on your system is too old (found version 11060)`），硬件与安装包都没问题，
只需到 NVIDIA 官网升级驱动：Pascal / Maxwell / Volta 老卡（GTX 10 系、MX150/250/350、
P106/P104/P102、V100 等）可安装 **R580 分支（580.xx）**，这是 NVIDIA 最后支持这些
架构的 Windows 驱动分支，版本已满足 cu126 要求。升级驱动无需重装本软件或 GPU 包，装完重启即可；
确实无法升级驱动（如驱动被 OEM/策略锁死）时只能继续 CPU 推理。详见 [GPU 兼容性](gpu-compat.md)。

显存档位按训练配方区分：

| 显存 | 定位 | 训练配方 |
| --- | --- | --- |
| 2–3GB | 仅推理 | 不推荐训练；自动使用最低显存档位（batch 1、fp16、梯度检查点） |
| 4GB | 最低可训 | 4GB 配方：batch 1、单段 ≤10 秒 |
| 6GB | 可用 | 6GB 配方，batch 适中 |
| 8GB 及以上 | 推荐 | 8GB 配方，batch 4 |

推理显存峰值约 1.4GB，4GB 卡也能正常合成。显存不足时的排查见 [故障排查](troubleshooting.md) 第 3 节。

## 4. 最低 / 推荐配置

| 项目 | 最低 | 推荐 |
| --- | --- | --- |
| CPU | 4 核 | 8 核 |
| 内存 | 8GB | 16GB |
| 可用磁盘 | 10GB | 20GB |
| 显卡 | NVIDIA 4GB（仅 GPU 版训练；CPU 版无显卡即可推理） | NVIDIA 8GB+ |

依据：

- 安装包体积（不含底模和声音档案）：CPU 版约 450MB；GPU 版（cu130）约 1.9GB；GPU 旧卡版（cu126）约 1.9GB。三个包共用同一安装位置，可原地切换。
- 底模下载约 2GB，解压后约 4.35GB。
- 推理显存峰值约 1.4GB。
- 训练用 4GB 配方时，峰值在 4GB 档内。
- 本机实测基线为 RTX A2000 Laptop 8GB + 64GB 内存。

> 上表为实测 + 依赖下限推导的推荐值，非逐卡实测，实际以能跑通为准。

只做推理时，CPU 版安装包不需要独立显卡；需要在本机训练时，才要求 NVIDIA 显卡和上表中的显存档位（没有可用 N 卡时也可在训练页勾选「允许 CPU 训练」并确认后用 CPU 训练，默认关闭、速度很慢）。

### 选哪个安装包

| 安装包 | 文件名 | 适用显卡 |
| --- | --- | --- |
| CPU 版 | `ADR-Studio-<版本>-x64-setup.exe` | 无 NVIDIA 显卡；任何 Windows 电脑均可 |
| GPU 版（cu130） | `ADR-Studio-<版本>-x64-gpu-setup.exe` | Turing 及更新：RTX 20/30/40/50、GTX 16、T4、A10、A2000、A100、H100、B200 |
| GPU 旧卡版（cu126） | `ADR-Studio-<版本>-x64-gpu-cu126-setup.exe` | Pascal/Volta/Maxwell：GTX 10 系、MX150/250/350、P106/P104/P102、V100 |

两个 GPU 包的 CUDA 通道不同（cu130 / cu126），轮子编译架构不同，无法互相替代。装错时控制台总览会显示「回退 CPU」，按实际显卡换到另一个 GPU 包即可。

## 5. 典型场景建议

- **只做推理**：CPU 版即可，无独立显卡也能运行；有 NVIDIA 显卡时换 GPU 版（老卡用 cu126 旧卡版），合成更快。
- **要训练**：至少 NVIDIA 4GB，用 4GB 配方（batch 1、单段 ≤10 秒）；8GB 及以上可用 8GB 配方（batch 4），速度与稳定性更好。
- **只有 AMD / Intel 显卡**：本机做 CPU 推理与声纹门禁；训练优先借一台 NVIDIA 机器或云 GPU 完成，训完导出 `.adrvoice` 拷回；确需本机训练时在训练页勾选「允许 CPU 训练」并确认（默认关闭，很慢）。
- **云 GPU 训练后拷回**：音色档案 = 权重 + 参考音频，可跨机器迁移；把导出的 `.adrvoice` 导入本机即可使用，本机不需要显卡。

## 6. 验证本机是否达标

- 源码方式：`python -m adr.cli check`，会打印设备能力分级（如「全功能（NVIDIA CUDA）」）。
- 设备检测脚本：运行 `scripts/ADRstudio设备检查 check-device.bat`（源码或安装目录下，Windows 批处理，GBK 编码），可快速查看本机显卡型号、驱动版本、当前包型（CPU / cu130 / cu126）以及推荐的安装包类型，无需启动应用。
- 桌面版：**启动器 → 左栏「维护 → 环境诊断」**，点「一键诊断」；可修项会给出「自动修复问题项」，也可复制诊断报告。若 GPU 适配项提示「驱动过旧 / `found version 11060`」，或「CUDA kernel 实测执行失败…驱动过旧或与 CUDA 不匹配」，按上文升级 NVIDIA 驱动即可，无需重装软件。
- 接口：`GET http://127.0.0.1:9881/api/adr/v1/health`，看 `engine_stage` 是否走到 `ready`；阶段依次为 `queued → importing → downloading → loading → kernel → ready`，失败为 `failed`。
- 显卡侧：`nvidia-smi` 能正常输出型号、显存和驱动版本，才说明 CUDA 路径可用。
