# 设备适配与最低要求

当前正式版为 **1.3.1（构建 4）**，测试包文件名形如 `ADR-Studio-1.3.1-beta.150-x64-setup.exe`。本文说明支持的系统、各功能对硬件的要求，以及最低 / 推荐配置。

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
| P106-100 / P104 / P102、GTX 10 系 | sm_61 Pascal | ✅ | 可用 |
| RTX 20 / GTX 16 / T4 | sm_75 Turing | ✅ | native |
| RTX 30 / A100 / A10 / A2000 | sm_80 / sm_86 Ampere | ✅ | native（bf16、FlashAttn 可用） |
| RTX 40 / L40 | sm_89 Ada | ✅ | compat，走 sm_86 cubin 向后兼容 |
| H100 / H200 | sm_90 Hopper | ✅ | native |
| B200 / GB200 | sm_100 Blackwell | ✅ | native |
| RTX 5090 / 5080 / 5070 | sm_120 Blackwell | ✅ | native |

显存档位按训练配方区分：

| 显存 | 定位 | 训练配方 |
| --- | --- | --- |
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

- 安装包 CPU 版约 2GB、GPU 版约 4GB，不含底模和声音档案。
- 底模下载约 2GB，解压后约 4.35GB。
- 推理显存峰值约 1.4GB。
- 训练用 4GB 配方时，峰值在 4GB 档内。
- 本机实测基线为 RTX A2000 Laptop 8GB + 64GB 内存。

> 上表为实测 + 依赖下限推导的推荐值，非逐卡实测，实际以能跑通为准。

只做推理时，CPU 版安装包不需要独立显卡；需要在本机训练时，才要求 NVIDIA 显卡和上表中的显存档位。

## 5. 典型场景建议

- **只做推理**：CPU 版即可，无独立显卡也能运行；有 NVIDIA 显卡时换 GPU 版，合成更快。
- **要训练**：至少 NVIDIA 4GB，用 4GB 配方（batch 1、单段 ≤10 秒）；8GB 及以上可用 8GB 配方（batch 4），速度与稳定性更好。
- **只有 AMD / Intel 显卡**：本机做 CPU 推理与声纹门禁；训练借一台 NVIDIA 机器或云 GPU 完成，训完导出 `.adrvoice` 拷回。
- **云 GPU 训练后拷回**：音色档案 = 权重 + 参考音频，可跨机器迁移；把导出的 `.adrvoice` 导入本机即可使用，本机不需要显卡。

## 6. 验证本机是否达标

- 源码方式：`python -m adr.cli check`，会打印设备能力分级（如「全功能（NVIDIA CUDA）」）。
- 桌面版：**专业控制台 → 总览 → 一键诊断**，可修项会给出「自动修复问题项」。
- 接口：`GET http://127.0.0.1:9881/api/adr/v1/health`，看 `engine_stage` 是否走到 `ready`；阶段依次为 `queued → importing → downloading → loading → kernel → ready`，失败为 `failed`。
- 显卡侧：`nvidia-smi` 能正常输出型号、显存和驱动版本，才说明 CUDA 路径可用。
