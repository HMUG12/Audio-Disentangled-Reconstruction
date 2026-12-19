# GPU 兼容性矩阵 (批次 6-1 审计结论)

> 目标: 明确"NVIDIA/AMD/Intel GPU Windows 兼容"承诺边界。基于全仓 CUDA 依赖点审计 + 实测证据, 非猜测。

## 结论一览

| 功能 | NVIDIA CUDA | AMD / Intel GPU (Windows) | 纯 CPU |
|---|---|---|---|
| 微调训练 (s2/s1) | ✅ 全功能 (4GB 配方实测) | ❌ 不支持 | ❌ 不支持 |
| 数据准备 (切片/ASR/BERT/HuBERT/semantic) | ✅ | ⚠️ 仅切片+ASR(int8) 可跑; BERT/HuBERT half 特征已支持 CPU 降级 (is_half 动态) | ✅ 可跑 (慢, 一次性成本有缓存) |
| 推理合成 (整段/流式) | ✅ (峰值 1410MB) | ✅ 走 CPU 路径 | ✅ (短文本 RTF ≈1.9x; BERT ONNX 后 e2e 63s→6.7s) |
| 流式 TTS | ✅ 首包 ~2.2s | 同 CPU 路径 | ✅ (首包慢于 GPU) |
| 声纹门禁 (ERes2Net) | ✅ | ✅ (全 CPU 实现, 设备无关) | ✅ |
| 一键微调脚本 | ✅ | ⚠️ 数据准备可跑, 到训练步明确 abort 并提示 | 同左 |

## 审计明细 (关键依赖点)

| 依赖点 | 行为 | 状态 |
|---|---|---|
| `adr/core/device.py` | cuda→mps→cpu 自动降级, `capability` 分级提示 | ✅ |
| `scripts/gsv_finetune.py` | ASR 精度 float16→int8 / is_half 动态化 (批次6修复); 训练前 CUDA 守卫 | ✅ 已修 |
| ctranslate2 (faster-whisper) | **无静默回退**: cpu+float16 = LOAD FAIL; cpu+int8 正常 (RTF 0.07) | ✅ 已修 (动态精度) |
| FunASR (中文转写) | `device=cuda if available else cpu` 自动降级 | ✅ |
| `tools/my_utils.load_cudnn()` | 有 `cuda.is_available()` 保护, 无 GPU 跳过 | ✅ |
| GSV 推理引擎 | CPU 全链路可跑 (e2e 冒烟实测); `bert_onnx=auto` 仅 CPU 启用 ORT | ✅ |
| ERes2Net 门禁 | `map_location="cpu"`, 纯 CPU 推理 | ✅ 设备无关 |
| s2/s1 训练 | torch CUDA 训练栈 (amp/fp16_run/16-mixed), 无 AMD/Intel Windows 可靠路径 | ❌ 硬依赖 |

## 为什么不集成 DirectML / Intel XPU

1. **torch-directml**: 版本长期滞后主 torch (2.10 时代无对应版), 且 op 覆盖不全 — GSV 的动态 shape attention/掩码 op 大概率 fallback 或直接不支持, 集成=不可靠承诺, 违背"最小配置可用"原则。
2. **Intel XPU**: torch 2.10 XPU 支持面向特定驱动栈, 而 GSV 依赖链 (ctranslate2 / funasr / onnxruntime 各自的后端) 均无完整 XPU 支持, 单点能跑无意义。
3. **ONNX Runtime DirectML EP**: 理论上可加速 BERT 特征段 (仅此段), 收益局限, 列为未来可选实验, 不排期。

## 非 NVIDIA 用户的现实路径

- **有 NVIDIA 卡 (哪怕 4GB)**: 全功能。`adr check` 会显示 `全功能 (NVIDIA CUDA)`。
  唯一例外是**轮子通道**：P106/P104/GTX 10/MX150-350 等 Pascal(sm_61) 需要 cu126
  旧卡包；官网默认 cu130 包不含 sm_61，会自动回退 CPU（`adr check` 会写明显原因）。
  发布时提供三种安装包：CPU / `-gpu`(cu130) / `-gpu-cu126`(旧卡)，选包建议见
  [快速开始](quickstart.md) 与 [设备要求](device-requirements.md)。
- **只有 AMD/Intel 卡**: 本机做 CPU 推理 + 门禁评分 (已实测可用); 训练用任意 NVIDIA 机器跑完把音色档案拷回 (档案=权重+ref, 可迁移), 或用云 GPU。
- 一键脚本在无 NVIDIA 环境跑到训练步会**明确 abort** 并提示 `--skip-to s2` 断点续跑方案 (数据准备产物已缓存, 不重做)。

## 驱动机器过旧 (如 MX250 + 511.69, CUDA 11.x 老驱动)

**现象**: `adr check` / 总览诊断显示「显卡算力在轮子编译架构内, 但 torch CUDA 初始化失败 —
NVIDIA 驱动 511.69 过旧或不可用 (Windows 驱动需 ≥ 560.76); CUDA 报错:
`The NVIDIA driver on your system is too old (found version 11060)`」, 自动回退 CPU。

**原因**: 显卡算力和安装包都没问题 (MX250 是 Pascal sm_61, cu126 轮子里有 sm_61),
问题只在驱动。cu126 / cu130 轮子带的是 CUDA 12.6 / 13.0 运行时, Windows 驱动门槛分别是
**≥ 560.76 / ≥ 580**; 而 511.69 属于 CUDA 11.6 时代 (`found version 11060` = 11.6),
CUDA 驱动不能跨大版本驱动更新的 CUDA 运行时, 所以初始化必失败。

**处理**:

1. 到 NVIDIA 官网更新显卡驱动 (无需重装本软件, 也无需重装 GPU 包), 装完重启。
   - Pascal / Maxwell / Volta 老卡 (GTX 10 系、MX150/250/350、P106/P104/P102、V100 等)
     可安装 **R580 分支 (580.xx)** — NVIDIA 最后支持这些架构的 Windows 驱动分支,
     版本已满足 ≥ 560.76, 可正常驱动 cu126 旧卡包。
   - 笔记本优先用 NVIDIA 官网驱动 (或 OEM 对应机型驱动); 安装时选「自定义安装 → 执行清洁安装」。
2. 本软件当前只发布 cu126 / cu130 两种 CUDA 12/13 轮子, **没有 CUDA 11.x 老驱动包**;
   驱动低于 527 的机器无法用 CUDA 轮子, 只能升级驱动。
3. 无法升级驱动的机器 (如 Windows 7、驱动被 OEM/公司策略锁死): 自动回退 CPU, 仍可做
   推理与数据准备 (速度较慢); 需要 GPU 训练时请换一台能升级驱动的 NVIDIA 机器。

## 验证方式

```bash
python -m adr.cli check          # 打印设备能力分级
python scripts/bench_lowres.py cpu   # CPU 推理基线 (已实测 RTF≈1.9x)
```

> 局限声明: 本机为 NVIDIA (RTX A2000), AMD/Intel 结论来自代码路径审计 + CPU 路径实测 + 依赖库官方文档, 未在真 AMD/Intel GPU 机器实测。CPU 路径即 AMD/Intel 用户的实际运行路径, 故覆盖等价。
