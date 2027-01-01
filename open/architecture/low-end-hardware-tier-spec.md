# ADR Studio 低端硬件分级与“时间换功能/降级”策略规范

> 状态：已拍板设计（2026-12-31）
> 目标设备底线：**纯 CPU** 或 **带至少 4GB 显存的 NVIDIA 显卡**（及以上设备）。

---

## 一、 硬件分级定义与矩阵

根据用户的实际硬件形态（纯 CPU / 4~6GB N卡 / 8GB+ N卡），将 ADR Studio 运行时划分为三个明确的性能档位（Tier）：

| 硬件档位 | 典型设备 | 默认功能开关 | 策略核心 |
| :--- | :--- | :--- | :--- |
| **Tier 1: 高性能档 (8GB+ 显存)** | RTX 3060 / 4060 / A2000 / 4090 等 | 静态 KV 开启、分桶 CUDA Graph 开启、FlashAttn 开启、RVC Index 增强全开 | **全功能全速**，追求极致吞吐与最低延迟。 |
| **Tier 2: 最低要求档 (4GB ~ 6GB 显存)** | RTX 2060 / GTX 1060 6GB / GTX 1650 / 笔记本 4G 卡 | 静态 KV 开启、轻量分桶 CUDA Graph 开启、默认批大小 1~2、显存上限控制 | **平衡稳健**，限制最大 Mel 帧数与并发，错峰回收显存。 |
| **Tier 3: 亚低端/纯 CPU 档 (<4GB 或无显卡)** | 老旧 N 卡（Pascal/Maxwell 降级）、纯 CPU 办公本 | 关闭 CUDA Graph、启用 CPU 版 ONNX BERT、启用激进分块与内存段缓存 | **时间换功能 / 优雅降级**，确保绝不崩溃、功能完整。 |

---

## 二、 Tier 3 亚低端与纯 CPU 设备的“时间换功能 / 砍功能”降级策略

当检测到设备低于最低要求（显存 < 4GB 或纯 CPU 运行）时，系统绝不抛出 `ImportError` 或直接崩溃，而是自动触发以下**自适应降级矩阵**：

### 1. 精度与计算图降级（Time for Stability）
- **关闭 CUDA Graph**：纯 CPU 或显存极度紧张时，彻底禁用 CUDA Graph 捕获，避免显存开销暴涨和内核调度延迟。
- **强制 FP32 / 限制并发**：纯 CPU 模式下强制使用单线程/低线程（通过 `policy.py` 动态调整 `ADR_TORCH_THREADS = cores - 1`），避免多核满载导致系统整体假死。
- **ORT / ONNX-CPU 替代**：在 CPU 环境下自动启用 `_OnnxBertFeat`（CPU 专属 ONNX 导出 BERT 特征提取），将前端特征提取开销降低 30% 以上。

### 2. 流式与分块精简（Time for Latency）
- **收短首包分块（Stream Head Reduction）**：当评测 RTF > 1.0 或为低端 CPU 时，自动将首包预切字数从 14 字收窄至 **8~10 字**，确保首包延迟（TTFB）在低算力下依然保持在 2s 级可用区间。
- **积极的长句硬切**：无句读超长文本自动从 40 字缩减为 **30 字细分**，防止单次 AR 自回归循环过长导致 CPU 栈内存耗尽。

### 3. 内存段缓存（PCM Cache）优先命中（Space & Time Tradeoff）
- 纯 CPU/低端设备对前向推理开销极其敏感。系统大幅提升进程内 **int16 PCM 段缓存（`_SEG_CACHE`）** 的权重：
  - 高频短语、固定问候语及重复播报文本，**100% 内存 LRU 零延迟命中**，直接省去 CPU 前向计算时间。

### 4. 功能剪裁与降级提示（Graceful Feature Clipping）
- **RVC Index 降级**：当显存不足 4GB 或 CPU 运行高负荷任务时，自动提示并暂时关闭 RVC FAISS 索引后处理（`rvc_enabled = False`），仅保留 GSV 主航向语音合成，确保基础朗读功能 100% 可用。
- **训练让路机制**：当后台检测到用户发起声音克隆微调（Training）时，推理引擎主动执行 `reset()` 释放全部显存，让出显存给训练管线；训练结束后自动恢复合成。

---

## 三、 实施状态（2027-01-01 复核修正）

> 本节原表述「以上降级策略已在 `policy.py` / `gsv_engine.py` / `device.py` 中形成闭环」不准确，
> 按当前代码修正如下。§一（三档矩阵）与 §二（降级策略）仍为**设计目标态**，未全部落地。

**已有等价能力（已落地）**：

- **OOM / 锁超时自愈**（§二.4 的"绝不崩溃"底线）：`gsv_engine.py` 120s 窗口累计 3 次 CUDA OOM
  触发 `reset_engine` 自动重置；引擎锁 55s 超时抛 `EngineStalledError` 转 503，流式 worker 卡死
  走 `_mark_stalled` / `_drop_stalled_model` 降级重建；另有进程级看门狗（`ADR_ENGINE_WATCHDOG_SEC`）。
- **CPU ONNX BERT**（§二.1 的 ORT 替代）：`gsv_engine.py` `_OnnxBertFeat`（`bert_onnx="auto"`，
  CPU 环境自动启用，含导出缓存与 torch 回退）。
- **慢机收短分块**（§二.2 的单一阈值版本）：`policy.py` `slow_rtf > 1.0` 收短流式分块，
  `runtime.py` 滚动窗口 RTF 中位数联动同值——但收窄到 8~10 字 / 长句 30 字的**档位化**数值未实现。
- **PCM 段缓存**（§二.3）：`_SEG_CACHE` 进程内 LRU 双上限（条数 `ADR_SEG_CACHE_MAX`、字节
  `ADR_SEG_CACHE_MB`），高频短语零前向命中。
- **训练让路**（§二.4）：`console.py` 训练启动前 `reset_engine` 释放常驻推理显存（有合成在跑 /
  释放失败返回 409 中止本轮），训练结束无排队任务时后台预热恢复。
- **RVC 可选降级**：`modules.toml` rvc 模块 `required = false` + degrade 提示（但按显存自动关闭
  RVC Index 未实现）。

**未落地（仍是设计目标）**：

- **Tier 1/2/3 三档显式判定**：`device.py` / `policy.py` 无分档枚举，仅 `slow_rtf` 单一阈值；
  启动探针不输出档位结论。
- **Tier 3 自动裁剪矩阵**（§二.1/2/4 的档位化部分）：自动禁 CUDA Graph、按显存自动关 RVC Index、
  首包 8~10 字 / 长句 30 字硬切——均未实现，现靠 env / 壳配置（`shell.json` → `ENV_REGISTRY`）
  手动控制。
- **CPU 线程动态调整**：`policy.py` 未实现自动 `cores - 1`；现走 `ADR_TORCH_THREADS` 显式配置。
- **ONNX BERT 的"30% 前端开销降低"量化验收**：能力已落地，收益未按本规范口径实测留证。

结论：已有能力覆盖了"极端异常不崩溃 + 纯 CPU 可跑 + 训练让路"的底线，但"启动识别档位 → 运行时
按档位自动下发参数覆盖"这条主链路尚未闭环，§一矩阵落地前本文状态应视为**设计中**而非已完成。