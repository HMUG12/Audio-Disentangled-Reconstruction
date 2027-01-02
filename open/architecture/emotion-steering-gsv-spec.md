# GSV 情感引导（CoCoEmo 思路移植）实施规范

> 状态：方案归档（2027-01-01），待实施。
> 来源：外部研究笔记《CoCoEmo 搬到 GSV — 可行性与做法》（用户提供），已对照本仓库 vendor 的 GSV 代码逐条核实。
> 关联：[future-optimization-roadmap.md](future-optimization-roadmap.md) §7（情感表现力）、[index-tts-hybrid-resource-spec.md](index-tts-hybrid-resource-spec.md)。
> 论文：CoCoEmo arXiv:2602.03420（MIT）；参考 EmoSteer-TTS 2508.03543 / TED-TTS 2601.03170 / 权重合并 2407.00766。

---

## 一、 核心思路与代码核实结论

CoCoEmo 的做法：同一人"平静 vs 情绪"成对录音 → 在语言模型（GPT 段）若干层记录
注意力输出激活 → 情绪组均值减平静组均值得到"情绪方向向量" v → 合成时
`新激活 = 原激活 + α × v`。混合情绪 = 向量按比例相加（如 0.7×悲 + 0.3×怒）。免训练。

对照本仓库 vendor 代码（third_party/gpt_sovits, 钉 d523079）逐条核实：

| 论断 | 核实结果 |
| --- | --- |
| `set_ref_audio` 依次做 `_set_prompt_semantic`(给 GPT) / `_set_ref_spec`(给 SoVITS)；路径不变则不重载 | ✓ TTS.py L750/L764/L808 |
| GSV 推理走 `T2SBlock`（普通类，不经过 nn.Module）→ **挂 hook 无效** | ✓ t2s_model.py L89；process_prompt L136/L231 直接取 `layer.self_attn.out_proj.weight/bias`（L340-343） |
| 注入点 = 注意力输出进 out_proj 之前；**免 hook 技巧**：把 `α×W×v` 加到 out_proj.bias 上，效果数学等价，核心代码零改动 | ✓ 注入点核实；等价性为数学推导（合成后须还原偏置） |
| GSV v2 GPT 实际 24 层 / 宽 512 / 16 头（s1longer-v2.yaml）；t2s_model.py 头部 default_config 的 12 层 8 头不是实际配置 | ✓ |
| CoCoEmo 现成向量（896/1024 宽）不可用 — 尺寸不匹配且各模型维度语义不对齐，必须用实际权重重新提取 | ✓（推论必然成立） |
| 在声学段（SoVITS）引导会明显伤音色 → 只做 GPT 段 | 论文结论，GSV 上未验证 |
| GSV v2Pro/v3/v4 差异：两路参考拆分只适用 v1/v2/v2Pro；v3/v4 声码器路径要求参考与 GPT 提示同一条音频，拆开会错位 | 与 vendor 代码结构一致 |

论文关键数字（英语模型，供量级参考）：情绪贴合 TEP 0.197→0.504（IEMOCAP 文字-情绪不一致场景）；
音色相似度基本不变（0.871→0.870）；α 稳定区间 0~4.5，α=6 偶发听不清。

## 二、 实施顺序（按性价比）

### 步骤 a：两路参考分开喂（最先做，几乎零改动）
`GPT 吃情绪参考、SoVITS 吃平静参考`，用现成私有方法组合即可，不动文件：

```python
tts.set_ref_audio(情绪wav)
tts._set_ref_spec(平静wav)          # 只换 SoVITS 这一路
for r in tts.run({"ref_audio_path": 情绪wav, ...}):
    ...
tts._set_ref_spec(情绪wav)          # 用完还原
```

- 交叉测试（GPT 平静/情绪 × SoVITS 平静/情绪 共 4 组、同种子、盲听）可判定
  "情绪到底有多少由 GPT 决定" — 若 GPT 路几乎无变化，后续引导实验直接停。
- 正式化：`run()` 的 set_ref_audio 段后加可选参数 `timbre_ref_path`；
  **缓存键与合批签名必须带上它**。
- 附带手段：SoVITS 多参考风格向量取平均（module/models.py decode），
  `aux_ref_audio_paths` 混入第二条可做音色/风格调和。

### 步骤 b：按情绪自动选参考（半天级，效果最可预期）
即 roadmap §7 的"多情绪参考音频自动路由"：档案绑定多条带情绪标签的 ref
（平静/开心/严肃/客服），按 `prompt_tags` 自动路由。本规范与其互为补充：
b 管"参考带动情绪"，引导向量管"参考之外的连续旋钮"。

### 步骤 c：引导向量实验（风险最大，放后）
1. **数据**：同一人同句成对录音（平静 + 单情绪），起步每类 30~50 对（每条 3~10s，
   GSV ref 处理函数会拒收超范围）；公开库 ESD（10 位普通话说话人，仅限研究用途）或自录。
2. **提取**（新文件 `adr/tools/extract_emotion_vec.py`）：
   - 输入拼接 = 参考文字音素 + 目标文字音素（借
     `tts.text_preprocessor.segment_and_extract_feature_for_text` 顺取 BERT 特征）；
   - 语义 token = 平静参考 token + 目标录音 token（借 `tts._set_prompt_semantic`
     → `tts.prompt_cache["prompt_semantic"]`）；
   - **注意**：_set_prompt_semantic 结尾补 0.3s 静音 ≈ 8 个 token，
     取"最后一个位置"会取到静音 — 改为目标段去尾后取平均（两种都试）；
   - 读激活：把 `T2SBlock.process_prompt` 用纯 Python 重写（参照
     `adr_t2s_static_kv.py` 的 `_decode_step`/`_static_kv_batch1`，mask 照抄），
     逐层记录 `attn[0, 目标起点:-8].mean(0)`；
   - 选层：留出验证句看哪几层可分性最好，取前 2~3 层（不照抄 17/14 或 6/8/1）。
3. **注入**（新文件 `adr/models/emotion_steer.py`）：

```python
@contextmanager
def steer(tts, vecs, alpha):        # vecs = {层号: 512 维向量}
    layers = tts.t2s_model.model.h.layers
    saved = {}
    with torch.no_grad():
        for i, v in vecs.items():
            proj = layers[i].self_attn.out_proj
            saved[i] = proj.bias.clone()
            proj.bias.add_(alpha * (proj.weight @ v.to(proj.weight)))
    try:
        yield
    finally:
        with torch.no_grad():
            for i, b in saved.items():
                layers[i].self_attn.out_proj.bias.copy_(b)
```

4. **必须做随机向量对照**（等长随机向量替换 v）— 很多"有变化"只是扰动。

### 步骤 d：情绪微调权重合并（最后，成本最高）
每类情绪各微调一份按比例平均权重（2407.00766 验证过平滑插值）；
缺点是每类都要数据 + 训练，换比例要重新生成。

## 三、 接入 ADR 的改动清单（步骤 c 落地时）

1. `gsv_engine.py`：`synthesize` / `synthesize_stream` 增加 `emotion`、`alpha` 参数；
   `steer` 必须包住**整个** `for ... in self._tts.run(inputs)` 循环（run 是流式产出的），
   且放在引擎锁**内**（偏置是全局状态）。
2. 合批：带情绪的请求**不走合批**（`gsv_coalescer.py` 例外路由；改 `_signature` 加参数亦可但更繁）。
3. 两处缓存必须带情绪参数（否则回放无情绪旧音频）：
   `gsv_runtime.py` 的 `_seg_cache_key`；`adr/server/tts_cache.py` 的 `_KEY_FIELDS`
   （**CACHE_VERSION 加一** — 该缓存落盘保存）。
4. 与加速开关的交互（需实测）：
   - 静态 KV（ADR_T2S_STATIC_KV）：与推理共用同一偏置张量 → 改偏置应生效；
     **须核对本仓桥接是否引用原张量还是拷贝**；
   - CUDA Graph：录好的图读固定内存地址 → 原地改偏置**应当**在重放时生效（推断，需实测）；
     但分桶 runner 另有一份 GPT（`CUDAGraphRunner.load_decoder`，属性名是
     `attention.out_proj` 非 `self_attn`，存于 `adr_t2s_bridge` 的 `_bridge_cache`）—
     要改那一份；**实验阶段直接关 CUDA Graph 最省事**；
   - GSV 上游新 t2s_accel 也自带一份权重，升级 GSV 时需重新核对。
5. 资源：仅多存几个 512 维向量 + 每次合成几次小矩阵乘法，8GB A2000 可忽略。

## 四、 验收与放弃标准

**成功标准**（建议值）：
1. 未参与提取的 20 句盲听二选一，≥15 句引导版更像目标情绪（纯蒙概率约 2%）；
2. α 1→3 听感逐步加强；
3. 不吞字不复读（ASR 核对）、音色不变；
4. 明显优于随机向量对照。

**放弃标准**：各层单独与组合、两种取激活方式都试过仍赢不了随机向量；
或只有 α 加到开始吞字时才听得出变化。

**明确不解决**（引导的边界）：哭腔/大喊（引导只能放大模型已有的倾向，
要用真实情绪参考 a/b 或专门数据微调）；电音（多出在 SoVITS/声码器/参考质量，
排查法 = 固定文字与种子只换 SoVITS 权重或参考对比）；自然对话感与句内情绪切换
（后者参考 TED-TTS）；整句单一强度，无句内渐变。

## 五、 与现有体系的关系

- 与 G3 情感线（style_presets 采样参数 + prompt_tags 插件）互补：预设管分档风格，
  步骤 b 管参考路由，引导向量补"连续强度旋钮"；三者叠加是完整的情感控制面。
- 依赖钉版：本方案不新增任何依赖（纯 torch 张量操作），不触碰依赖欠账清单。
- 验证工具复用：盲听对齐 `scripts/mos_ab_test.py`，ASR 核对复用训练门禁的 ASR 回调。

---

## 六、 实验记录（2027-01-01）

### 实验 1：步骤 a 交叉测试（GPT/SoVITS 两路参考拆分）
- 资产：`我的声音`(V1 自然) vs `我的声音V2`(V2 冷淡) — 同人同文案不同演绎，构成成对参考。
- 4 组合 × 3 句（底模零样本、seed=42）：SECS 全部 0.73~0.79，组合间差异 ≤0.02 —
  **SECS 对同说话人的情绪归属无判别力**，归属判定依赖盲听。
- 工程教训（两次踩坑，探针已修）：
  1. **prompt_text 为空 → GSV 静默进入 prompt-free 模式**：GPT 路不消费参考语义
     （C2≡C4 输出完全相同）。此前所有零样本评测均跑在此模式；评测基线应补
     带正确 prompt_text 的对照条件。
  2. **prompt_text 错配比没有更糟**：ASR 转写直接喂入后输出可懂度反而从
     0.71~0.76（free）跌到 0.19~0.48，且引发提前截断（1.8s 短输出）—
     prompt_text 必须人工校对，宁缺勿错。
  3. **绕过引擎直接写 `tts.run()` 输出会削波**：原始输出是 int16 刻度
     （peak ~10^4），引擎流式 worker 内置 `>1.5 → /32768` 归一化；外部复现
     必须同样处理。
- 结论：拆分机制本身工作正常（`set_ref_audio` + `_set_ref_spec` 可安全换路），
  moss 人设本身情感变化不明显 → 交叉测试的价值判定转由 nori 情感测试接力。

### 实验 2：nori 情感表现力（文本驱动 + 采样参数驱动）
- 4 条情绪文本（元气/冷淡/哭腔/愤怒）× 3 条件（natural / matched 预设 /
  contrast 反差预设），nori 微调权重、同文本同种子。
- 盲听结论（用户判定）：**幅度变化明显，matched 相对 natural 提升约 +30%**；
  contrast（元气文本配 MOSS 参数）明显违和 → 采样参数是真实的情感杠杆。
- 客观佐证：韵律节奏随参数变化（元气 matched 3.82s vs natural 4.46s；
  冷淡 matched 6.18s vs natural 5.62s — 低温采样确实改变节奏）。
- **下一步**：+30% 之后剩余空间主要在参考音频（style_presets 的 record_guide
  本就是"人设的主要杠杆"）→ 按规范步骤 b 落地"多情绪参考自动路由"。

### 实验 3：步骤 b 落地 — 多情绪参考自动路由（2027-01-02）
- 实现（`6bc7c00` 之后批次）：
  - `voice_library.bind_emotion_ref/remove_emotion_ref`：档案绑定多条带情绪
    标签的 ref（`refs/<tag>.wav` + meta.emotion_refs），复用 ref 的 3~10s
    时长兜底；load_voice 解析为绝对路径，丢失文件条目剔除不让档案加载失败。
  - `adr/models/emotion_router.py`：意图 → 条目，两级匹配（显式 tag 精确命中
    优先 → keywords+标签名子串计数打分）；未绑定/未命中返回 None 回退默认
    参考，路由是增强不是硬依赖。
  - `SynthesisService.profile_fill(emotion=...)`：路由命中换 ref + 条目自己的
    prompt_text（错配 prompt 是毒药 → 条目转写优先于档案默认）；请求显式
    ref 时不路由。v2 wire 新增 `emotion` 参数透传。
- 最小验证（`scripts/probe_emotion_route.py`，V1 自然/V2 冷淡成对参考，底模
  seed=42，不写用户档案库）：意图"自然 日常聊天"→V1、"冷淡 理性"→V2，
  路由断言全过；采样参数按路由联动（moss 参数配 V2）。
- 待盲听观察点：`系统播报_routed_moss` 输出 12.4s（同文本其余条件 ~6s）—
  **用户判定：嘶哑且音色偏离**（非"慢而稳"）。
- 嘶哑诊断（`scripts/probe_moss_hoarse_diag.py` 变量隔离矩阵）：
  V1 配同样 moss 参数同样劣化（12.42s）→ **触发器是 moss 低温采样参数
  (0.65/10) × 长句连续 AR 生成，不是 V2 参考**；换种子 (s100→7.7s)、
  分句 (cut5→8.0s)、natural 参数 (→6.0s) 均恢复。坏例 ASR 重合率 1.00 →
  韵律级劣化（拖沓慢读）而非内容级。低温长句采样漂移是已知 AR 方差
  (±27%) 的极端表现。
- **结论/规范**：情绪参考路由与采样参数不要双重叠加 — 参考自带演绎
  （"换底子"），参数保持 natural 档即可；激进参数档只应来自显式请求。
  生产接线（profile_fill）本就只换 ref+prompt、不自动套预设参数，符合该
  规范；探针中"路由联动预设"是实验性行为，不复现于产品链路。
- 已知成本：多参考交替合成会在两次 `set_ref_audio` 间触发重载
  （prompt_cache 按路径缓存），高频交替场景收益/成本待实测。
- **下一步**：用户为常用音色录制 2~3 条情绪参考（按 style_presets record_guide），
  真实档案绑定后实测路由收益；WebUI 情绪选择控件后置。

### 实验 4：自举情绪参考（2027-01-02，零录音素材路线）
- **前提变化（用户约束）**：无法录制情绪演绎参考，也无现成素材 — 步骤 b 的
  "多条情绪 ref" 必须换来源。三路线：B 自举合成参考（零素材，已实验）/
  A 旧素材声学分桶挖掘（需旧录音）/ C 文本+参数杠杆（已验证 +30%，兜底叠加）。
- **路线 B 机制**：用现有档案 + matched 采样参数 + 情绪标记文本合成 6~8s
  演绎音频（元气/温柔/冷淡），经可懂门（ASR 重合率）后存为情绪参考 —
  SoVITS 模仿参考的韵律底子，"参考带动情绪"不要求参考来自真人录音。
- 实验（`scripts/probe_emotion_bootstrap.py`，nori 权重 seed=42）：
  - 自举参考：元气 7.6s/重合率 0.86 ✓、温柔 6.8s/0.77、冷淡 5.6s/0.73
    （后两者为 CPU small-ASR 对情绪语音的常规误听，非截断/劣化）。
  - 同句对比：自举参考输出 SECS(vs 原ref) 0.678~0.693 vs 基线 0.656 —
    **音色保持达标（Δ≤0.05）**，输出全部可懂，无劣化放大（嘶哑教训未复现）。
- 坑：演绎文本过长会被 8s 裁剪截掉尾句（首轮可懂门全挂）— 自举文本须
  控制在 25~32 字，让合成自然落在 5~8s。
- **待盲听**：`测试/emotion_bootstrap/test_routed_{元气,温柔,冷淡}.wav`
  vs `test_baseline_orig_ref.wav` — 情感幅度差异用户判定。

### 实验 4b：自举第二轮 — prompt_text 匹配是关键杠杆（2027-01-02）
- 第一轮盲听（用户判定）：boot 参考自身区分度 20~30%，但路由到中性测试句后
  区别度/细腻度 **<12%**（音准保持 95%）；用户猜测 56% 概率是测试句情感不足。
- 机制解释（双变量隔离，`probe_emotion_bootstrap2.py`）：**routed_free（换参考
  但 prompt-free）输出时长与基线逐位相同**（4.46/5.70/5.62）— prompt-free
  模式下 GPT 路不消费参考语义，换参考只动 SoVITS 声学层，韵律几乎不变
  （即步骤 a 教训 1 的 C2≡C4 现象在自举线上复现）；**routed_prompt（换参考 +
  自举转写作 prompt_text）时长全部偏离**（4.06/4.34/4.34）— GPT 路开始
  消费参考语义，韵律真正变化。
- **结论：自举参考必须配精确 prompt_text**（自举音频转写逐字已知，零错配
  风险 — 把"错配是毒药"教训变成了"精确匹配是杠杆"）。产品化时
  bind_emotion_ref 的 prompt_text 必填。
- 待盲听：`round2_{元气,哭腔,冷淡}_routed_prompt.wav` vs `*_baseline_orig.wav`
  （9 文件，情绪测试句 + prompt 匹配条件）。
- 产品化路径（若盲听过）：档案"一键生成情绪参考" — 后台按 3~5 个内置风格
  自举合成+门禁+bind_emotion_ref，全程零录音，**参考转写自动写入 prompt_text**。
- WebUI 情绪选择控件已接线（`1a485d5`，native 端点 emotion 参数 +
  /profiles emotion_tags + pro 面板下拉联动）。

### 实验 4c：自举第三轮 — 组合拳（参考层×参数层）+ 桶细化（2027-01-02）
- 二轮盲听（用户判定）：**区别度 30~40%**（prompt_text 匹配杠杆确认，从
  一轮 <12% 提升）；哭腔 routed_prompt 读太快（温柔桶不适合哭腔，应伤心
  带埋怨）；元气 routed_prompt 丢了"诶嘿嘿～"笑声（free/baseline 反而把握
  住了）；冷淡微电音 = 训练素材问题（机制无关）。
- 三轮动作：①自举"伤心"桶（哭腔专属，慢速 0.9 自举，重合率 0.95）；
  ②routed_prompt + matched 参数叠加（短句低温漂移风险低，嘶哑教训只在
  长句）；③元气三 seed 打磨笑声把握。
- 客观信号：哭腔组合拳 6.8s（二轮 prompt 版 4.34s → 速度归位）；元气
  s42/s100 均 4.16s、s7 3.92s（seed 间韵律分化可见）。
- 待盲听：`round3_{元气_combo_s42/s100/s7, 哭腔_combo_s42, 冷淡_combo_s42}.wav`
  vs 二轮/基线对照 — 区别度与细节（笑声/哭腔节奏）用户判定。
- 三轮盲听（用户判定）：**路线验证通过，达到产品化门槛** —
  - 元气 s7 好；s42/s100 语气词读错（seed 敏感，语气词是薄弱点）
  - **哭腔 combo 40~50% 区别度/细腻度**（伤心桶+慢速组合拳成立）
  - 新发现通用问题（非情感线，文本前端层）：语气词（喵~/呜呜——等）把控
    不稳；**特殊符号可导致单音拖 5s+**（疑似 g2p 符号映射 bug，待专项诊断）；
    语言混说掉速。→ 已记入 roadmap 待办。
- 产品化决策：档案"一键生成情绪参考"立项 — 自举合成（情绪文本+matched
  参数，25~32 字）→ ASR 可懂门 → bind_emotion_ref（转写必填）→ WebUI
  情绪下拉可用；元气类多 seed 择优。

## 七、 同文本多情绪路线（2027-01-02 采纳外部调研《同一句话不同情绪》）

用户核心痛点：同一句中性文本（"真的，真的吗？"）跨情绪区分度不足。
调研要点与本规范的衔接：

- **按字猜语气的直通道**【代码核实】：中文文本 BERT 特征直接进 GPT 输入
  （TextPreprocessor.get_bert_inf → t2s_model bert_proj），英文/日文填零 —
  字面语义和情绪参考在"打架"。→ 调研实验 3（BERT 特征乘 0/0.5/1/1.5 +
  借语境），几十行推理代码，GSV 无先例。
- **前端符号语义**【代码核实】：首分句 <4 字自动补"。"（实际输入
  "。真的，真的吗？"）；连续 ?! 只留第一个；"……"并成一个"—" 字面标点
  表达情绪部分被吃掉。
- **评测尺子**（调研实验 1，立基线）：同句 5 情绪 × 4 种子 = 20 条，盲听
  五选一 + 强烈度 1~5 分；瞎猜 20%，目标安静 55%+/加噪 45%+。**此前
  30~40%/40~50% 的口径与该算法不可直接比** — 先立尺子再谈提升。
- **实验顺序**（成本从低到高）：
  1. 实验 1 尺子（零改动）：20 条基线 + 盲听协议
  2. 实验 2 文本带情绪（零代码）：语气词加料版 + "带头句合成再剪掉" trick
  3. 实验 3 BERT 旋钮（几十行）：特征缩放/借语境，配盲听+ASR 错字率
  4. 实验 4 批量造参考择优（离线）：每情绪 16 候选 → 可懂门 + 韵律指标
     （音高均值/起伏/句末走向/时长/停顿）→ 取前 2 人耳定稿 — 与"一键生成
     情绪参考"产品化合并实现（多 seed 择优即此实验的落地形态）
  5. 实验 5 IndexTTS2 外援造参考（离线）：bilibili 许可需先核对分发条款
- **暂不做**：DPO/RL 微调、完整 CFG（GSV 训练未做条件丢弃）、逐词控制重训、
  连续强度旋钮（先分清类别再谈细腻度）。
- **流式符号补充诊断**（`probe_symbol_stream.py`）：非流式 0/10、流式
  0/20 时长异常（未复现"单音 5s+ 不停"），但 `nya~`(半角) seed42 抓到
  **TTFB 7.15s 尖刺**（正常 1.0~1.8s，seed 敏感）— 拖音体感可能含长静音
  成分；完整复现需用户原始触发文本（已索取）。

### 实验 1 结果：盲听基线尺子（2027-01-02，用户单人盲听）
- 协议：「真的，真的吗？」× 5 情绪（惊喜/怀疑/委屈/冷淡/生气）× 4 种子
  = 20 条，当前最优方案（自举参考+精确 prompt_text+matched 参数），
  匿名化 t01~t20（`probe_emotion_ruler.py`）。
- **总正确率 9/20 = 45%**（瞎猜 20%，单人有效线 ≥9 条 — 压线有效，弱）；
  强烈度（10 分制）答对条目均分 6.6。
- 单情绪：冷淡 4/4（最鲜明）；惊喜 3/4；怀疑 2/4（2 条被听成惊喜 —
  上扬问句混淆，与调研论文 5/6 预测一致）；**委屈 0/4、生气 0/4**。
- 混淆洞察：惊喜是"吸铁石"（20 条中被选 9 次，仅 3 次为真）；委屈/生气
  自举参考未把情绪带出来（0/8 全错）。
- **后续对照基线 = 45%**；改进实验（实验 4 候选择优优先）须提升 ≥15 个
  百分点才算数（调研停止条件）。