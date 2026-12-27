# TTS API 规范

> 面向 N.E.K.O 与一切需要 TTS 服务的接入方
> 协议蓝本：GPT-SoVITS api_v2（经 api_neko 验证的 N.E.K.O 消费面）

ADR 训练产物（微调权重 + 音色档案）通过 HTTP 服务对外提供。为最大化兼容，服务同时暴露 GSV api_v2、GSV api_v3、OpenAI 兼容与 ADR 原生四个协议面；其中 v2 面用于 N.E.K.O / GPT-SoVITS 生态零改造接入，原生面把音色档案作为一等公民。

版本口径：当前预览版本 **1.3.2-Preview**（预览通道，功能与接口可能继续调整）；镜像与安装包标签同为 **1.3.2-Preview**。

## 1. 快速启动

在仓库根目录执行：

```text
python -m adr.server                 # 默认 127.0.0.1:9881（仅本机，与 GSV api_v2 端口一致）
python -m adr.server -p 9880         # 自定义端口
python -m adr.server --addr 0.0.0.0  # 局域网访问（必须设置 ADR_TTS_API_KEY）
```

| 环境变量 | 说明 |
|---|---|
| `ADR_TTS_DEFAULT_PROFILE` | 默认音色档案名；请求未带 `ref_audio_path`/`profile` 时回退使用 |
| `ADR_TTS_API_KEY` | API Key（鉴权），逗号分隔可配多个；**未设置则不鉴权**（默认，N.E.K.O 零改造） |
| `ADR_ALLOW_UNAUTHENTICATED` | 监听 `0.0.0.0` 且未设 API Key 时的显式放行开关（仅告警，不推荐） |

端口与监听口径：

- 默认只监听 `127.0.0.1:9881`，仅本机可访问。
- 传 `--addr 0.0.0.0` 时必须设置 `ADR_TTS_API_KEY`；否则服务拒绝启动（退出码 2）。确需无鉴权监听时，必须显式设置 `ADR_ALLOW_UNAUTHENTICATED=1`，此时只打印安全警告。
- 桌面壳通过局域网开关启动时同样遵循上述判定，并以“用户显式操作”处理为仅告警。

首次请求会加载引擎（约 10 秒冷启动），之后常驻；权重支持请求级热换。推理串行（引擎内部锁），并发请求排队 —— 与 GSV api_v2 部署行为一致。

## 2. 协议面总览

| 协议面 | 前缀 | 主要端点 | 适用场景 |
|---|---|---|---|
| GSV api_v2 兼容层 | `/api/v2` | `POST/GET /tts`、`GET/POST /set_gpt_weights`、`GET/POST /set_sovits_weights` | N.E.K.O、GPT-SoVITS 生态客户端 —— **零改造接入** |
| GSV api_v3 兼容层 | `/api/v3` | `GET /voices`、`WS /tts/stream-input` | N.E.K.O 的 v3 双工流式消费面 |
| OpenAI 兼容层 | `/v1` | `POST /audio/speech`、`GET /models` | 现有 OpenAI TTS 客户端 / N.E.K.O 的 OpenAI provider |
| ADR 原生 API | `/api/adr/v1` | `/health`、`/readyz`、`/profiles`、`/tts` | 新接入方；音色档案一等公民，无需管理音频文件路径 |
| 健康与探活 | `/api/adr/v1` | `GET /health`（存活）、`GET /readyz`（就绪） | 监控、负载均衡、容器 HEALTHCHECK |

四个合成面共用同一套档案解析、`media_type` 白名单与合成内核；差别主要在请求字段名、流式分帧方式和错误外壳。音色档案的目录结构与字段优先级见 §6。

## 3. GSV api_v2 兼容层

### 3.1 `POST /api/v2/tts`（同时支持 GET 查询参数）

请求体 JSON，与 GPT-SoVITS api_v2 同名同义。

**必填字段（参考音频二选一，`text` 始终必填）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `ref_audio_path` | str | 参考音频绝对路径（3-10 秒干净人声） |
| `profile` | str | **ADR 扩展**：音色档案名（见 §6），自动解析参考音频与权重 |
| `text` | str | 要合成的文本（始终必填） |

`ref_audio_path` 与 `profile` 至少给一个；两者都未给时回退 `ADR_TTS_DEFAULT_PROFILE`。`profile` 还可用别名 `voice` 传入。

**协议内支持（透传引擎）：**

| 字段 | 默认 | 说明 |
|---|---|---|
| `prompt_text` | `""` | 参考音频对应文本 |
| `text_lang` / `prompt_lang` | `zh` | 语种（自动转小写） |
| `media_type` | `wav` | `wav` / `mp3` / `raw` / `ogg` / `aac`（ogg/aac 需 ffmpeg） |
| `streaming_mode` | `false` | `0/1/2/3` 或 bool，语义见 §3.2 |
| `text_split_method` | `cut5` | 切句方式（cut0/cut1/cut2/cut3/cut5...） |
| `speed_factor` | `1.0` | 语速（仅非流式生效） |
| `seed` | `-1` | 随机种子；流式传给首段 |
| `top_k` / `top_p` / `temperature` | `15/1.0/1.0` | 采样参数（仅非流式生效） |
| `fragment_interval` | 引擎默认 | 分段间隔（秒），未传时用引擎侧默认值 |
| `t2s_weights` / `vits_weights` | null | **ADR 扩展**：请求级热换 GPT/SoVITS 权重 |

**接受但忽略（ADR 引擎不支持，仅为协议兼容）：**

`aux_ref_audio_paths`、`batch_size`、`batch_threshold`、`split_bucket`、`parallel_infer`、`repetition_penalty`、`sample_steps`、`super_sampling`、`overlap_length`、`min_chunk_length`。

> `fragment_interval` 会透传给引擎，不属于忽略项；其余批处理 / 步数 / 并行类参数仅为协议兼容。

### 3.2 `streaming_mode` 语义（与 api_neko 逐字对齐）

| 值 | 行为 |
|---|---|
| `0` / `false` | 非流式，返回完整音频 |
| `1` / `true` | 分段流：按句切分逐块返回（ADR 流式引擎的本征模式） |
| `2` | 真流式（ADR 中与 1 行为一致） |
| `3` | **mode 2 的别名** —— 官方是“真流式 + 定长块”，ADR 不实现定长切块，按句切块行为同 2 |
| 其他 | `400 {"message": "the value of streaming_mode must be ..."}` |

注：JSON `true`（bool）在 Python 中 `True == 1`，自然落分支 1 —— 与 GSV 官方 api_v2 行为一致。

### 3.3 流式响应字节格式（客户端拼接契约）

```text
第 1 块:  44 字节 WAV 头（单声道 / 16bit / 服务端采样率）
第 2+ 块: 裸 s16le PCM 小端块（无任何封装）
```

客户端收到后顺序写入同一个 wav 文件（或直接送播放器）即可。

Python 拼接示例：

```python
import requests

r = requests.post("http://127.0.0.1:9881/api/v2/tts", json={
    "text": "这是流式合成测试",
    "profile": "my_voice",          # 或 ref_audio_path
    "streaming_mode": 1, "media_type": "wav",
}, stream=True)

with open("out.wav", "wb") as f:
    for chunk in r.iter_content(chunk_size=4096):
        f.write(chunk)              # 头 + 裸 PCM 顺序落盘即是合法 wav
```

> **非 wav 格式的流式限制**：上述“头 + 裸块”契约只在 `media_type=wav` 时成立。请求 `ogg` / `aac` / `mp3` 等压缩格式时，当前实现是**每块各自独立编码成完整容器**，顺序拼接不等于一个合法单流；需要边收边播或落盘成单文件时请用 `wav`，由客户端自行转码。`raw` 为裸 s16le PCM，可顺序拼接，但需自行补 WAV 头才能作为文件使用。

流式响应一旦开始就无法再改写 HTTP 状态码；合成中途失败（显存不足、英文依赖缺失等）会直接断流并记录服务端日志，客户端应按“收到的字节不完整”处理。

### 3.4 错误格式

错误响应统一带 `message` + `code` 两个字段；`detail` 在 HTTPException 与 422 场景保留（只增不改）：

| 状态码 | 场景 | 示例 |
|---|---|---|
| 400 | 参数/请求数据错误 | `{"message": "text is required", "code": "invalid_params"}` |
| 400 | 媒体类型不在白名单 | `{"message": "unsupported media_type: ...", "code": "invalid_params"}` |
| 401 | API Key 缺失或错误 | `{"detail": "unauthorized", "message": "unauthorized", "code": "unauthorized"}` |
| 404 | 音色档案不存在 | `{"message": "profile not found: xxx", "code": "profile_not_found"}` |
| 413 | 文本/请求体超上限 | `{"message": "text too long: ...", "code": "payload_too_large"}` |
| 422 | 请求体字段校验失败 | `{"detail": [...], "message": "text: Field required", "code": "validation_error"}` |
| 500 | 服务端内部故障 | `{"message": "tts failed", "Exception": "...", "code": "internal_error"}` |
| 503 | 依赖缺失/设备/模型不可用 | `{"message": "tts failed", "Exception": "...", "code": "dependency_missing"}` |
| 503 | 合成/合批/流式队列已满 | `{"message": "busy: synthesis queue full", "code": "busy"}`（队列上限可用 `ADR_TTS_MAX_QUEUE`、`ADR_TTS_COALESCE_QUEUE_MAX`、`ADR_TTS_STREAM_QUEUE_MAX` 调整，后两者默认 256） |
| 503 | 引擎仍在预热 | `{"message": "合成引擎正在预热, 请稍后重试", "code": "engine_loading", "stage": "..."}`，带 `Retry-After: 5` |

`Exception` 字段仅在 v2 合成失败时出现（GSV wire 兼容，逐字保留）。客户端应按 `code` 决定是否重试 —— 500/503 是服务端问题，不要当成 400 参数错误反复重试。

错误码集中登记在 `adr/server/exceptions.py` 的 `WIRE_CODES`，v2 / v3 / OpenAI / 原生各面的错误外壳只做字段形态转换，码值不再分散写字面量。媒体类型错误沿用历史值 `invalid_params`（语义键 `unsupported_media` 只登记不换值），调用方按字符串匹配的既有逻辑零改动。

### 3.5 权重切换端点（全局语义）

```text
GET  /api/v2/set_gpt_weights?weights_path=GPT_weights_v2/demo-e8.ckpt
GET  /api/v2/set_sovits_weights?weights_path=SoVITS_weights_v2/demo-e8.pth
POST /api/v2/set_gpt_weights?weights_path=GPT_weights_v2/demo-e8.ckpt
POST /api/v2/set_sovits_weights?weights_path=SoVITS_weights_v2/demo-e8.pth
```

成功 `200 {"message": "success"}`；权重路径缺失返回 `400 {"message": "gpt weight path is required", "code": "invalid_params"}`；安全预检不通过返回 `400 {"message": "change gpt weight failed", "Exception": "...", ...}`；加载阶段的依赖/设备/权重损坏等内部故障按 §3.4 分流为 500/503。

**幂等与缓存**：幂等键是 `(绝对路径, mtime_ns, size)` —— 同一路径的文件被覆盖（音色包导入 / 训练产物替换）会重新做安全预检并重载；换权成功后自动清空 TTS 缓存，不会继续返回旧人声。

**浏览器跨站防护**：这类有副作用的端点默认拒绝浏览器跨站触发 —— `Sec-Fetch-Site: cross-site` 且 Origin 不在白名单（`tauri://localhost` / `http://tauri.localhost` / 本机 localhost 页 / `ADR_CORS_ORIGINS`）的请求返回 `403`。`<img>` / 顶层导航 / no-cors fetch 这类不带 Origin 的跨站 GET 同样被拒。不带 `Sec-Fetch-*` 头的后端客户端（N.E.K.O / curl / SDK）不受影响；配置了 `ADR_TTS_API_KEY` 时由鉴权兜底，该防护让位。

### 3.6 N.E.K.O 对接最短步骤

图解版见同目录 [`neko.md`](./neko.md)。

1. 启动本服务（默认端口即 GSV 标准端口 9881）；
2. N.E.K.O 的 TTS 后端类型选 GPT-SoVITS（api_v2），地址填 `http://127.0.0.1:9881` —— **无需任何改造**；
3. 参考音频二选一：
   - 传统方式：`ref_audio_path` 指向 `data/voices/<name>/ref.wav`；
   - 推荐方式：请求带 `"profile": "<档案名>"`（无需传音频路径）；
4. 权重切换：N.E.K.O 调 `set_gpt_weights` / `set_sovits_weights` 端点时，ADR 会预热对应权重（等价于 GSV 官方行为）。

示例请求（N.E.K.O 等价发出）：

```text
POST /api/v2/tts
```

```json
{
  "text": "你好世界",
  "text_lang": "zh",
  "ref_audio_path": "data/voices/demo/ref.wav",
  "prompt_text": "参考音频的文本",
  "prompt_lang": "zh",
  "media_type": "wav",
  "streaming_mode": 1
}
```

若 N.E.K.O 使用 OpenAI provider，把地址指向 `http://127.0.0.1:9881/v1/audio/speech`，模型名与音色名填 ADR 档案名即可，见 §5.2。

## 4. ADR 原生 API（`/api/adr/v1`）

| 端点 | 方法 | 说明 |
|---|---|---|
| `/health` | GET | 服务/引擎/当前权重状态（免鉴权） |
| `/readyz` | GET | 就绪检查；引擎不可用或卡死时返回 503（免鉴权） |
| `/profiles` | GET | 档案清单（名称/ref_audio 绝对路径/prompt/风格/权重/创建时间；分发式锁定档案另带 `locked` / `model_kind` / `author` / `license_notice`） |
| `/profiles/{name}/ref` | GET | 下载档案参考音频（audio/wav） |
| `/profiles/{name}/history` | GET | 档案权重版本历史 |
| `/profiles/{name}/rollback` | POST | 回滚到上一版权重（锁定档案拒绝） |
| `/profiles/{name}/export` | GET | 导出音色档案包：`kind=source`（默认，`.adrvoice` 可训练源模型）或 `kind=distribution`（`.adrmodel` 分发式模型：权重加密 + 签名 + 作者署名，`author` 必填）；锁定档案拒绝导出；受「导出模型包需要密码」保护 |
| `/profiles/import` | POST | 导入 `.adrvoice` / `.adrmodel` / `.zip` 包；`.adrmodel` 验签解密后以锁定档案入库 |
| `/tts` | POST+GET | 按档案名合成 |
| `/engine/restart` | POST | 重启合成引擎（释放显存并重新预热） |
| `/system/stats` | GET | 控制台总览：GPU/内存/磁盘/引擎状态/训练状态 |
| `/call` | GET | 调用控制台页（双端点参数调试 + 代码片段生成） |

`/system/stats` 引擎状态字段：`engine_loading`（后台预热中）/ `engine_ready`（权重就绪可合成）/ `engine_stage`（预热细分阶段 `queued → importing → loading → kernel → ready`，失败为 `failed`）。训练状态另带 `cpu_train`（本次是否 CPU 训练）、`progress`、`eta_sec`（按权重写入间隔估算的剩余秒数）；`/models/download/status` 带 `speed_mbps`、`eta_sec`、`downloaded_mb`、`total_mb`。

`/train/start` 设备门禁：检测不到可用 NVIDIA 显卡时，仅当设置 `train.allow_cpu=true`（训练页勾选「允许 CPU 训练」或设置页「训练与下载」）才走 CPU 训练，否则返回 `400` 并提示先勾选确认。

消费方探活推荐 `/health`；需要区分“服务活着但引擎没好”时看 `engine_stage`；容器/编排器需要“不可恢复降级”判据时用 `/readyz`（非就绪一律 503）。

原生合成请求：

```text
POST /api/adr/v1/tts
```

```json
{
  "text": "你好世界",
  "profile": "demo",
  "prompt_text": null,
  "text_lang": "zh",
  "prompt_lang": "zh",
  "speed_factor": 1.0,
  "seed": -1,
  "media_type": "wav",
  "streaming_mode": false,
  "t2s_weights": null,
  "vits_weights": null,
  "top_k": 15,
  "top_p": 1.0,
  "temperature": 1.0,
  "text_split_method": "cut1"
}
```

- `prompt_text` 为 `null` 时使用档案默认值；显式给出则覆盖档案。
- `t2s_weights` / `vits_weights` 为 `null` 时使用档案绑定权重；显式给出则请求级热换。
- `streaming_mode: true` 映射为 v2 分支 1（分段流），字节格式同 §3.3；`media_type` 白名单与错误格式同 §3。
- `text_split_method`：`cut0` 不切 / `cut1` 凑四句 / `cut3` 按句 / `cut5` 按标点。

curl 示例：

```bash
curl http://127.0.0.1:9881/api/adr/v1/profiles
curl -OJ http://127.0.0.1:9881/api/adr/v1/profiles/demo/ref
curl -X POST http://127.0.0.1:9881/api/adr/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "你好", "profile": "demo"}' --output out.wav
```

## 5. v3 与 OpenAI 兼容面

### 5.1 GSV api_v3 兼容层（`/api/v3`）

N.E.K.O 主程序的 GPT-SoVITS provider 会消费两个面：

**音色列表**

```text
GET /api/v3/voices
```

```json
[
  {"id": "_default", "name": "默认声音", "description": "ADR 默认档案 (demo)", "version": "v2"},
  {"id": "demo", "name": "demo", "description": "示例音色", "language": "zh", "version": "v2"}
]
```

`_default` 固定排在首位，指向默认档案或第一个可用档案。

**双工流式 WebSocket**

```text
WS /api/v3/tts/stream-input
```

鉴权（启用 API Key 时）三选一：查询参数 `?token=<key>`（v3 协议固有握手通道）、`?api_key=<key>`（仅 `ADR_ALLOW_QUERY_API_KEY=1` 时接受）、`Sec-WebSocket-Protocol` 子协议首元素。浏览器用子协议携带 key 时，服务端会在握手时回显该子协议。

客户端 JSON 命令与服务端消息：

```text
客户端 → {"cmd": "init", "voice_id": "demo"}
服务端 ← {"type": "ready", "voice_id": "demo"}

客户端 → {"cmd": "text", "data": "你好。今天天气不错。"}
服务端 ← {"type": "sentence", "text": "你好。", "task_id": 1}
服务端 ← <binary: 完整 WAV 帧>
服务端 ← {"type": "sentence_done", "task_id": 1, "chunks_sent": 1}

客户端 → {"cmd": "append", "data": "再补一句，"}
客户端 → {"cmd": "flush"}
服务端 ← {"type": "flushed"}

客户端 → {"cmd": "end"}
服务端 ← {"type": "done"}
```

- `init` 可携带 overrides：`text_lang`、`prompt_lang`、`speed_factor`、`temperature`、`top_k`、`top_p`、`seed`、`batch_size`、`text_split_method`、`media_type`、`fragment_interval`。其中 `media_type` 被忽略 —— 二进制帧恒为 WAV。
- 每个二进制帧都是**完整 WAV**（44 字节头 + s16le PCM），客户端自行抽取 PCM；不是 §3.3 的“仅首块带头”拼接口径。
- `text` 整段提交，由引擎内部切句后合成；`append` 累积文本并按标点边界切句；`flush` 处理缓冲余量；`end` 收尾并关闭会话。
- 已有标点的完整句子会立即合成，不必等待 `flush`。
- 会话 300 秒无消息返回 `{"type": "error", "message": "session timeout", "code": "session_timeout"}` 并关闭。
- 错误帧统一为 `{"type": "error", "message": "...", "code": "..."}`；`init` 阶段档案非法/不存在会回错误帧并关闭连接。

与 api_neko v3 的差异：ADR 无推理任务队列，按句串行合成；没有双 WebSocket 端点，只有 `/tts/stream-input` 一个双工通道；`task_id` 为会话内自增计数。

### 5.2 OpenAI 兼容层（`/v1`）

**语音合成**

```text
POST /v1/audio/speech
```

```json
{
  "model": "demo",
  "input": "你好，这是一段测试语音。",
  "voice": "demo",
  "response_format": "mp3",
  "speed": 1.0,
  "stream": false
}
```

| 字段 | 默认 | 说明 |
|---|---|---|
| `model` | null | ADR 档案名；官方标准名（`tts-1`、`tts-1-hd`、`gpt-4o-mini-tts` 等）不当作档案，回退默认档案 |
| `input` | `""` | 要合成的完整文本 |
| `voice` | null | OpenAI 语义的音色；非官方标准名时按档案名解析，官方音色名（`alloy`、`nova` 等）跳过 |
| `response_format` | `mp3` | `wav` / `mp3` / `aac` / `ogg` / `pcm`（`pcm` 映射为裸 s16le） |
| `speed` | `1.0` | 语速 |
| `stream` | `false` | `true` 时流式返回音频（v2 分支 1） |

ADR 扩展字段（OpenAI 协议外，可选）：`text_lang`、`prompt_lang`、`seed`、`top_k`、`top_p`、`temperature`、`text_split_method`、`t2s_weights`、`vits_weights`。

- `model` / `voice` 解析失败（名称笔误）会显式报错，不会静默换成默认人声；两者都是官方标准名时才回退 `ADR_TTS_DEFAULT_PROFILE`。
- `stream=true` 的字节契约与 §3.3 相同：`response_format=wav` 时首块 44 字节 WAV 头 + 裸 PCM；`pcm` 为裸 s16le；非 wav 格式逐块独立编码，不能顺序拼成单流。
- 错误响应改写为 OpenAI 风格：`{"error": {"message": "...", "type": "<type>", "code": "<code>"}}`。`type` 按上游状态码映射：400/422 → `invalid_request_error`、401/403 → `authentication_error`、404 → `not_found_error`、429 → `rate_limit_error`、5xx → `server_error`；`code` 透传 v2 错误码（如 `engine_loading`、`busy`），503 预热响应同时保留 `Retry-After` 头。

**模型列表**

```text
GET /v1/models
```

返回 `{"object": "list", "data": [{"id": "<档案名>", "object": "model", "created": 0, "owned_by": "adr"}]}`，供客户端模型下拉选择。

curl 示例：

```bash
curl -X POST http://127.0.0.1:9881/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "demo", "input": "你好", "response_format": "wav"}' --output out.wav
```

## 6. 音色档案（profile）机制

档案目录：`data/voices/<name>/`

```text
ref.wav    参考音频（3-10 秒干净人声）
meta.json  档案元数据
```

`meta.json` 主要字段：

```json
{
  "name": "demo",
  "prompt_text": "参考音频的文本",
  "t2s_weights": "GPT_weights_v2/demo-e8.ckpt",
  "vits_weights": "SoVITS_weights_v2/demo-e8.pth",
  "rvc_weights": null,
  "rvc_index": null,
  "style": "",
  "language": "zh",
  "created_at": "2026-01-01 00:00:00"
}
```

带 `profile` 请求时：参考音频取 `ref.wav`；`prompt_text`、微调权重（`t2s_weights` / `vits_weights`，可指向 ADR 微调产物）自动带上。

字段优先级：

1. 请求里显式给出的字段优先于档案值；
2. `ref_audio_path`、`prompt_text` 按“非空”判定 —— 显式空串也会回退档案值；
3. `t2s_weights` / `vits_weights` 按“是否为 `null`”判定 —— 显式空串不会回退；
4. `text_lang` / `prompt_lang` 未传时联动档案的 `language`（无档案时兜底 `zh`）。

档案名不存在 → `404 {"message": "profile not found: xxx", "code": "profile_not_found"}`。档案名含路径穿越或盘符成分 → `400`，档案解析面 `code` 为 `profile_invalid`，原生档案管理端点（历史/回滚/导出）为 `invalid_name`。

建档方式：WebUI 录音建档，或调用 `adr.models.voice_library.save_voice()`；也可通过 `POST /api/adr/v1/profiles/import` 导入 `.adrvoice` / `.adrmodel` 包。

## 7. 与 GPT-SoVITS 官方 api_v2 的差异

| 项 | 官方 api_v2 | ADR | 影响 |
|---|---|---|---|
| 忽略参数表（§3.1） | 生效 | 接受但忽略 | 客户端无感；批处理/步数类参数无效 |
| `streaming_mode=3` 定长块 | 定长切片 | **mode 2 别名，按句切块** | 消费方按块播放无差异；需要定长块请自行切分 |
| 语种校验 | 严格枚举 | 宽松（透传引擎） | 错语种在引擎层报错（400 tts failed） |
| v3 面 | 任务队列 + 双 WebSocket | `GET /api/v3/voices` + `WS /api/v3/tts/stream-input`，**无任务队列，逐句串行** | 需要任务队列的消费方请用 v2 轮询/流式；双工文本流可直接用 v3 |
| 权重切换 | 全局重载 | 全局预热，同路径幂等 | 更快；语义一致 |
| 端口 | 9880（GSV 官方）/ 9881（api_neko） | 9881 | N.E.K.O 默认配置直连 |

> N.E.K.O 的消费面是 api_v2（`tts.py`）与 v3（`stream-input`），不依赖官方 v3 的任务队列；上述差异不影响对接。

## 8. 安全与鉴权

### 8.1 默认行为（局域网信任环境，与 GSV 生态一致）

不设置 `ADR_TTS_API_KEY` 时**不鉴权**，CORS 全开 —— N.E.K.O 及一切 GSV 生态客户端零改造直连。

默认只监听 `127.0.0.1`。监听 `0.0.0.0` 且未设置 API Key 时服务拒绝启动；确需无鉴权监听必须显式设置 `ADR_ALLOW_UNAUTHENTICATED=1`。

### 8.2 API Key 鉴权（推荐公网/半信任环境启用）

PowerShell 示例：

```text
$env:ADR_TTS_API_KEY = "my-secret-key"          # 单 key
$env:ADR_TTS_API_KEY = "key-a,key-b"            # 多 key（发给不同消费方）
python -m adr.server
```

启用后所有端点要求凭据，三种携带方式等价：

| 方式 | 示例 |
|---|---|
| Authorization 头 | `Authorization: Bearer my-secret-key` |
| X-API-Key 头 | `X-API-Key: my-secret-key` |
| 查询参数（需显式开启） | `ADR_ALLOW_QUERY_API_KEY=1` 时可用 `/api/v2/tts?text=...&api_key=my-secret-key` |

- 查询参数默认关闭：它会随 Referer、浏览器历史与反代 access log 留存；仅当部署方显式设置 `ADR_ALLOW_QUERY_API_KEY=1` 时才接受。
- WebSocket 握手另有三条通道：`?token=<key>`（v3 协议固有）、`?api_key=<key>`（受上述开关约束）、`Sec-WebSocket-Protocol` 子协议首元素。
- key **精确匹配**（大小写敏感，恒定时间比较）；未通过 → `401 {"detail": "unauthorized", "message": "unauthorized", "code": "unauthorized"}`；WS 在握手前以 4401 关闭。
- 豁免路径：`GET /api/adr/v1/health`、`GET /api/adr/v1/readyz`（监控探活免凭据），以及控制台静态页与其 i18n/主题脚本。
- CORS 预检（OPTIONS）不要求凭据，浏览器前端可正常携带凭据跨域调用。

curl 示例：

```bash
curl -H "Authorization: Bearer my-secret-key" \
     -X POST http://127.0.0.1:9881/api/v2/tts \
     -H "Content-Type: application/json" \
     -d '{"text": "你好", "profile": "demo"}' --output out.wav
```

### 8.3 本地路径与上传边界

`ref_audio_path` / 权重切换端点接受服务器本地路径 —— 等同于把文件系统部分读权交给调用方，请勿对不可信方开放（公网部署建议：反向代理 + HTTPS + 限定 key 消费方）。

需要收窄可读范围时设置 `ADR_TTS_AUDIO_ROOTS`（逗号分隔的绝对目录），`ref_audio_path` 越界直接 400；未设置时保持 GSV 零改造兼容（接受任意本机绝对路径）。服务以 API Key 启动且未设该变量时，启动日志会打印提示。

边界：

- **v2 `ref_audio_path` 有意保持本地绝对路径**：这是 N.E.K.O 等既有客户端的配置契约（零改造红线），仅保留“存在时必须是普通文件 + 大小上限”校验。
- **控制台训练/建档收白名单**：`POST /api/adr/v1/train/start`、`POST /api/adr/v1/profiles/create` 的 `audio_path` 必须位于 `output/uploads/` 内且是普通文件，否则统一返回 `400 音频不存在或不可用: 请先通过 /api/adr/v1/train/upload 上传 ...`。越界 / 不存在 / 非普通文件共用同一文案，不构成磁盘路径存在性探针（控制台页面本身先上传再调用，不受影响）。
- ffmpeg 转码子进程带超时（`ADR_FFMPEG_TIMEOUT_SEC`，默认 120 秒），超时强杀并返回可读错误，不会永久占用线程池线程。

## 9. 缓存与失效

音频缓存键由 `adr/server/tts_cache.py` 的 `CACHE_VERSION` 参与构造，落盘文件名也带该前缀；读到其他版本的文件一律丢弃。因此：

1. **任何会改变音频字节的编码参数变更都必须 bump `CACHE_VERSION`** —— 包括采样率/位深、wav 头写法、mp3/ogg/aac 编码器参数、流式分片拼接方式。
2. 仅改文案、错误消息、日志格式等不影响音频字节的变更 **不要** bump，否则会无谓清空用户缓存。
3. bump 后的旧缓存文件在下次扫描时被丢弃，不会继续命中；已有单测兜底该行为。
4. 权重切换成功会主动清空 TTS 缓存，避免同一路径文件被覆盖后继续返回旧人声（见 §3.5）。
5. `CACHE_VERSION` 是内部实现细节，不属于 HTTP 契约，不需要同步给调用方。
