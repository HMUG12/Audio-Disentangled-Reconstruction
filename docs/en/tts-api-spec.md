# ADR TTS Service Integration Spec

> For N.E.K.O and any consumer that needs a TTS service.
> Protocol blueprint: GPT-SoVITS api_v2 (the surface validated by api_neko).
> Version: **1.3.2-Preview** (preview channel; features and interfaces may still change). Container image and installer tags match this version.

ADR training artifacts (fine-tuned weights + voice profiles) are exposed over HTTP.
To maximize compatibility, two protocol surfaces are provided:

| Surface | Prefix | Use case |
|---|---|---|
| **GSV api_v2 compatible layer** | `/api/v2` | N.E.K.O / GPT-SoVITS ecosystem clients — **zero changes required** |
| **ADR native API** | `/api/adr/v1` | New integrations; voice profiles are first-class, no audio paths to manage |

## 1. Quick start

```powershell
# From the repository root
python -m adr.server             # default 127.0.0.1:9881 (local only, same port as GSV api_v2)
python -m adr.server -p 9880     # custom port
python -m adr.server --addr 0.0.0.0   # LAN access (requires ADR_TTS_API_KEY)
```

| Environment variable | Description |
|---|---|
| `ADR_TTS_DEFAULT_PROFILE` | Default voice profile used when a request omits `ref_audio_path` / `profile` |
| `ADR_TTS_API_KEY` | API key(s), comma separated; **unset means no auth** (default, keeps N.E.K.O zero-change) |

The first request loads the engine (~10 s cold start); afterwards it stays resident.
Weights can be hot-swapped per request. Inference is serialized by an engine lock and
concurrent requests queue up — same deployment behavior as GSV api_v2.

## 2. GSV api_v2 compatible layer

### 2.1 `POST /api/v2/tts` (GET query parameters also accepted)

JSON body; field names and meanings match GPT-SoVITS api_v2.

**Required (one of):**

| Field | Type | Description |
|---|---|---|
| `ref_audio_path` | str | Absolute path to reference audio (3–10 s clean speech) |
| `profile` | str | **ADR extension**: voice profile name (see §5); resolves reference audio and weights |
| `text` | str | Text to synthesize (always required) |

**Supported (passed through to the engine):**

| Field | Default | Description |
|---|---|---|
| `prompt_text` | `""` | Text spoken in the reference audio |
| `text_lang` / `prompt_lang` | `zh` | Language (lower-cased automatically) |
| `media_type` | `wav` | `wav` / `raw` / `ogg` / `aac` (ogg/aac require ffmpeg) |
| `streaming_mode` | `false` | `0/1/2/3` or bool, see §2.2 |
| `text_split_method` | `cut5` | Sentence splitting (cut0/cut1/cut2/cut3/cut5…) |
| `speed_factor` | `1.0` | Speed (non-streaming only) |
| `seed` | `-1` | Random seed; forwarded to the first segment in streaming mode |
| `top_k` / `top_p` / `temperature` | `15/1.0/1.0` | Sampling (non-streaming only) |
| `t2s_weights` / `vits_weights` | null | **ADR extension**: per-request weight hot-swap |

**Accepted but ignored (not supported by the ADR engine, kept for compatibility):**

`aux_ref_audio_paths`, `batch_size`, `batch_threshold`, `split_bucket`,
`fragment_interval`, `parallel_infer`, `repetition_penalty`, `sample_steps`,
`super_sampling`, `overlap_length`, `min_chunk_length`

### 2.2 `streaming_mode` semantics (aligned with api_neko)

| Value | Behavior |
|---|---|
| `0` / `false` | Non-streaming, returns the complete audio |
| `1` / `true` | Segmented stream: returns one chunk per sentence (native ADR streaming mode) |
| `2` | True streaming (identical to 1 in ADR) |
| `3` | **Alias of mode 2** — upstream means "true streaming + fixed-size chunks"; ADR does not implement fixed-size chunking and splits by sentence like mode 2 |
| Other | `400 {"message": "the value of streaming_mode must be ..."}` |

Note: JSON `true` is `True == 1` in Python and naturally lands on branch 1 — same as
the official GSV api_v2 behavior.

### 2.3 Streaming byte format (client concatenation contract)

```
Chunk 1:   44-byte WAV header (mono / 16-bit / server sample rate)
Chunk 2+:  raw s16le little-endian PCM (no container)
```

Write the chunks sequentially into the same wav file (or feed them straight to a player).

Python example:

```python
import requests

r = requests.post("http://127.0.0.1:9881/api/v2/tts", json={
    "text": "This is a streaming test",
    "profile": "my_voice",          # or ref_audio_path
    "streaming_mode": 1, "media_type": "wav",
}, stream=True)

with open("out.wav", "wb") as f:
    for chunk in r.iter_content(chunk_size=4096):
        f.write(chunk)              # header + raw PCM in order is a valid wav
```

> **Streaming limitation for non-wav formats**: the "header + raw chunks" contract
> only holds for `media_type=wav`. For `ogg` / `aac` / `raw`, each chunk is encoded
> as a complete container; concatenating them does not produce one valid stream.
> Use `wav` when playing or saving as you receive, and transcode on the client.

### 2.4 Error format

Error responses always carry `message` and `code`; `detail` is preserved for
HTTPException and 422 cases (additive only):

| Status | Scenario | Example |
|---|---|---|
| 400 | Invalid parameters / request data | `{"message": "text is required", "code": "invalid_params"}` |
| 400 | Media type not in the allow-list | `{"message": "unsupported media_type: ...", "code": "invalid_params"}` |
| 401 | Missing or wrong API key | `{"detail": "unauthorized", "message": "unauthorized", "code": "unauthorized"}` |
| 404 | Voice profile not found | `{"message": "profile not found: xxx", "code": "profile_not_found"}` |
| 413 | Text / body too large | `{"message": "text too long: ...", "code": "payload_too_large"}` |
| 422 | Body validation failed | `{"detail": [...], "message": "text: Field required", "code": "validation_error"}` |
| 500 | Internal server error | `{"message": "tts failed", "Exception": "...", "code": "internal_error"}` |
| 503 | Missing dependency / device / model unavailable | `{"message": "tts failed", "Exception": "...", "code": "dependency_missing"}` |
| 503 | Synthesis queue full | `{"message": "busy: synthesis queue full", "code": "busy"}` |
| 503 | Engine still warming up | `{"message": "synthesis engine is warming up, please retry", "code": "engine_loading", "stage": "..."}`, with `Retry-After: 5` |

`Exception` appears only when v2 synthesis fails (GSV wire compatibility, kept verbatim).
Clients should decide retries by `code` — 500/503 are server-side issues; do not retry
them as if they were 400 parameter errors.

The OpenAI-compatible `/v1` layer rewrites errors as
`{"error": {"message": "...", "type": "<type>", "code": "<code>"}}`, where `type` maps
from status: 400/422 → `invalid_request_error`, 401/403 → `authentication_error`,
404 → `not_found_error`, 429 → `rate_limit_error`, 5xx → `server_error`; `code` passes
through the v2 code (e.g. `engine_loading`, `busy`) and 503 warmup responses keep the
`Retry-After` header.

### 2.5 Weight switching endpoints (global semantics)

```
GET  /api/v2/set_gpt_weights?weights_path=GPT_weights_v2/demo-e8.ckpt
GET  /api/v2/set_sovits_weights?weights_path=SoVITS_weights_v2/demo-e8.pth
POST /api/v2/set_gpt_weights?weights_path=GPT_weights_v2/demo-e8.ckpt
POST /api/v2/set_sovits_weights?weights_path=SoVITS_weights_v2/demo-e8.pth
```

Success returns `200 {"message": "success"}`. A missing path or a failed safety check
returns `400 {"message": "change gpt weight failed", ...}`; internal failures during
loading (dependencies / device / corrupted weights) are split into 500/503 per §2.4.

Idempotency and caching: the idempotency key is `(absolute path, mtime_ns, size)` — if
the file at the same path is overwritten (voice pack import / training artifact
replacement) the safety check runs again and the model reloads. A successful swap also
clears the TTS cache, so stale voices are never returned.

Browser protection: these side-effecting endpoints reject cross-site browser requests by
default — a request with `Sec-Fetch-Site: cross-site` and an Origin outside the
allow-list (`tauri://localhost`, `http://tauri.localhost`, local localhost pages,
`ADR_CORS_ORIGINS`) gets `403`. Origin-less cross-site GETs (`<img>`, top-level
navigation, no-cors fetch) are rejected as well. Backend clients without `Sec-Fetch-*`
headers (N.E.K.O / curl / SDKs) are unaffected; when `ADR_TTS_API_KEY` is configured,
authentication takes precedence and this protection stands down.

### 2.6 Cache version and invalidation

The audio cache key includes `CACHE_VERSION` from `adr/server/tts_cache.py`, and the
on-disk file name carries the same prefix; files from other versions are discarded.

1. **Any encoding change that alters audio bytes must bump `CACHE_VERSION`** — sample
   rate / bit depth, wav header layout, mp3/ogg/aac encoder parameters, streaming chunk
   concatenation.
2. Text-only changes (messages, logs) must **not** bump it, otherwise user caches are
   cleared for no reason.
3. Old cache files are cleaned up on the next scan and never hit. A unit test
   (`test_m3_contract.py::test_cache_version_bump_invalidates_old_key`) guards this.
4. `CACHE_VERSION` is an internal detail, not part of the HTTP contract.

## 3. N.E.K.O integration steps

1. Start this service (the default port is the GSV standard 9881);
2. In N.E.K.O choose GPT-SoVITS (api_v2) as the TTS backend and use
   `http://127.0.0.1:9881` — **no changes required**;
3. Reference audio, two options:
   - Legacy: point `ref_audio_path` at `data/voices/<name>/ref.wav`;
   - Recommended: send `"profile": "<name>"` (no audio path needed);
4. Weight switching: when N.E.K.O calls `set_gpt_weights` / `set_sovits_weights`, ADR
   pre-warms the corresponding weights (equivalent to official GSV behavior).

Example request (as N.E.K.O would send it):

```json
POST /api/v2/tts
{
  "text": "Hello world",
  "text_lang": "zh",
  "ref_audio_path": "data/voices/demo/ref.wav",
  "prompt_text": "Text of the reference audio",
  "prompt_lang": "zh",
  "media_type": "wav",
  "streaming_mode": 1
}
```

## 4. ADR native API (`/api/adr/v1`)

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service / engine / current weight status |
| `/profiles` | GET | Profile list (name / absolute ref_audio path / prompt / style / weights / created_at; locked distribution profiles also carry `locked` / `model_kind` / `author` / `license_notice`) |
| `/profiles/{name}/ref` | GET | Download a profile's reference audio (audio/wav) |
| `/profiles/{name}/history` | GET | Weight version history |
| `/profiles/{name}/rollback` | POST | Roll back to the previous weights (rejected for locked profiles) |
| `/profiles/{name}/export` | GET | Export a package: `kind=source` (default, `.adrvoice` trainable source) or `kind=distribution` (`.adrmodel`: encrypted weights + signature + author, `author` required); locked profiles are rejected; guarded by "password required to export" |
| `/profiles/import` | POST | Import `.adrvoice` / `.adrmodel` / `.zip`; a `.adrmodel` is verified, decrypted and stored as a locked profile |
| `/tts` | POST+GET | Synthesize by profile name |
| `/system/stats` | GET | Console overview: GPU / memory / disk / engine / training status |
| `/call` | GET | Playground page (dual-endpoint parameter testing + code snippet generation) |

`/system/stats` engine states: `engine_loading` (background pre-warm) /
`engine_ready` (weights ready to synthesize) / `engine_stage` pre-warm sub-stage
`queued → importing → loading → kernel → ready`, `failed` on error.
Consumers should use `/health` for liveness; use `engine_stage` when you need to
distinguish "service alive but engine not ready". Training status also carries `cpu_train`
(whether this run uses CPU), `progress` and `eta_sec` (remaining seconds estimated from
weight-checkpoint intervals); `/models/download/status` carries `speed_mbps`, `eta_sec`,
`downloaded_mb` and `total_mb`.

`/train/start` device gate: when no usable NVIDIA GPU is detected, CPU training only runs
if the setting `train.allow_cpu=true` (ticked as **Allow CPU training** on the training page
or in Settings → Training & Downloads); otherwise the request returns `400` with a prompt to
opt in first.

Native synthesis request:

```json
POST /api/adr/v1/tts
{
  "text": "Hello world",
  "profile": "demo",
  "prompt_text": null,        // optional, overrides the profile default
  "speed_factor": 1.0,
  "seed": -1,
  "media_type": "wav",
  "streaming_mode": false,    // true → segmented stream (§2.3 byte format)
  "t2s_weights": null,        // optional per-request hot-swap
  "vits_weights": null,
  "top_k": 15,
  "top_p": 1.0,
  "temperature": 1.0,
  "text_split_method": "cut1" // cut0 none / cut1 four sentences / cut3 per sentence / cut5 per punctuation
}
```

`streaming_mode: true` maps to v2 branch 1 (segmented stream). The native API shares the
`media_type` allow-list and error format with §2.

curl examples:

```bash
curl http://127.0.0.1:9881/api/adr/v1/profiles
curl -OJ http://127.0.0.1:9881/api/adr/v1/profiles/demo/ref
curl -X POST http://127.0.0.1:9881/api/adr/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "hello", "profile": "demo"}' --output out.wav
```

## 5. Voice profiles

Profile directory: `data/voices/<name>/`

```
ref.wav    reference audio (3–10 s clean speech)
meta.json  {"prompt_text", "t2s_weights", "vits_weights",
            "rvc_weights", "rvc_index", "style", "created_at"}
```

When a request carries `profile`: reference audio comes from `ref.wav`; `prompt_text`
and fine-tuned weights (`t2s_weights` / `vits_weights`, may point at ADR artifacts) are
filled in automatically — explicit request fields win over profile values. A missing
profile returns `404` with `{"message": "profile not found: xxx", "code": "profile_not_found"}`.

Create profiles by recording in the WebUI, or with
`adr.models.voice_library.save_voice()`.

## 6. Differences from official GPT-SoVITS api_v2 (honest list)

| Item | Official api_v2 | ADR | Impact |
|---|---|---|---|
| Ignored parameter list (§2.1) | Honored | Accepted but ignored | Transparent to clients; batching / step parameters have no effect |
| `streaming_mode=3` fixed chunks | Fixed-size slices | **Alias of mode 2, splits by sentence** | Playback per chunk is identical; split fixed chunks yourself if needed |
| Language validation | Strict enum | Lenient (pass-through) | A wrong language fails in the engine (400 tts failed) |
| v3 task queue + dual WebSocket (`/tts/stream*`) | Available (api_neko v3) | **Not implemented** | Consumers needing queues/bidirectional streams should use api_v2 polling/streaming |
| Weight switching | Global reload | Global pre-warm, idempotent per path | Faster; same semantics |
| Port | 9880 (official GSV) / 9881 (api_neko) | 9881 | N.E.K.O defaults connect directly |

> N.E.K.O consumes api_v2 (`tts.py`) and does not rely on the v3 queue/WS — the gaps
> above do not affect integration.

## 7. Security and authentication

### 7.1 Default behavior (trusted LAN, same as the GSV ecosystem)

With `ADR_TTS_API_KEY` unset there is **no authentication** and CORS is fully open —
N.E.K.O and all GSV ecosystem clients connect with zero changes.

### 7.2 API key authentication (recommended for public / semi-trusted networks)

```powershell
$env:ADR_TTS_API_KEY = "my-secret-key"          # single key
$env:ADR_TTS_API_KEY = "key-a,key-b"            # multiple keys (one per consumer)
python -m adr.server
```

Once enabled, all endpoints require credentials; three equivalent ways to send them:

| Method | Example |
|---|---|
| Authorization header | `Authorization: Bearer my-secret-key` |
| X-API-Key header | `X-API-Key: my-secret-key` |
| Query parameter (must be enabled) | `/api/v2/tts?text=...&api_key=my-secret-key` when `ADR_ALLOW_QUERY_API_KEY=1` |

- Query parameters are off by default: they leak into Referer, browser history and
  reverse-proxy access logs; only accepted when the deployer sets
  `ADR_ALLOW_QUERY_API_KEY=1` (the WS `?token=` is part of the v3 handshake and is not
  affected by this switch)
- Keys are matched exactly (case sensitive); failures return `401 {"message": "unauthorized"}`
- Exempt paths: `GET /api/adr/v1/health` and `GET /api/adr/v1/readyz` (monitoring probes), plus console static pages and their i18n/theme scripts
- CORS preflight (OPTIONS) does not require credentials, so browser frontends can call
  cross-origin with credentials

curl example:

```bash
curl -H "Authorization: Bearer my-secret-key" \
     -X POST http://127.0.0.1:9881/api/v2/tts \
     -H "Content-Type: application/json" \
     -d '{"text": "hello", "profile": "demo"}' --output out.wav
```

### 7.3 Other notes

`ref_audio_path` and the weight-switching endpoints accept server-local paths — this
grants callers partial read access to the filesystem, so never expose them to untrusted
parties (for public deployments: reverse proxy + HTTPS + limit which consumers hold keys).

To narrow the readable range set `ADR_TTS_AUDIO_ROOTS` (comma-separated absolute
directories); a `ref_audio_path` outside those roots returns 400. When unset, the GSV
zero-change behavior is preserved (any local absolute path is accepted). If the service
starts with an API key but without this variable, a hint is printed in the startup log.

Boundaries:

- **v2 `ref_audio_path` intentionally stays a local absolute path**: this is the
  configuration contract of existing clients such as N.E.K.O (zero-change red line).
  Only "must be a regular file when present" and a size cap are validated.
- **Console training / profile creation is allow-listed**: the `audio_path` of
  `POST /api/adr/v1/train/start` and `POST /api/adr/v1/profiles/create` must live under
  `output/uploads/` and be a regular file; otherwise the service returns
  `400 音频不存在或不可用: 请先通过 /api/adr/v1/train/upload 上传 ...`.
  Out-of-range / missing / non-regular files share the same message, so the endpoint
  cannot be used as a path-existence probe (the console uploads first, so it is
  unaffected).
- ffmpeg transcoding subprocesses have a timeout (`ADR_FFMPEG_TIMEOUT_SEC`, default
  120 s); on timeout they are killed with a readable error instead of occupying a
  thread-pool thread forever.
