# Connecting N.E.K.O

N.E.K.O calls ADR through the **GSV api_v2 (GPT-SoVITS compatible)** or **OpenAI-compatible** API. When ADR runs on the same machine, the address is `http://127.0.0.1:<port>` with port **9881** by default. Audio never leaves the machine.

## 1. Prepare ADR first

1. Start ADR Studio and note the listening port shown in the startup banner (default `9881`; if 9881 is taken, ADR picks another port — trust the banner).
2. Make sure at least one voice profile exists: create one in the Easy console, or bind a finished training run in the Pro console. An ADR instance without profiles shows an empty voice list in N.E.K.O.
3. Same machine only: no API key is needed; keep the defaults.
4. Access from another device on the LAN: set `ADR_TTS_API_KEY` **and** listen on `0.0.0.0`; otherwise anyone on the network can call the service unauthenticated.

## 2. Configure N.E.K.O

1. Open N.E.K.O **Settings**.

   ![Open settings](../assets/neko/step1.png)

2. Click **API keys**.

   ![API keys](../assets/neko/step2.png)

3. Scroll down in the dialog and find **Custom API settings**.

   ![Custom API settings](../assets/neko/step3.png)

4. Enable custom API settings and turn on the **TTS model**.

   ![Enable the TTS model](../assets/neko/step4.png)

5. Choose **GPT-SoVITS** as the provider and enter the address and port from the ADR startup banner (default `http://127.0.0.1:9881`).

   ![Provider and port](../assets/neko/step5.png)

6. Save, refresh on the ADR side, wait until ADR is ready and the voice list appears, then pick the matching voice in N.E.K.O and save again.

   ![Pick a voice](../assets/neko/step6.png)

## 3. Field mapping

| N.E.K.O field | What to enter | Notes |
| --- | --- | --- |
| Provider | GPT-SoVITS (or OpenAI-compatible) | Both work: GSV uses `/api/v2`, OpenAI uses `/v1` |
| Address | `http://127.0.0.1:9881` | Use the port from the ADR startup banner |
| API Key | Leave empty when `ADR_TTS_API_KEY` is unset | If set in ADR, the same value is required here |
| Voice / model | Your ADR voice profile name | The profile name is the model ID; it appears after you create or train one |
| Language | The language actually spoken in the profile | Matching the profile language gives the best result |

## 4. Common problems

| Symptom | Fix |
| --- | --- |
| Empty voice list | Check ADR is running and ready, at least one profile exists, and the address matches the banner |
| Still the built-in voice | Disable TTS in N.E.K.O, re-enable it, then select the profile again and save |
| No sound | Synthesize once in the ADR Easy console to confirm the engine works, then see [Troubleshooting](troubleshooting.md) section 4 |
| HTTP 401 | ADR has `ADR_TTS_API_KEY` set and N.E.K.O sent no key or a wrong one |
| Very slow first request | Cold start loads the model; tens of seconds the first time is normal, later requests stream in seconds |
| Other devices cannot connect | Listen on `0.0.0.0`, allow the port through the firewall, and set `ADR_TTS_API_KEY` |

For per-field details, streaming format and error codes, see the [TTS API Spec](tts-api-spec.md). The Call console can copy ready-to-use cURL commands and a configuration table.
