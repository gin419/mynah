<div align="center">

# 🐦 Mynah

**Local, privacy-first voice backend for Apple Silicon.**
Accurate Chinese / English **code-switching** dictation & meeting transcription — 100% on-device.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11--3.13-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon-black.svg?logo=apple)](https://support.apple.com/en-us/116943)
[![Engine](https://img.shields.io/badge/ASR-Qwen3--ASR%20(MLX)-ff6a00.svg)](https://github.com/moona3k/mlx-qwen3-asr)
[![Privacy](https://img.shields.io/badge/cloud-none-brightgreen.svg)](#privacy)

</div>

---

Mynah runs two [Qwen3-ASR](https://github.com/moona3k/mlx-qwen3-asr) (MLX) speech-to-text engines
side by side — a snappy **0.6B for dictation** and an accurate **1.7B for meetings** — behind
OpenAI-compatible HTTP endpoints. Point **VoiceInk** (system-wide dictation) and **MacWhisper**
(meeting transcription) at those endpoints and you get one shared, high-accuracy local ASR service,
plus a swappable **cleanup LLM** and a **diarizing meeting endpoint** that inlines speaker labels.

Built specifically for **Chinese ⇄ English code-switching**, where Whisper large-v3-turbo struggles.

> **Companion app.** Mynah also has its own native macOS client, **Mynah.app** (SwiftUI, closed
> source), which drives this backend directly for dictation and meeting transcription. This
> repository is the open-source backend; it works on its own with any OpenAI-compatible client.

> **Why "Mynah"?** The mynah bird mimics human speech across many languages — a fitting name for a
> local, multilingual voice tool. The name lives in a single constant (`src/mynah/__init__.py`,
> `PROJECT`), so it's trivial to rename.

## Table of contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Install](#install)
- [Quick start](#quick-start)
- [Wiring up VoiceInk & MacWhisper](#wiring-up-voiceink--macwhisper)
- [Meeting transcription with speakers](#meeting-transcription-with-speakers)
- [Cleanup LLM](#cleanup-llm-optional)
- [Command reference](#command-reference)
- [Configuration](#configuration)
- [Resource footprint & lifecycle](#resource-footprint--lifecycle)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Highlights

- 🎯 **Best-in-class local Chinese / code-switching accuracy** — Qwen3-ASR (~1.48% CER on AISHELL-1 vs Whisper large-v3's ~5%), trained on 40k+ English keywords + 22 Chinese dialects.
- ⚡ **Two models, no compromise** — 0.6B keeps dictation instant (RTF ≈ 0.08); 1.7B makes meetings accurate.
- 🔌 **One backend, shared by everything** — VoiceInk + MacWhisper talk to the same local service via the OpenAI `/v1/audio/transcriptions` API.
- 🗣 **Speaker diarization** — a meeting endpoint that runs Qwen3-ASR + [pyannote](https://huggingface.co/pyannote/speaker-diarization-community-1) and inlines `〔发言人N〕` labels into the transcript.
- 🔥 **Warm on boot** — a tiny warmup clip primes the dictation engine so your first word isn't slow.
- 🧩 **Swappable pieces** — ASR engine, models, and the cleanup LLM are all pluggable via config.
- 🛡 **Resilient** — a supervisor with crash-restart, orphan reaping, and self-heal, managed by launchd (auto-start at login).
- 🔒 **Fully local** — no cloud, no audio leaving your Mac. <a name="privacy"></a>

## Architecture

```
                         ┌──────────────────────────────────────────────┐
  🎙 audio / 语音         │  DICTATION ENGINE  ·  Qwen3-ASR-0.6B          │
  push-to-talk           │  127.0.0.1:8765  (fast, low-latency)          │
        │  ┌───────────▶ │  OpenAI /v1/audio/transcriptions             │
   VoiceInk               └──────────────────────────────────────────────┘
                         ┌──────────────────────────────────────────────┐
  MacWhisper ─────────▶  │  RELAY :8766  ──►  DIARIZE ENGINE :18766      │
  (meetings)             │  Qwen3-ASR-1.7B + pyannote  →  〔发言人N〕      │
                         └──────────────────────────────────────────────┘
        │
        ▼  transcript
   ┌──────────────────────────────────────────────┐
   │  CLEANUP LLM (optional)  ·  LM Studio :1234    │  strip filler · fix typos · summarize
   └──────────────────────────────────────────────┘

  supervisor (launchd ai.mynah.supervisor) — spawns/health-checks/restarts all of the above
```

## Requirements

- **Apple Silicon** Mac (M1/M2/M3/M4) — MLX is Metal-only.
- **Python 3.11–3.13** (NOT 3.14 yet — MLX/pyannote wheels lag). [`uv`](https://github.com/astral-sh/uv) handles this for you.
- **ffmpeg** for non-WAV audio (`brew install ffmpeg`).
- Front-ends (optional but recommended): [VoiceInk](https://tryvoiceink.com), [MacWhisper](https://goodsnooze.gumroad.com/l/macwhisper), [LM Studio](https://lmstudio.ai).

## Install

```bash
# isolated, pinned to 3.12 — sidesteps a too-new system python
uv tool install --python 3.12 ~/Repo/mynah        # or from a clone / git URL

mynah init                    # writes ~/.mynah/config.toml + a fresh API key
mynah models download         # 0.6B (~1.9GB) + 1.7B (~4.7GB)
mynah doctor                  # preflight checks
mynah install-launchd         # auto-start at login (optional)
mynah up && mynah status
```

<details>
<summary>From source (development)</summary>

```bash
git clone https://github.com/gin419/mynah.git ~/Repo/mynah
cd ~/Repo/mynah
uv venv --python 3.12 .venv
uv pip install -e .
ln -sf "$PWD/.venv/bin/mynah" ~/.local/bin/mynah   # global command
```
</details>

`mynah status` prints the exact endpoints + API key to paste into your apps.

## Wiring up VoiceInk & MacWhisper

Both apps point at the **same API key** (from `mynah status`). Model Name can be anything — the server uses the model it loaded.

| App | Field | Value |
|---|---|---|
| **VoiceInk** (dictation) | API Endpoint (**full path**) | `http://127.0.0.1:8765/v1/audio/transcriptions` |
| | Model Name | `Qwen/Qwen3-ASR-0.6B` · tick **Multilingual** |
| **MacWhisper** (meetings) | Base URL (**root only**) | `http://127.0.0.1:8766` |
| | Model Name | `Qwen/Qwen3-ASR-1.7B` |
| both | API Key | the key from `mynah status` |

> ⚠️ **URL gotcha:** VoiceInk wants the **full path**; MacWhisper wants the **root** (it appends `/v1/audio/transcriptions`). Mixing them up gives 404s.

## Meeting transcription with speakers

Two ways to get speaker attribution:

**A. Via MacWhisper (the `:8766` endpoint is already diarizing).** Transcribe a meeting and the text
comes back with inline `〔发言人1〕 / 〔发言人2〕 …` labels at each speaker turn. Best for short/medium meetings.

**B. Via the CLI (best for long files — no client timeout):**

```bash
mynah transcribe meeting.m4a --diarize -f srt -o out/     # SPEAKER-labeled output
mynah transcribe meeting.m4a --diarize --clean            # + cleanup LLM
```

Diarization needs the gated [`pyannote/speaker-diarization-community-1`](https://hf.co/pyannote/speaker-diarization-community-1)
model — accept its terms once (you're logged into HF), then:

```bash
uv pip install "mlx-qwen3-asr[diarize]"     # pyannote.audio + torch
mynah models download --role diarize
```

> **Tradeoffs of diarization:** it's ~0.2× realtime on Apple Silicon (pyannote runs on the GPU; a 66-min
> meeting ≈ ~13 min in one request, which may time out in MacWhisper — use the CLI for long files), and the labels are **text** (not MacWhisper's native
> colored People chips, which only work with its local models). The plain path gives cleaner text; the
> diarize path tells you who spoke.

## Cleanup LLM (optional)

`[cleanup]` in `config.toml` points at any OpenAI-compatible chat endpoint:

- `backend = "lmstudio"` → LM Studio on `:1234` (default)
- `backend = "mlxlm"` → a headless `mlx_lm.server`
- `backend = "none"` → disabled

```bash
mynah clean transcript.txt              # remove filler / fix typos
mynah transcribe meeting.m4a --summary  # produce minutes
```

## Command reference

```
mynah init | up | down | restart | status | logs
mynah models list | download [id | --role R | --all] | remove <id> [--force]
mynah transcribe <file> [--role --context --diarize -f --clean --summary -o]
mynah clean <file|-> [--summary -o]
mynah doctor | install-launchd | uninstall-launchd | rotate-key
```

| Command | What it does |
|---|---|
| `mynah up` / `down` / `restart` | Start / stop / cycle the service |
| `mynah status` | Instances, health, API key, app endpoints |
| `mynah logs [--role dictation|meeting|supervisor] [-f]` | Tail logs |
| `mynah models list / download / status` | Model registry + cache |
| `mynah models remove <id>` | Delete ONE model's weights from the HF cache. Refuses while an enabled instance references it, or while its engine is still running (`--force` overrides). Disabling an instance stops a process — only this frees disk. |
| `mynah transcribe … --diarize` | One-shot CLI transcription (+ speakers / cleanup) |
| `mynah doctor` | Preflight: arch, python, ffmpeg, ports, models, cleanup, disk |
| `mynah rotate-key` | New API key (update your apps after) |

## Configuration

A single TOML file at `~/.mynah/config.toml` (chmod 600 — it holds your API key). Highlights:

```toml
[server]
host = "127.0.0.1"          # loopback only
api_key = "sk-mynah-…"      # paste into VoiceInk / MacWhisper

[[instances]]               # fast dictation
role = "dictation"; model = "qwen3-asr-0.6b"; port = 8765; warmup = true

[[instances]]               # accurate, diarizing meetings
role = "meeting"; model = "qwen3-asr-1.7b"; port = 8766
relay = true                # front with a TCP relay (fixes MacWhisper/CFNetwork)
diarize = true              # Qwen3-ASR + pyannote, inline 〔发言人N〕 labels

[cleanup]
backend = "lmstudio"        # lmstudio | mlxlm | none
endpoint = "http://127.0.0.1:1234/v1"

[diarization]
enabled = false             # for the CLI path; token falls back to your HF login
```

Set `enabled = false` on an instance and `mynah restart` to disable just that engine.

## Resource footprint & lifecycle

**Idle footprint** (measured): ~**2.1 GB RAM** total (supervisor 73 MB · dictation 0.6B 509 MB ·
meeting 1.7B+pyannote ~1.5 GB · relay 25 MB), and **≈0% CPU when idle** — it only uses the GPU/CPU
while actually transcribing.

**Full control** — start, stop, and disable freely:

```bash
mynah down                  # stop everything, free the RAM
mynah up                    # start again (seconds)
mynah uninstall-launchd     # stop auto-starting at login
mynah install-launchd       # re-enable auto-start
```

## How it works

A few deliberate design decisions (see [`DECISIONS.md`](DECISIONS.md) for the full log):

- **Pinned to Python 3.12 via `uv`** — the system python (3.14) has no MLX/pyannote wheels.
- **Main-thread warmup shim** (`_engine_serve.py`) — MLX binds GPU streams per-thread and the upstream
  server runs inference on a worker thread, so the first request would 500 (`no Stream(gpu,1)`); we warm
  the model on the main thread at startup first.
- **Built-in TCP relay** (`relay.py`) — MacWhisper (CFNetwork) hangs POSTing directly to uvicorn on
  loopback; a byte-for-byte passthrough relay reliably fixes it. The engine hides on `port+10000`.
- **Diarizing endpoint** (`diarize_serve.py`) — runs `Session.transcribe(diarize=True)` and embeds speaker
  labels into the segment text (MacWhisper rebuilds from `segments[]`).
- **Supervisor** — one launchd agent runs a Python supervisor that spawns both engines, health-checks
  them, force-restarts wedged ones, and reaps orphaned processes after a crash.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `mynah doctor` fails on Python | Reinstall with `uv tool install --python 3.12` — never system 3.14 |
| 401 Unauthorized | App's API key ≠ `mynah status` key |
| VoiceInk/MacWhisper 404 | VoiceInk needs the **full** `/v1/audio/transcriptions` path; MacWhisper needs the **root** URL |
| MacWhisper "request timed out" | Ensure the meeting instance has `relay = true` (built-in); very long diarized files may exceed MacWhisper's timeout → use `mynah transcribe --diarize` |
| mp3/m4a errors | `brew install ffmpeg` |
| diarization "gated model" | Accept terms at hf.co/pyannote/speaker-diarization-community-1 + `uv pip install "mlx-qwen3-asr[diarize]"` |
| Cleanup unreachable | Start LM Studio's server + load a model, or set `[cleanup].backend = "none"` |

## Roadmap

- [ ] **Standalone dictation app** — global hotkey → mic capture → insert-at-cursor, so no VoiceInk dependency (Qwen3-ASR is Apache-2.0, so this can be a real product)
- [ ] **Cross-platform** (Windows + Intel Mac) via a pluggable non-MLX backend (whisper.cpp / ONNX / CUDA) — MLX is Apple-Silicon-only; needs a difficulty assessment first
- [ ] On-demand / idle-unload mode for the heavy meeting engine
- [ ] Readable speaker-labelled TXT/Markdown output for the CLI diarize path
- [ ] Optional separate fast (non-diarizing) meeting endpoint
- [ ] Homebrew formula / one-line installer

## Acknowledgements

- [`mlx-qwen3-asr`](https://github.com/moona3k/mlx-qwen3-asr) — the MLX Qwen3-ASR engine Mynah wraps.
- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) by Alibaba — the model.
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) — speaker diarization.
- [MLX](https://github.com/ml-explore/mlx) — Apple's array framework.

## License

[Apache-2.0](LICENSE). Wraps `mlx-qwen3-asr` (Apache-2.0).
