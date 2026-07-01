# Mynah 🐦

**Local, privacy-first voice backend for Apple Silicon.**

Mynah runs two [Qwen3-ASR](https://github.com/moona3k/mlx-qwen3-asr) (MLX) speech-to-text
engines side by side — a snappy **0.6B for dictation** and an accurate **1.7B for meetings** —
behind OpenAI-compatible HTTP endpoints. Point **VoiceInk** (system-wide dictation) and
**MacWhisper** (meeting transcription) at those endpoints, add a swappable **cleanup LLM**
(LM Studio by default) to tidy transcripts, and get diarized meeting transcription via the CLI.
Everything runs on-device — no cloud, no audio leaving your Mac.

Built for excellent **Chinese / English code-switching** accuracy, which is where
Whisper large-v3-turbo struggles.

---

## Why

- **One backend, shared by everything.** VoiceInk + MacWhisper both talk to the same local ASR service.
- **Two models, no compromise.** 0.6B keeps dictation instant (RTF ≈ 0.08); 1.7B makes meetings accurate.
- **Warm on boot.** A tiny warmup clip is sent to the dictation engine at startup so your first word isn't slow.
- **Swappable pieces.** ASR engine, cleanup LLM, and models are all pluggable via config.
- **Yours to distribute.** A clean, installable Python package with a model registry + downloader.

## Requirements

- Apple Silicon Mac (M1/M2/M3/M4) — MLX is Metal-only.
- Python **3.11–3.13** (NOT 3.14 yet — MLX/pyannote wheels lag). `uv` handles this for you.
- `ffmpeg` for non-WAV audio (`brew install ffmpeg`).

## Install

```bash
# isolated, pinned to 3.12 — sidesteps a too-new system python
uv tool install --python 3.12 ~/Repo/mynah        # or: pipx install --python python3.12 ~/Repo/mynah

mynah init                      # writes ~/.mynah/config.toml + a fresh API key
mynah models download --all     # 0.6B (~1.9GB) + 1.7B (~4.7GB)
mynah doctor                    # preflight checks
mynah install-launchd           # auto-start at login (optional)
mynah up && mynah status
```

`mynah status` prints the exact endpoints + API key to paste into your apps.

## Wiring up the apps

| App | Field | Value |
|---|---|---|
| **VoiceInk** (dictation) | API Endpoint (full path) | `http://127.0.0.1:8765/v1/audio/transcriptions` |
| **MacWhisper** (meetings) | Base URL (root only) | `http://127.0.0.1:8766` |
| both | API Key | the key from `mynah status` |
| both | Model Name | anything (e.g. `whisper-1`) — the server ignores it |

## Meeting transcription with speaker labels

Diarization can't go over HTTP (upstream limitation), so it runs as a one-shot CLI:

```bash
mynah transcribe meeting.m4a --diarize --context "项目代号 EBITDA 人名" -f srt -o out/ --clean
```

Needs the gated `pyannote/speaker-diarization-community-1` model — accept its terms once at
<https://hf.co/pyannote/speaker-diarization-community-1> (you're already logged into HF), then
`mynah models download --role diarize`.

## Cleanup LLM (optional, swappable)

`[cleanup]` in `config.toml` points at any OpenAI-compatible chat endpoint:

- `backend = "lmstudio"` → LM Studio on `:1234` (default)
- `backend = "mlxlm"` → a headless `mlx_lm.server`
- `backend = "none"` → disabled

```bash
mynah clean transcript.txt            # tidy filler/typos
mynah transcribe meeting.m4a --summary  # produce minutes
```

## Commands

```
mynah init | up | down | restart | status | logs
mynah models list | download [id|--role R|--all]
mynah transcribe <file> [--role --context --diarize -f --clean --summary -o]
mynah clean <file|-> [--summary -o]
mynah doctor | install-launchd | uninstall-launchd | rotate-key
```

## Layout

```
~/.mynah/            config.toml (0600, holds api key), logs/, run/state
src/mynah/           the package (backends/, models/, supervisor/, cleanup/, meetings/, launchd/)
```

## License

Apache-2.0. Wraps [`mlx-qwen3-asr`](https://github.com/moona3k/mlx-qwen3-asr) (Apache-2.0).
