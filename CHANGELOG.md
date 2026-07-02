# Changelog

All notable changes to Mynah are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); versions follow [SemVer](https://semver.org/).

## [0.1.0] — 2026-07-02

First working release. A complete local voice backend for Apple Silicon.

### Added
- **Dual Qwen3-ASR (MLX) engines** managed by a supervisor: 0.6B for dictation (`:8765`),
  1.7B for meetings (`:8766`).
- **OpenAI-compatible endpoints** (`/v1/audio/transcriptions`, `/v1/models`) so **VoiceInk** and
  **MacWhisper** share one local ASR service.
- **Model registry + downloader** (`mynah models …`) reusing the existing HuggingFace cache.
- **Main-thread warmup shim** (`_engine_serve.py`) working around MLX per-thread GPU streams
  (fixes the `no Stream(gpu,1)` 500 on the first request).
- **Built-in TCP relay** (`relay.py`) fixing MacWhisper/CFNetwork POST hangs on loopback; the engine
  runs on an internal `port+10000`.
- **Diarizing meeting endpoint** (`diarize_serve.py`) — Qwen3-ASR + pyannote, inline `〔发言人N〕`
  labels embedded in the transcript segments.
- **Swappable cleanup LLM** (`cleanup/`) — LM Studio by default, `mlx_lm.server` or `none`.
- **Diarized CLI flow** (`mynah transcribe --diarize`) via the gated pyannote model.
- **launchd integration** (auto-start + crash-restart), `doctor` preflight, `rotate-key`,
  and a resilient supervisor (crash-restart, orphan reaping, self-heal of wedged engines).
- Tests (config, registry, HTTP contract) and full decision log in `DECISIONS.md`.

### Notes
- Pinned to **Python 3.12** via `uv` (system 3.14 lacks MLX/pyannote wheels).
- Idle footprint ≈ **2.1 GB RAM**, ≈**0% CPU**.
- Diarization is ~0.7× realtime and its labels are text (not MacWhisper's native chips).

[0.1.0]: https://github.com/gin419/mynah/releases/tag/v0.1.0
