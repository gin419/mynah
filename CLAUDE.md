# CLAUDE.md — orientation for AI coding sessions

> Read this first. It's the fast path to being productive in this repo without re-deriving context.
> Full narrative history (every problem, decision, and rationale) is in **`DECISIONS.md`**; user-facing
> docs are in **`README.md`**.

## What this is

**Mynah** (八哥) — a local, privacy-first voice backend for **Apple Silicon**. It runs two Qwen3-ASR
(MLX) engines behind OpenAI-compatible endpoints so **VoiceInk** (dictation) and **MacWhisper** (meetings)
share one high-accuracy local ASR service. Built for Chinese ⇄ English **code-switching**. Shipped as
**v0.1.0**; private repo at **github.com/gin419/mynah** (Apache-2.0).

## Environment (important — don't fight these)

- **Apple Silicon only** — MLX is Metal-only. macOS.
- **Python 3.12 via `uv`** — the system `python3` is **3.14, which has NO MLX/pyannote wheels**. The
  project venv is `~/Repo/mynah/.venv`. Never install into system python.
- Global command: `mynah` is symlinked at `~/.local/bin/mynah` → `.venv/bin/mynah`.
- Runtime state (NOT in the repo): `~/.mynah/config.toml` (0600, holds the API key), `~/.mynah/logs/`,
  `~/.mynah/run/`. Auto-start: launchd agent `~/Library/LaunchAgents/ai.mynah.supervisor.plist`.
- Editable install: code changes are live, but **running engine processes must be restarted**
  (`mynah up` = `launchctl kickstart -k`) to pick them up.

## Run / test / operate

```bash
mynah status                 # instances, health, api key, app endpoints
mynah up | down | restart    # start / stop / cycle the service (launchd-managed)
mynah logs --role meeting -f # tail logs (dictation | meeting | supervisor)
mynah doctor                 # preflight checks
cd ~/Repo/mynah && .venv/bin/python -m pytest -q   # 10 tests (no model weights needed)
```

CI (`.github/workflows/ci.yml`) runs on Sheffield only, and only on push to main plus manual dispatch
(branch pushes and PRs do not trigger it). If a CI run has been queued >30 minutes because
Sheffield is offline, re-dispatch on GitHub-hosted: `gh workflow run ci.yml --ref <branch> -f runner=github`;
this spends free Actions minutes (macOS, 10x), so only as a fallback; report that the green came from the
hosted runner. Details: `docs/TESTING.md`.

## Architecture (ports & processes)

- **Dictation**: `Qwen3-ASR-0.6B` on **:8765**, direct (no relay). VoiceInk points here.
- **Meeting**: `Qwen3-ASR-1.7B` on **:8766** = a **TCP relay** → engine hidden on **:18766**, running the
  **diarizing** server (`diarize_serve.py`: Qwen3-ASR + pyannote, inline `〔发言人N〕` labels).
  MacWhisper points here.
- **Cleanup LLM** (optional): LM Studio at `:1234` (swappable to `mlx_lm.server` or `none`).
- **Supervisor**: one launchd agent runs a Python supervisor that spawns/health-checks/restarts everything.

## Hard-won knowledge (do NOT regress these)

1. **MLX per-thread GPU streams** — the engine loads on the main thread but uvicorn runs inference on a
   worker thread, so the first request would 500 (`no Stream(gpu,1)`). Fixed by a **main-thread warmup**
   in `_engine_serve.py`/`diarize_serve.py` lifespan (warm the model on the main thread before serving).
2. **MacWhisper (CFNetwork) hangs POSTing directly to uvicorn** on loopback ("request timed out") — NOT
   a Surge/proxy issue (system proxy already excepts 127.0.0.1). Unreproducible with curl. Fixed by a
   byte-for-byte **TCP relay** (`relay.py`) in front; engine hides on `port+10000`. Meeting instance has
   `relay = true`.
3. **Supervisor robustness**: engines self-exit when orphaned (ppid==1); supervisor reaps stray
   `_engine_serve/diarize_serve/relay` on startup and force-restarts engines stuck "alive-but-unhealthy".
4. **Diarization**: gated `pyannote/speaker-diarization-community-1` (CC-BY-4.0, needs HF terms accepted +
   `mlx-qwen3-asr[diarize]`). **pyannote runs on the GPU (MPS)** via `diarize_device.install()` — upstream
   never calls `.to(device)`, so it ran on CPU (66-min meeting: 1958 s CPU vs 75 s MPS, identical turns; TASK-176). Applied in
   `diarize_serve.py` and, for the `transcribe --diarize` subprocess, via `python -m mynah._diarize_cli`
   (a patch in the parent never reaches the child). `MYNAH_DIARIZE_DEVICE=auto|mps|cpu`; any MPS error
   falls back to CPU. End to end ≈ 0.2× realtime (66-min meeting: ~13 min, mostly ASR); very long
   meetings may still exceed MacWhisper's timeout — use the CLI for those. Labels are embedded into `segments[].text` because
   MacWhisper rebuilds from segments.
5. **Context hints leak out of silence** — Qwen3-ASR reads the context (system prompt) back on chunks
   with no speech (113 "塞尔网络。" chunks in one meeting's silent tail; TASK-177). `silence_guard.install()`
   (all three Qwen paths: `_engine_serve`, `diarize_serve`, `_diarize_cli`) re-decodes chunks without clear
   speech that mention a hint term with no context (hinted text kept only if the re-decode backs it), and skips digitally silent chunks. **Never gate on
   loudness**: the model is nearly level-invariant (log-mel clamped to each chunk's peak) — the meeting 45 dB down still
   transcribes nearly word for word, so a -60 dBFS "silence" cut dropped 5 of 6 real chunks at -25 dB.
   Thresholds live at the top of `silence_guard.py`; `MYNAH_SILENCE_GUARD=0` disables. A hint term inside
   a chunk of real speech is never touched (so a term tacked onto real speech is not removed either).
6. **fp16 models decoded in float32** — upstream (0.3.5) builds the encoder's sinusoidal position table
   (`_pe`) in float32 as a private attribute, so the load-time dtype cast skips it; `x + pe` promotes the
   encoder output, and prefill, KV cache and every decode step then run in float32, upcasting each fp16
   weight on every token (TASK-212). `fp16_decode.install()` (same three Qwen paths + `RecordingPipeline` + FireRed's in-process 0.6B fallback)
   wraps `AudioEncoder.__call__` and casts its output to the encoder's own dtype (`ln_post.weight`).
   Measured on an M4 16 GB, 47 public clips: **0.6B 3.6× / 1.7B 4.0× faster**, Metal peak −0.8/−1.4 GiB,
   **byte-identical text**. Output cast, not a `_pe` cast: it is the measured variant and leaves the
   encoder's float32 numerics alone. No-op for float32 models; `MYNAH_FP16_DECODE=0` disables. Draft
   upstream report: `docs/upstream-mlx-qwen3-asr-fp16.md` (not posted).

## File map (`src/mynah/`)

- `cli.py` — all commands. `config.py` — TOML config + dataclasses. `paths.py` / `keygen.py`.
- `backends/` — `AsrBackend` abstraction + `Qwen3MlxBackend` (spawns `_engine_serve` or `diarize_serve`).
- `_engine_serve.py` — plain ASR server (wraps upstream `mlx_qwen3_asr` create_app + main-thread warmup).
- `diarize_serve.py` — diarizing server (module-level FastAPI; `request.form()`, CJK de-spacing).
- `relay.py` — TCP passthrough. `supervisor/` — manager + instance + state.
- `models/` — registry + downloader. `cleanup/` — OpenAI-chat cleaner. `meetings/flow.py` — CLI diarize.
- `diarize_device.py` (pyannote on MPS) / `silence_guard.py` (no hint text from silence) /
  `fp16_decode.py` (decoder stays fp16) — in-place patches of upstream `mlx_qwen3_asr`; site-packages
  is never edited.
- `doctor.py`, `launchd/plist.py`, `data/warmup_1s.wav`.
- `models/smoke.py` + `_smoke_asr.py` + `data/smoke_test_en_5s.wav` (public domain): a Mynah-built model
  (registry `mirror_only`, the 8-bit Accurate build) must transcribe that clip in a fresh process on THIS
  Mac before it serves or the fp16 build is deleted; the pass is `.mynah-proven` in its cache dir (TASK-210).

## Current status & next phase

- **License is clear**: Qwen3-ASR (0.6B+1.7B) = **Apache-2.0** (commercial + redistribution OK, no
  MAU/non-commercial clauses). pyannote (optional) = CC-BY (attribution). → a commercial local app is fine.
- **In progress**: the standalone dictation app lives in **`mynah-app`** (separate repo; the GUI work
  happens there). Its GUI does not yet surface backend model status / installation / health.
- **Cleanup LLM (decided 2026-07-09, integration deferred — see DECISIONS.md §12)**: Qwen3-ASR cannot do
  text enhancement (ASR-only). Chosen model: `mlx-community/Qwen3.5-4B-MLX-4bit` (3.03 GB; ~7 GB RAM saved
  vs qwen2.5-coder-14b in LM Studio). Plan: supervisor-managed `mlx_lm.server` (mlx-lm ≥ 0.31.3) on :8767 —
  but only **after** mynah-app can display model status. Until then VoiceInk enhancement stays on LM Studio;
  interim zero-code win = swap the LM Studio model to Qwen3.5-4B.
- Deferred: cloud service. Roadmap: cross-platform (Windows/Intel Mac needs a pluggable non-MLX backend).

## Conventions

- Commits: git identity is the GitHub **noreply** email (`28433485+gin419@users.noreply.github.com`);
  end messages with `Co-Authored-By: Claude <model actually used> <noreply@anthropic.com>`
  (e.g. `Claude Fable 5`). Branch `main`.
- **Never commit `~/.mynah/config.toml`** (holds the API key; it's outside the repo and `config.toml` is
  gitignored anyway). No secrets in tracked files.
- The user prefers **natural, complete bilingual** replies (Chinese primary + concise English). Be honest
  about tradeoffs; verify facts (esp. licenses/tools) rather than asserting from memory.
