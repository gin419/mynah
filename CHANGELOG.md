# Changelog

All notable changes to Mynah are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

### Fixed
- **The orphan reaper could kill ANOTHER Mynah instance's engines** — at
  startup the supervisor sweeps the machine for leftover engine processes
  (`pgrep -f "mynah\.(_engine_serve|diarize_serve|relay|_llm_serve)"`) and
  SIGKILLs the matches. The identity check before each kill only proved "this
  is *a* Mynah engine", never "this is *mine*", so a second instance on the
  same machine — a dev checkout, a test run, another `MYNAH_HOME` — reaped the
  live one. On 2026-08-20 that killed a working desktop session's dictation,
  meeting and Enhance engines (exit code `-9`).
  A kill now also requires **proof of ownership**, as the union of independent
  proofs: the pid is a `child_pid` in *our* `run/supervisor.json`, **or** its
  argv binds a port *our* config owns (`--port` / relay `--listen` /
  `--upstream`), **or** its environment carries *our* `$MYNAH_HOME`. A stamp
  naming a *different* home vetoes the kill outright, even when the ports
  collide. Everything else is left alone and logged: sparing an orphan costs a
  port conflict, which the pre-spawn gate already reports in plain words, while
  killing a stranger costs silent data loss.

### Added
- **Engine children are born with an instance stamp** — `$MYNAH_HOME` is now
  written into every engine and relay subprocess's environment (previously only
  `HF_HOME` was), so the reaper can tell its own children from another
  instance's. The union above keeps upgrades safe: orphans spawned by earlier
  versions carry no stamp and are still reclaimable by their port, so an
  upgrade never strands an unkillable process on a port the new supervisor
  needs.

## [0.1.1] - 2026-07-19

Fresh-account fixes — a first external tester (China network, brand-new macOS
account) failed every first-run wizard step; these close the backend root causes.

### Fixed
- **`models list --json` / `doctor --json` crashed on a fresh account** —
  `free_disk_bytes` called `shutil.disk_usage` on `~/.cache/huggingface`, which
  does not exist until something creates it; the traceback replaced the JSON and
  greyed out the app's first-run Download button. Now walks up to the nearest
  existing ancestor (side-effect-free), `models_report` degrades `free_gb`
  safely, each doctor check degrades to a FAIL entry instead of killing the
  report, and both `--json` commands always print valid JSON.
- **Supervisor crash-looped engines whose model was never downloaded** — added a
  pre-boot model-presence gate: a missing model parks the role as `failed` with
  `model <id> not downloaded — open Mynah > Models or run 'mynah models
  download'`, consumes no restart budget and never trips the breaker; every
  monitor tick re-checks and boots the role automatically once the download
  lands (roles that already tripped the breaker for a missing model recover the
  same way).
- **`last_error` carried the mlx_lm deprecation banner instead of the real
  exception** — `_crash_reason` now skips known-noise log lines (access logs +
  the banner).
- **Combined error when both download sources fail** — a mirror failure that
  then also fails the HuggingFace fallback now names both (mirror URL + HF
  error), instead of only a bare HF timeout China users can't act on.

### Changed
- **`mynah init` now renders `[models] source = "mirror"`** with
  `mirror_base_url = "https://dl.mynah.ginslife.uk"`, so terminal-driven
  downloads work on China networks out of the box (the CLI still auto-falls
  back to HuggingFace on any mirror error). Deliberately **not migrated** into
  existing configs — a user-edited `[models]` section keeps its choice, and the
  `ModelsCfg` dataclass defaults stay `official` so configs without the section
  behave as before; re-render with `mynah init --force` to adopt.
- **Enhance engine launches via the supported `python -m mlx_lm server`**
  subcommand (the `-m mlx_lm.server` form is deprecated in mlx-lm ≥0.31 and
  will break on a future upgrade).
- **launchd plist no longer bakes dev-machine assumptions** — dropped the
  `~/.lmstudio/bin` PATH entry and `HF_HOME` is now rendered from
  `cfg.hf_home()` (config-first) instead of freezing the installing process's
  ambient env, so engines look for weights in the same cache downloads land in.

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
