# Changelog

All notable changes to Mynah are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

## [0.4.3] - 2026-11-30

### Security
- The API key no longer appears on the speech engines' command lines, where
  every account on the Mac could read it with `ps` (and where diagnostic
  bundles, crash reports and monitoring tools picked it up). The background
  service now hands it to each engine in the `MYNAH_API_KEY` environment
  variable, which macOS shows only to your own account (TASK-256). The key
  itself does not change: VoiceInk and MacWhisper keep working with no new
  paste, and the change takes effect when the update restarts the service.
  `mynah config repair` still recovers the running key from the engines.
  Engines keep accepting the old `--api-key` flag for a release or two, for
  hand-started engines and a service from an older backend.
- The Enhance model server (port 8767) now requires the same API key as the
  speech engines: every request except `/health` without it gets 401. Until
  now any program under any account on the Mac could use the model, keep the
  GPU busy, or make it load another model (TASK-257). It also refuses requests
  that name a model other than the one it runs (or one of that model's other
  names), so a request can no longer make it load a different model. The key
  reaches the server in `MYNAH_API_KEY`, never on its command line. `mynah
  clean`, `mynah transcribe --clean`, `mynah status` and `mynah doctor` send
  the key; they send it only when `[cleanup].endpoint` is Mynah's own server,
  never to LM Studio or another machine. **Needs the matching Mynah app
  update**: an app that calls the Enhance server without the key gets 401 and
  Enhance falls back to the unenhanced text.

## [0.4.2] - 2026-11-22

Login Items now lists Mynah's background service under Mynah instead of
"python3" (TASK-254). The only other change since 0.4.1 is internal: CI runs
on Sheffield and no longer on branch pushes (no effect on the shipped backend).

### Fixed
- Login Items (System Settings › General › Login Items › Allow in the
  Background) listed Mynah's background service as "python3", with the signing
  certificate's personal name as its developer. The LaunchAgent now carries
  `AssociatedBundleIdentifiers = [ai.mynah.app]`, so macOS lists it under
  Mynah with the app's icon (TASK-254). macOS files an agent under its app
  only when it first records it, so on existing installs the backend update's
  `mynah install-launchd` (the app runs it after every backend update) also
  re-registers the agent once: it moves the plist out of LaunchAgents for
  90 s, until macOS forgets the old record, then puts it back. The service
  keeps running throughout; Login Items briefly shows no Mynah entry, then
  shows it under Mynah.

## [0.4.1] - 2026-11-21

Enhance downloads a text-only build of its model, about 0.5 GB smaller to
download and 0.66 GB smaller on disk (TASK-214). The only other change since
0.4.0 is internal: CI gained a manual GitHub-hosted fallback for when the Oxford
runner is offline (no effect on the shipped backend).

### Changed
- Enhance (`qwen3.5-4b`) now runs on Mynah's text-only repack of
  `lmstudio-community/Qwen3.5-4B-MLX-4bit` (`mynah-ai/Qwen3.5-4B-MLX-4bit-text`,
  mirror key `qwen3.5-4b-text`), built by `scripts/repack_enhance.py`: the
  vision tower Enhance never used is left out and every other tensor is copied
  byte for byte, so the model is 2.39 GB on disk instead of 3.06 GB (a 2.15 GB
  download instead of 2.68 GB) with the same text output (42 fixed prompts,
  greedy, byte-identical; `scripts/enhance_parity.py`). Same design as
  Accurate's 8-bit build: served only from Mynah's mirror, tested once on this
  Mac (it must repeat a sentence) before the upstream copy is deleted, and the
  upstream checkpoint keeps serving or is fetched whenever the repack cannot be
  had. The Enhance engine now answers to every name of its model, so a
  config.toml pinned to the upstream name keeps working on either build.

## [0.4.0] - 2026-11-16

Accurate on Mynah's own 8-bit build (TASK-210) and faster fp16 decoding (TASK-212).

### Added
- Accurate (`qwen3-asr-1.7b`) now runs on Mynah's 8-bit build
  (`mynah-ai/Qwen3-ASR-1.7B-8bit`, mirror key `qwen3-asr-1.7b-8bit`), about half
  the size of the fp16 weights, served only from Mynah's default mirror. A
  `models download` of Accurate fetches it, loads it once in a fresh process and
  transcribes a bundled 5-second public-domain clip; only after that test passes
  is the fp16 copy (about 4.7 GB) deleted. If the 8-bit build is missing, fails
  the test, or the mirror cannot serve it, fp16 keeps serving (or is fetched on a
  fresh install) and the run prints `outcome: upgrade-failed-on-this-mac`.
  One download of a model runs at a time.

### Fixed
- Qwen3-ASR decoding is 3.6–4× faster and uses about 1 GB less GPU memory. The
  upstream audio encoder handed float32 features to the fp16 decoder (its
  position table escaped the load-time cast), so every token was decoded in
  float32. Mynah now casts the encoder output back to the model's dtype, on
  dictation, the Accurate (meeting) engine, recordings, `transcribe
  --diarize` and FireRed's Qwen3-ASR-0.6B fallback. On an M4 16 GB over 47 public clips: 0.6B 0.261 → 0.073 and 1.7B
  0.722 → 0.182 seconds per second of audio, with byte-identical text.
  `MYNAH_FP16_DECODE=0` turns it off (TASK-212).

### Security
- The Accurate (meeting) engine now rejects every request (401) when it has no
  API key, the same closed door as the dictation engine; it used to read an empty
  key set as "no auth". Unreachable in practice, since the engine already refuses
  to start without a key; this is the second lock (TASK-068).
- The FireRed engine closes the same door: no API key now means every request
  gets 401, not "no auth", and a key padded with spaces is stored trimmed so it
  still matches. All three engines now refuse everyone on an empty key set, and
  the FireRed engine still refuses to start without a key (TASK-189).

### Fixed
- An `api_key` in config.toml with spaces around it now works on every engine.
  It is trimmed once when the config is read, so the supervisor's health check
  and all three engines use the same key, and the dictation engine now ignores
  spaces around the key a client sends, as the other two already did. Before,
  such a key worked on the FireRed and Accurate engines but was refused by
  dictation (TASK-192).
- Mynah now refuses to load a config whose `api_key` is not a quoted string, or
  contains a non-ASCII or control character (for example a full-width space
  typed by an input method). No engine could ever accept such a key, and before
  this the health check could pass while every request from the app failed
  (TASK-192).

## [0.3.4] - 2026-11-06

Recordings (TASK-182). The Accurate (meeting) engine can now transcribe a whole
recording into punctuated sentences with times and speakers. The app half ships
separately; nothing changes for dictation.

### Added
- Recording mode on the Accurate endpoint: `mode=recording` on
  `/v1/audio/transcriptions` returns `request_id`, `language`, `duration`,
  `speakers`, `speakers_note` and `segments [{start, end, speaker, text}]` from one
  ASR pass with timestamps, pyannote run separately, and every aligned word kept.
  Form fields: `file`, `mode`, `request_id` (optional: the client picks it so it
  can cancel before any answer, `[A-Za-z0-9._:-]{1,128}`, generated when absent),
  `language` (absent / `auto` = detect), `min_speakers` / `max_speakers`.
- `POST /v1/recordings/{request_id}/cancel` stops a queued or running recording at
  the next chunk boundary or pyannote batch: it answers 202 with the stage, the
  recording itself then ends with 499 `cancelled`; an unknown or finished id gets
  404 `not_found`. A client that goes away cancels its own recording.
- `features: ["recordings"]` in `mynah version --json`, so the app can ask before
  uploading (additive, `backend_api` stays 1).
- The timestamp aligner (`qwen3-aligner`, 1.57 GB, Apache-2.0) is now needed
  whenever the meeting instance is enabled. `models list --json` gains two
  additive keys: `needed_by` (the role of the enabled instance that needs a
  model, its own or a companion; null otherwise) and `companion_of` (the role a
  companion comes with, enabled or not: `meeting` for the aligner). `mynah models
  download` with no argument fetches every needed model (the aligner from the
  mirror), `models remove` refuses the aligner while the meeting instance needs
  it, and doctor sizes it in the disk row. Its weights are never bundled in the
  .pkg, and neither is the GPL-3.0 `[aligner]` extra (nagisa, soynlp).

### Changed
- Recordings never take hints: a `prompt` sent with `mode=recording` is dropped.
  Dictation and diarized requests keep theirs.
- Recording errors are always typed `{"error": {"type", "message", ...}}`, with
  `request_id` when known: 400 `invalid_request` (names `field` and `value`; also a
  missing file), 409 `duplicate_request_id` (that id is already queued or
  running), 422 `recording_unavailable` with a stable `reason` (`language` for
  Japanese / Korean, whose word timings need the unshipped extra;
  `aligner_missing` when the aligner isn't downloaded, checked before any work
  instead of failing as an offline-cache 500 after the first chunk), 499
  `cancelled`, and 500 `internal_error` for anything unexpected. Every 401 on the
  meeting engine adds the typed error beside `detail`.

### Not changed
- `required` in `models list --json` still means "an enabled engine runs this
  model". The aligner is never `required`: every shipped app gates starting the
  service on the required models being present, including the restart after an
  in-place backend update, and a required aligner would have left an Accurate
  user's updated backend un-restarted for a model only recordings use. Until the
  app reads `needed_by`, the aligner arrives with `mynah models download`.

## [0.3.3] - 2026-10-22

### Changed
- Speaker diarization (pyannote) now runs on the Apple GPU (MPS) instead of the CPU, in both the
  meeting service and `mynah transcribe --diarize`: a 66-min meeting went from ~45 min to ~13 min (pyannote itself: 33 min → 75 s)
  end to end. `MYNAH_DIARIZE_DEVICE=auto|mps|cpu` overrides; any MPS failure falls back to CPU.

### Fixed
- Vocabulary hints (`--context`, the HTTP `prompt`/`context` field) no longer come back as text
  from silence. A 3.5 h meeting transcribed with one hint term produced 113 chunks reading only
  that term, all in its silent tail. A chunk without clear speech whose text contains a hint term
  is now decoded again without the hint, and the hinted text is kept only when that unbiased reading
  backs the term up; digitally silent chunks are not decoded at all. Spoken hint terms are kept. Applies to dictation, the meeting service and `mynah transcribe --diarize`;
  `MYNAH_SILENCE_GUARD=0` turns it off.

## [0.3.2] - 2026-10-19

### Added
- FireRed fallback is choosable: `mynah models fallback <qwen3-asr-0.6b|qwen3-asr-1.7b|off>`;
  `dictation_fallback` in `models list --json`. 1.7B forwards to the meeting instance.

### Fixed
- Models without an installed runtime are no longer offered for download.

## [0.3.1] - 2026-10-18

### Added
- `fireredasr2-aed-mlx` advanced engine (MLX build, 4.6 GB download, optional).
- Rule-based text tidy for FireRed output (casing and final punctuation);
  `mynah models tidy on|off`, `tidy_text` in `models list --json`.

## [0.3.0] - 2026-10-18

Engine choice (task-162). Dictation can now use FireRedASR2-AED as an optional,
advanced engine; Qwen stays the default and nothing new downloads by itself.

### Added
- `fireredasr2-aed` model (Apache-2.0, ~1.2 GB int8 ONNX via sherpa-onnx), flagged
  advanced: skipped by every default download, fetched only when named.
- `mynah models use <id>` switches the dictation engine atomically.
- Quiet audio is peak-normalised before FireRed; an empty result falls back to
  Qwen3-ASR-0.6B in-process.
- `models list --json`: `advanced`, `selectable`, `display_name`, `active_dictation_model`.

## [0.2.7] - 2026-08-20

Empty-config outage (2026-08-18 → 08-20). One truncated `~/.mynah/config.toml`
read at the wrong millisecond silenced dictation for 39 hours, and every layer
that should have caught it instead helped hide it. All six links are closed —
plus the last remaining self-exit the audit turned up on the way out.

The same audit turned up a seventh way engines died, unrelated to the config:
the orphan reaper could not tell its own children from another instance's.

### Fixed
- **A bad config killed the supervisor before it could say so** — `_supervise`
  caught `ConfigError` and exited 1; launchd's `KeepAlive={SuccessfulExit:
  False}` respawned it ~10s later, and it died again, forever. Every one of
  those deaths happened *before* `run/supervisor.json` was written — and that
  file is the only thing the app reads to learn what the backend is doing, so
  the user got a permanent "Engine starting — almost there" spinner and not one
  word of explanation. The supervisor now stays up **degraded** instead: zero
  engines, plus a new top-level `config_error` object in `run/supervisor.json`
  carrying the file path, the error class, a full actionable sentence, when the
  fault started, and whether it is currently stopping every engine. The
  existing mtime-reload machinery is the cure — repair `config.toml` and every
  enabled instance boots on the next monitor tick (~5s), with no restart of
  anything and no new start/stop code path. A permanently broken config neither
  busy-loops nor floods the log (one line per distinct reason); a config that
  is merely *absent* is not even parsed until it appears.
- **A config that enabled nothing killed the supervisor too** — the same
  `run_foreground` also ended in `return 1` when the config loaded fine but
  every `[[instances]]` block was `enabled = false`. Switching all the engines
  off is a perfectly legitimate choice, and it produced the identical launchd
  respawn loop and the identical spinner: dead before `run/supervisor.json` was
  written, so the app could not tell "deliberately idle" from "never started".
  The service now **stands by** instead — alive, zero engines, and re-enabling
  an instance boots it on the next tick with no restart. Because this is a
  setting and not a fault, it is published as a **separate** top-level
  `standby` record (`reason` / `path` / `message` / `since`) rather than as a
  `config_error`: writing a user's own choice into a field named "error" would
  make every reader report it as a breakage. `standby` and a *degraded*
  `config_error` are mutually exclusive by construction (a config we could not
  read says nothing about what the user wanted), and `standby` is derived on
  every snapshot so it can never go stale. The runtime unload channel
  (`run/control.json`,
  `mynah models unload`, the app's stop button) is deliberately NOT this path —
  those roles stay configured and simply read `status: "stopped"`.
- **`config.toml` was written non-atomically** — `init`, `instance
  enable/disable` and `rotate-key` all used `Path.write_text`, i.e. truncate to
  zero bytes and only then write. At login the app and the launchd supervisor
  start together, and the supervisor's one-shot `config.load()` landed inside
  that window. New `paths.atomic_write_text()` (temp file in the same directory
  → `fsync` → `chmod` → `os.replace`, with the temp file cleaned up on failure)
  is now used by all three; readers only ever see the complete old or the
  complete new file, and the api key is never briefly world-readable.
  `supervisor/control.py` reuses the same helper instead of its own copy.
- **`config.load()` accepted a config that said nothing** — an empty document
  silently produced `api_key = ""` plus the default instance set (in which
  `meeting` is disabled, so :8766 vanished for 39 hours too). `load()` now
  raises the new `config.ConfigError` for an empty document or a
  missing/blank `[server].api_key`, naming the file and the remedy. Partial
  configs stay as tolerant as before — a valid `[server]` with no
  `[[instances]]` still falls back to `default_instances()`. Every CLI path
  (`status`, `init`, `rotate-key`, `doctor`, `doctor --json`, `models`,
  `_supervise`, the app's `models list --json`) prints a plain message and
  exits non-zero instead of tracebacking.
- **Engines started happily with no API key** — `_engine_serve.main()` built its
  own `ServerConfig` and called `uvicorn.run` directly, bypassing upstream's
  `_validate_config` ("at least one API key is required"). The result bound its
  port, passed health checks and rejected 100% of traffic (401 without a header,
  403 with any key). Both `_engine_serve` and `diarize_serve` now refuse to
  start without a key, before any heavy import, and additionally call upstream's
  validator when it is importable. `diarize_serve` had the inverse bug too: its
  `_check_auth` treats an empty key set as "no auth", so a keyless meeting
  engine served everyone.
- **The supervisor froze its config at boot** — `supervise()` loaded once and
  `Supervisor.__init__` snapshotted the result, so the bad config was handed to
  every respawn for 39 hours and hand-editing `config.toml` had no effect. The
  monitor tick now re-reads `config.toml` whenever it changes (stamped by
  mtime/size/inode, sampled *before* the read), updates `self.cfg`, and
  reconciles the instance set through the same add/remove path control.json
  already drives — including replacing any child whose spawn-time settings
  (api_key, host, port, model, dtype, relay, diarize, HF_HOME) moved. A config
  that does not load is logged once and **keeps the last known-good one**.
- **A 401/403 health probe was read as "wedged" and force-restarted** — the
  supervisor probed with the same key it had spawned the engine with, so the
  403 it got back was self-inflicted; it then restarted a perfectly healthy
  engine 5× into the crash-loop breaker and wrote thousands of its own 403s
  into `engine-dictation.log`. Backend `health()` now returns a bool-ish
  `Health(ok, status, detail)`; 401/403 is reported as api-key drift with no
  restart, no backoff, no crash-loop budget and no breaker. Ordinary
  unhealthiness (no answer, 404, 5xx) still force-restarts exactly as before.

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

### Changed
- **`mynah status` and `mynah doctor` report a degraded service** — `status` no
  longer exits before printing a line when the config is unusable; it names the
  supervisor's own recorded reason, the file, and the fact that no restart is
  needed. `doctor` gains a `service` row: FAIL when the running supervisor has
  no engines, WARN when it is still serving from the last known-good config
  while the file on disk is broken (i.e. the *next* restart would come up
  empty). Both read `run/supervisor.json`, so they describe the service rather
  than re-deriving from a config the service may not have read yet.
- **`mynah status` and `mynah doctor` state a standing-by service plainly** —
  `status` prints the reason and the one command that undoes it instead of an
  empty endpoint list under a "Point your apps here" header, and exits 0.
  `doctor` gains an `engines` row at **PASS** level: with nothing enabled, the
  port and model checks emit no rows at all, so without it the report comes
  back all-green never mentioning that nothing is serving — but amber is
  reserved for things that need attention, and a user who switched every engine
  off needs nothing (see DECISIONS §19).
- **`run/supervisor.json` gains two top-level records: `config_error` and
  `standby`** (both null in normal operation). Verified read-only against the
  app's Swift decoder: it is a bare `JSONDecoder` whose custom `init(from:)`
  reads named keys and ignores unknown ones, and nothing in the app
  re-serializes the file — so adding a field is safe. **Nothing in the app
  reads either one yet**; an app-side ticket is needed before this reaches the
  menu bar (see DECISIONS §18 and §19).
- **`mynah status` distinguishes `AUTH` from `DOWN`**, and `mynah doctor`'s port
  row says "engine running but rejects the config's api_key" instead of
  mislabelling it "in use by another process".
- **`mynah rotate-key` no longer requires a *loadable* config** — a blank
  `api_key` is exactly the state it repairs.
- **Editing `config.toml` now takes effect within one monitor tick (~5s)** —
  including `mynah instance enable/disable` and `mynah rotate-key`, which
  previously needed a `mynah restart`. Changing spawn-time settings restarts the
  affected engine (a model reload); cosmetic edits restart nothing.
- **`AsrBackend.health()` returns `Health`, not `bool`** (internal API). It is
  bool-ish, so `if backend.health(...)` is unchanged; identity checks
  (`is True` / `is False`) are not.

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
