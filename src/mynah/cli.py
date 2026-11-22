"""Mynah command-line interface.

    mynah init | up | down | restart | status | logs
    mynah models list | download | status | remove
    mynah instance enable|disable <role>
    mynah transcribe <file> [--role --context --diarize -f --clean --summary -o]
    mynah clean <textfile|-> [-o]
    mynah doctor | install-launchd | uninstall-launchd | rotate-key
    mynah config repair [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import DISPLAY_NAME, PROJECT, __version__, appapi, config as config_mod, doctor, launchd, paths
from .supervisor import state as sstate

_SYM = {"PASS": "✓", "WARN": "!", "FAIL": "✗"}


# ----------------------------------------------------------------------------- utils
def _err(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)


def _require_config() -> config_mod.Config:
    """The config, or a clean error + exit(2). Never a traceback.

    A truncated config.toml is a routine failure (see the 2026-08-18 incident),
    not a programming error — every command that needs the config must tell the
    user what is wrong and how to fix it, not dump a stack trace at them.
    """
    if not config_mod.exists():
        _err("no config found — run `mynah init` first")
        raise SystemExit(2)
    try:
        return config_mod.load()
    except config_mod.ConfigError as exc:
        _err(str(exc))
        raise SystemExit(2) from None
    except Exception as exc:  # noqa: BLE001 — incl. tomllib.TOMLDecodeError
        _err(f"config at {paths.config_path()} does not load: {exc}")
        raise SystemExit(2) from None


def _optional_config() -> config_mod.Config | None:
    """The config for commands that only want HINTS from it (hf_home, ports).

    Absent or unusable degrades to None instead of failing the command: deleting
    models or rendering a plist must still work with a broken config.toml.
    """
    if not config_mod.exists():
        return None
    try:
        return config_mod.load()
    except Exception:  # noqa: BLE001 — a corrupt config must not break these commands
        return None


def _supervisor_running() -> tuple[bool, int | None]:
    st = sstate.read()
    if st and sstate.pid_alive(st.pid):
        return True, st.pid
    return False, None


# ----------------------------------------------------------------------------- commands
def cmd_init(args) -> int:
    existed = config_mod.exists()
    try:
        cfg = config_mod.init(force=args.force)
    except config_mod.ConfigError as exc:
        # Plain `init` on an EXISTING config re-reads it rather than clobbering
        # it — so a truncated file lands here. Say so (the message already names
        # `init --force`) instead of tracebacking or silently minting a new key.
        _err(str(exc))
        return 2
    where = paths.config_path()
    print(f"{DISPLAY_NAME} initialised.")
    print(f"  config: {where}" + ("  (already existed)" if existed and not args.force else ""))
    print(f"  home:   {paths.home()}")
    print(f"  api key: {cfg.server.api_key}")
    print("\nNext: `mynah models download --all` then `mynah doctor` then `mynah up`.")
    return 0


def cmd_up(args) -> int:
    cfg = _require_config()
    if launchd.is_installed():
        r = launchd.plist  # module
        res = r.kickstart(restart=True)
        if res.returncode != 0:
            # `mynah down` boots the job OUT of the domain; kickstart can't
            # reach it there. Re-bootstrap the plist (RunAtLoad starts it).
            boot = r.bootstrap()
            if boot.returncode != 0:
                if boot.stderr.strip():
                    _err(f"launchctl: {boot.stderr.strip()}")
                return 1
            print("Service bootstrapped via launchd. `mynah status` to watch it come up.")
            return 0
        print("Service kickstarted via launchd. `mynah status` to watch it come up.")
        return 0
    # detached fallback (no launchd installed)
    running, pid = _supervisor_running()
    if running:
        print(f"Supervisor already running (pid {pid}). Use `mynah restart`.")
        return 0
    paths.ensure_dirs()
    log = (paths.log_dir() / "supervisor.log").open("ab", buffering=0)
    proc = subprocess.Popen(
        [sys.executable, "-m", f"{PROJECT}.cli", "_supervise"],
        stdout=log, stderr=log, start_new_session=True,
    )
    print(f"Supervisor started detached (pid {proc.pid}). `mynah status` to watch it.")
    print("Tip: run `mynah install-launchd` to auto-start at login.")
    return 0


def _stop_supervisor_pid(pid: int) -> None:
    """SIGTERM a supervisor and BLOCK until it (and its engines) are gone."""
    try:
        os.kill(pid, signal.SIGTERM)
        print(f"Sent SIGTERM to supervisor (pid {pid}); waiting for clean exit...")
    except ProcessLookupError:
        print("Supervisor already gone.")
        sstate.clear()
        return
    # wait for the supervisor to actually exit (it stops both engines first)
    for _ in range(60):  # up to ~30s
        if not sstate.pid_alive(pid):
            break
        time.sleep(0.5)
    else:
        # still alive — force kill
        try:
            os.kill(pid, signal.SIGKILL)
            print(f"Supervisor did not exit; sent SIGKILL to {pid}.")
        except ProcessLookupError:
            pass
    sstate.clear()


def cmd_down(args) -> int:
    _require_config()
    if launchd.is_installed():
        launchd.plist.bootout()
        print("Service stopped (launchd).")
        return 0
    running, pid = _supervisor_running()
    if not running:
        print("Supervisor not running.")
        sstate.clear()
        return 0
    _stop_supervisor_pid(pid)
    print("Service stopped.")
    return 0


def cmd_restart(args) -> int:
    rc = cmd_down(args)  # now blocks until the old supervisor has fully exited
    if rc != 0:
        return rc
    return cmd_up(args)


def print_config_fault(ce) -> None:
    """Render the supervisor's own account of why its config.toml is unusable.

    Read from run/supervisor.json, not from our own `config.load()`: the two can
    legitimately disagree (the user may have just fixed the file, and the
    supervisor's next tick is up to 5s away) and the service's version is what
    explains why nothing is serving right now. `doctor` reports the same facts
    as a check row (`doctor._service_config_fault_checks`).
    """
    when = time.strftime("%H:%M:%S", time.localtime(ce.since)) if ce.since else "?"
    head = ("running with NO engines — config unusable" if ce.degraded else
            "config file on disk is unusable; engines still on the last good copy")
    print(f"  ! {head}   (since {when})")
    print(f"    {ce.message}")
    print(f"    file: {ce.path}")
    print("    the service re-reads it every ~5s — fix the file and the engines "
          "come back on their own; no restart needed")


def print_standby(sb, running: bool) -> None:
    """Render "the config enables nothing" — a statement, never a warning.

    No `!`, no "error": the user switched the engines off on purpose, and a
    surface that scolds them for their own setting is how a health report earns
    being ignored (`doctor`'s house rule, applied here). It still has to be
    SAID, though — with nothing enabled there is not a single endpoint row to
    print, and a status page that just goes blank reads as "broken", which is
    the one thing this state is not.

    `running` only changes the label: "standing by" describes a live process
    holding the fort, and printing it two lines under "supervisor: not running"
    would contradict the line above it.
    """
    when = time.strftime("%H:%M:%S", time.localtime(sb.since)) if sb.since else ""
    head = "standing by: no engines" if running else "no engines enabled"
    print(f"  {head}" + (f"   (since {when})" if when else ""))
    print(f"    {sb.message}")


def cmd_status(args) -> int:
    st = sstate.read()
    fault = st.config_error if st else None
    # A running-but-degraded supervisor is the one case where `status` must
    # survive an unloadable config: its whole job right then is to explain that
    # config. `_require_config` would exit(2) before printing a single line.
    cfg = _optional_config() if fault is not None else _require_config()
    running, pid = _supervisor_running()
    print(f"{DISPLAY_NAME} {__version__}")
    print(f"  supervisor: {'running pid ' + str(pid) if running else 'not running'}"
          f"   launchd: {'installed' if launchd.is_installed() else 'not installed'}")
    if fault is not None:
        print_config_fault(fault)
    if cfg is None:
        print()
        return 2
    print(f"  api key:    {cfg.server.api_key}")
    print()
    # The service's own words when it is running (it may be up to 5s behind a
    # config the user just edited — say what the service believes, exactly as
    # the config-fault path does), and our own reading of the config when there
    # is no supervisor to ask.
    enabled = cfg.enabled_instances()
    standby = st.standby if st else None
    if standby is None and not enabled:
        standby = sstate.standby_for_config(str(paths.config_path()))
    if standby is not None:
        print_standby(standby, running)
        print()
    if not enabled:
        # Nothing to probe, and no endpoints to hand out: printing the "Point
        # your apps here" header with nothing under it would be worse than
        # silence. Exit 0 — this is a working service in the shape asked for.
        return 0
    from .backends import get_backend
    for inst in enabled:
        base = cfg.base_url(inst)
        probe = get_backend(inst.engine).health(base, cfg.server.api_key, timeout=2.0)
        healthy = bool(probe)
        # merge live health with recorded state
        recorded = ""
        if st:
            for i in st.instances:
                if i.role == inst.role:
                    recorded = f" state={i.status} restarts={i.restarts}"
                    if i.last_error:
                        recorded += f" note='{i.last_error}'"
        # An engine that answers 401/403 is UP and refusing the key printed
        # above — a completely different problem from "DOWN", and the one that
        # took 39 hours to spot on 2026-08-18. Say which.
        mark = "UP  " if healthy else ("AUTH" if getattr(probe, "auth_failed", False) else "DOWN")
        print(f"  [{mark}] {inst.role:9s} {inst.model:20s} {base}{recorded}")
        if mark == "AUTH":
            print(f"         ^ engine is running but rejected the api key above "
                  f"(HTTP {probe.status}) — it was started with a different key; "
                  f"`mynah restart` re-reads config.toml")
    print()
    _print_client_hints(cfg)
    return 0


def _print_client_hints(cfg: config_mod.Config) -> None:
    dic = cfg.instance_by_role("dictation")
    meet = cfg.instance_by_role("meeting")
    print("Point your apps here (same api key above):")
    if dic:
        print(f"  VoiceInk  (full path)  API Endpoint: http://{cfg.server.host}:{dic.port}/v1/audio/transcriptions")
    if meet:
        print(f"  MacWhisper (root only) Base URL:     http://{cfg.server.host}:{meet.port}")
    print("  Model Name (either app): any value works (e.g. 'whisper-1'); the server ignores it.")


def cmd_logs(args) -> int:
    _require_config()
    role = args.role or "supervisor"
    name = "supervisor.log" if role == "supervisor" else f"engine-{role}.log"
    path = paths.log_dir() / name
    if not path.exists():
        _err(f"no log at {path}")
        return 1
    if args.follow:
        os.execvp("tail", ["tail", "-n", str(args.lines), "-f", str(path)])
    else:
        subprocess.run(["tail", "-n", str(args.lines), str(path)])
    return 0


def _probe_hf(repo: str, *, timeout: float = 8.0) -> dict:
    """Probe HuggingFace reachability FROM THIS PROCESS — same env (launchd bare
    PATH, no proxy vars, any HF_ENDPOINT) as a real `models download`, so the
    verdict predicts whether an HF download would actually connect. The app must
    NOT probe from its own (system-proxy-aware) network stack: that can report
    reachable while the no-proxy download subprocess still fails.

    "reachable" = the host answered with any HTTP status (even 401/403/404 —
    those mean we connected). Only a connection/DNS/TLS/timeout failure counts as
    unreachable. Honors HF_ENDPOINT so a configured hf-mirror is probed instead.
    """
    import os
    import time
    import urllib.error
    import urllib.request

    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/api/models/{repo}"
    result = {"reachable": False, "endpoint": endpoint, "url": url, "detail": ""}
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "mynah-probe"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = getattr(resp, "status", None) or resp.getcode()
            result["reachable"] = True
            result["status"] = code
            result["detail"] = f"HTTP {code} in {time.monotonic() - t0:.1f}s"
    except urllib.error.HTTPError as exc:
        # An HTTP error status still means the host answered — reachable.
        result["reachable"] = True
        result["status"] = exc.code
        result["detail"] = f"HTTP {exc.code} in {time.monotonic() - t0:.1f}s"
    except Exception as exc:  # noqa: BLE001  (URLError/timeout/DNS/TLS → unreachable)
        result["detail"] = f"{type(exc).__name__}: {exc}"
    return result


def _models_download_logger():
    """Append-only logger for `mynah models download` attempts.

    Writes to ~/.mynah/logs/models-download.log so a failed download leaves a
    backend-side record (source, per-attempt byte offsets, retries, the final
    both-sources error) — independent of the app's own capture, and picked up by
    the diagnostics bundle alongside supervisor/engine logs. The 07-19 wizard
    failure had zero persisted evidence; this closes the backend half of that.
    """
    import datetime
    logp = paths.log_dir() / "models-download.log"

    def _log(msg: str) -> None:
        # Must NEVER crash a download — catch everything (not just OSError): an
        # exception message carrying lone surrogates would raise UnicodeEncodeError
        # (a ValueError) on write, which is exactly the path this logs.
        try:
            logp.parent.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
            with logp.open("a", encoding="utf-8", errors="replace") as f:
                f.write(f"{stamp} {msg}\n")
        except Exception:  # noqa: BLE001
            pass

    return _log


def cmd_models(args) -> int:
    from .models import registry, status as model_status, GatedModelError, resolve_token, resolve_source
    cfg = _optional_config()
    hf = cfg.hf_home() if cfg else paths.default_hf_home()

    if args.models_cmd in (None, "list", "status"):
        if getattr(args, "json", False):
            # The app parses this stdout — it must be valid JSON even when the
            # report blows up (a traceback here greyed out the first-run wizard).
            # An {"error": …} object fails the app's ModelsReport decode the same
            # way empty output did, but is machine-readable and surfaceable.
            try:
                payload = json.dumps(appapi.models_report())
            except Exception as exc:  # noqa: BLE001
                print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
                return 1
            print(payload)
            return 0
        print(f"{'ID':22s} {'ROLE':10s} {'QUANT':6s} {'SIZE':>7s}  STATUS")
        for spec in registry.all_models():
            st = model_status(spec, hf)
            state = f"cached {st.on_disk_bytes/1e9:.1f}GB" if st.present else "missing"
            if st.legacy_repo:
                state = (f"cached {st.legacy_on_disk_bytes/1e9:.1f}GB as {st.legacy_repo} "
                         f"(older build; `mynah models download {spec.id}` fetches the current one)")
            gate = " (gated)" if spec.gated else ""
            print(f"{spec.id:22s} {spec.role:10s} {spec.quant:6s} {spec.approx_gb:6.1f}G  {state}{gate}")
        return 0

    if args.models_cmd == "probe-hf":
        repo = getattr(args, "repo", None)
        if not repo:
            try:
                # A repo Hugging Face really has: the Enhance model's own
                # weights are Mynah's mirror-only repack (TASK-214).
                repo = registry.get("qwen3.5-4b").upstream_repo
            except KeyError:
                repo = "lmstudio-community/Qwen3.5-4B-MLX-4bit"
        result = _probe_hf(repo)
        if getattr(args, "json", False):
            print(json.dumps(result))
        else:
            state = "reachable" if result["reachable"] else "UNREACHABLE"
            print(f"HuggingFace ({result['endpoint']}): {state} — {result['detail']}")
        return 0

    if args.models_cmd == "notices":
        from .models import notices as notices_mod
        dest = getattr(args, "dir", None)
        if dest:
            for p in notices_mod.write_bundle(dest):
                print(p)
        else:
            sys.stdout.write(notices_mod.render_notices())
        return 0

    if args.models_cmd == "remove":
        return _models_remove(args, cfg, hf)

    if args.models_cmd == "use":
        return _models_use(args, cfg, hf)

    if args.models_cmd == "tidy":
        return _models_tidy(args, cfg)

    if args.models_cmd == "fallback":
        return _models_fallback(args, cfg, hf)

    if args.models_cmd == "download":
        specs = _select_download_specs(args, cfg)
        if not specs:
            _err("nothing to download (check id/--role/--all)")
            return 1
        token = resolve_token(cfg.diarization.token if cfg else None)
        source, mirror_base = resolve_source(cfg)
        log = _models_download_logger()
        no_fallback = getattr(args, "no_fallback", False)
        legacy_build = getattr(args, "legacy_build", False)
        # Finish any cleanup an earlier run left undone (cancelled or crashed
        # between the 8-bit build landing and the fp16 delete): first, so the
        # disk it frees is there for what this run downloads.
        _sweep_earlier_builds(hf, log=log)
        from .models import DownloadBusyError, download_lock
        rc = 0
        busy = False
        for spec in specs:
            try:
                # One run per model at a time (TASK-210 review): a run left
                # going by a quit app must not share its staging tarball and
                # cache dir with a second one.
                with download_lock(spec.id):
                    path = _download_model(spec, hf, source=source, mirror_base=mirror_base,
                                           token=token, no_fallback=no_fallback,
                                           legacy_build=legacy_build, log=log)
                print(f"    done: {path}")
                log(f"done: {spec.id} → {path}")
            except DownloadBusyError as exc:
                _err(str(exc))
                log(f"busy: {spec.id}: {exc}")
                busy = True
            except GatedModelError as exc:
                _err(str(exc))
                log(f"gated: {spec.id}: {exc}")
                rc = 1
            except Exception as exc:  # noqa: BLE001
                _err(f"{spec.id}: {exc}")
                log(f"FAILED: {spec.id}: {exc}")
                rc = 1
        # EX_TEMPFAIL when the only thing wrong was another run of the same
        # model: the app tells "already downloading" from a failure by it.
        return rc or (DOWNLOAD_BUSY_EXIT if busy else 0)
    return 0


# `mynah models download` exit status when a model was skipped only because
# another download of it is running (sysexits EX_TEMPFAIL).
DOWNLOAD_BUSY_EXIT = 75

# Printed on stdout when a mirror-only model kept its earlier build because
# Mynah's build could not even be asked for (the mirror's manifest does not
# list it, or will not load): nothing was fetched. The app's background
# upgrade counts such a try apart from a real failure (TASK-210 review).
OUTCOME_NOT_ON_MIRROR = "outcome: upgrade-not-on-mirror"
# Printed on stdout when Mynah's build arrived but failed its smoke test on
# this Mac (TASK-210 F1): it was deleted and the earlier build kept (or
# fetched). Not a success: the app's background upgrade backs off as after any
# failed try.
OUTCOME_FAILED_ON_THIS_MAC = "outcome: upgrade-failed-on-this-mac"


def _download_model(spec, hf, *, source: str, mirror_base: str, token, no_fallback: bool,
                    legacy_build: bool, log) -> str:
    """Download one model; return its local path.

    A model whose current weights are Mynah's own build (registry
    `mirror_only`, TASK-210) is fetched from Mynah's default mirror whatever
    the source setting: no other place holds it, and Hugging Face is never
    asked for its name. If that build cannot be had, for any reason (the
    manifest lacks it, the mirror is unreachable, the tarball is corrupt), the
    model's earlier build (the fp16 weights every Mynah before TASK-210
    downloaded, which the engine still runs on) is fetched instead, exactly as
    before: the configured source with its usual HuggingFace fallback. The
    user always ends up with a working model. `legacy_build` skips straight to
    the earlier build (the app's "Try HuggingFace instead?").

    Mynah's build must also pass a smoke test on this Mac right after it
    lands (TASK-210 F1, `_prove_current_build`): only then is the earlier
    build deleted. One that fails is removed and handled like any other
    failure of Mynah's build (the earlier build kept, or fetched), with
    `OUTCOME_FAILED_ON_THIS_MAC` on stdout for the app. Whole weights that
    were never proven (a run stopped before its test) are tested, not fetched
    again.
    """
    from .models import download_from_mirror, legacy_variants, status as model_status
    from .models import MirrorManifestError, MirrorUnlistedError, cleanup_staging

    earlier = legacy_variants(spec)
    if not spec.mirror_only:
        return _download_as_before(spec, hf, source=source, mirror_base=mirror_base,
                                   token=token, no_fallback=no_fallback, log=log)
    from .models import current_whole, is_proven

    default_base = config_mod.DEFAULT_MIRROR_BASE_URL
    mirror_down = None  # the default mirror's manifest would not even load
    nothing_fetched = False  # Mynah's build was not listed, or no manifest
    failed_here = False  # Mynah's build arrived but failed its smoke test
    if not (legacy_build and earlier):
        if current_whole(spec, hf) and not is_proven(spec, hf):
            # Whole but never proven: a run stopped between unpacking and the
            # smoke test, or a test that could not finish. Test what is here
            # instead of fetching 2 GB again (TASK-210 F1).
            print(f"\n==> {spec.id}: Mynah's build {spec.hf_repo} is on this Mac "
                  f"but not yet tested here")
            log(f"==> {spec.id}: {spec.hf_repo} whole but unproven; testing it, no fetch")
            kept = _keep_current_build(spec, hf, log=log)
            if kept is not None:
                return kept
            failed_here = True
        else:
            print(f"\n==> downloading {spec.id} (Mynah's build {spec.hf_repo}, "
                  f"~{spec.approx_gb:.1f} GB) via Mynah's mirror...")
            log(f"==> download {spec.id} ({spec.hf_repo}) mirror-only build, "
                f"mirror={default_base} (source={source or 'official'})")
            try:
                path = download_from_mirror(spec, default_base, hf, log=log)
            except Exception as exc:  # noqa: BLE001 - any failure: fall back
                if not earlier:
                    raise
                if isinstance(exc, MirrorManifestError):
                    mirror_down = exc
                nothing_fetched = isinstance(exc, (MirrorManifestError, MirrorUnlistedError))
                print(f"    Mynah's build is not available ({exc}); downloading the "
                      f"earlier build {earlier[0].hf_repo} instead", file=sys.stderr)
                log(f"mirror-only build failed ({exc}); falling back to {earlier[0].hf_repo}")
            else:
                # Outside the try: a hiccup while tidying up must never send a
                # finished download down the fallback path. The earlier build
                # goes only once this one has run on this Mac (TASK-210 F1).
                if _prove_current_build(spec, hf, log=log):
                    _drop_earlier_build(spec, hf, log=log)
                    return path
                if not earlier:
                    raise RuntimeError(
                        f"{spec.hf_repo} failed its test on this Mac and was removed; "
                        f"see the download log")
                failed_here = True
        if failed_here:
            print(f"    {OUTCOME_FAILED_ON_THIS_MAC}")
        kept = _keep_current_build(spec, hf, log=log)
        if kept is not None:
            cleanup_staging(spec, hf)
            return kept
        old = earlier[0]
        if model_status(old, hf).present:
            # The earlier build is already here and is what the engine runs:
            # nothing to fetch, and the model works. The partial 8-bit tarball
            # stays: no download needs its room, and the next try (the app's
            # background upgrade, a day later) resumes it instead of pulling
            # the whole 2 GB again over a flaky link. A corrupt tarball was
            # already dropped by download_from_mirror.
            print(f"    keeping the earlier build already on this Mac ({old.hf_repo}); "
                  f"the next download tries Mynah's build again", file=sys.stderr)
            log(f"kept the earlier build {old.hf_repo} already on disk; "
                f"partial {spec.hf_repo} tarball kept for the next try")
            if nothing_fetched:
                print(f"    {OUTCOME_NOT_ON_MIRROR}")
            return model_status(old, hf).local_path or ""
        # The earlier build is about to be fetched: the partial 8-bit tarball
        # would only hold disk it needs; the next attempt starts over.
        cleanup_staging(spec, hf)
    else:
        kept = _keep_current_build(spec, hf, log=log)
        if kept is not None:
            return kept
        log(f"--legacy-build: skipping {spec.hf_repo}, fetching {earlier[0].hf_repo}")
    old = earlier[0]
    same_mirror = (mirror_base or "").rstrip("/") == default_base.rstrip("/")
    return _download_as_before(old, hf, source=source, mirror_base=mirror_base, token=token,
                               no_fallback=no_fallback, log=log,
                               mirror_failed=mirror_down if same_mirror else None,
                               label=f"{spec.id} (earlier build {old.hf_repo})")


def _keep_current_build(spec, hf, *, log) -> str | None:
    """`spec`'s current weights are already whole on this Mac: return their
    path, else None.

    A download of a mirror-only model that would fetch its earlier build (the
    8-bit attempt failed, or `--legacy-build`) asks this first. When Mynah's
    build is already here (a "Download again" or a `models download` of every
    needed model while the mirror is down; the app's HuggingFace offer), the
    model works and nothing is fetched: fetching the 4.7 GB fp16 build again
    would bring back exactly what Gin decided should go (2026-11-15). A
    leftover earlier build is deleted while we are here."""
    from .models import status as model_status

    from .models import current_whole

    if not current_whole(spec, hf):
        return None
    # Whole is not enough for Mynah's own build: it must have run here (a
    # smoke test now if it never has; one that fails removes it).
    if not _prove_current_build(spec, hf, log=log):
        return None
    st = model_status(spec, hf)
    if st.serving_repo != spec.hf_repo or not st.local_path:
        return None
    print(f"    keeping Mynah's build already on this Mac ({spec.hf_repo}); "
          f"nothing to fetch", file=sys.stderr)
    log(f"kept {spec.hf_repo} already whole on disk; earlier build not fetched")
    _drop_earlier_build(spec, hf, log=log)
    return st.local_path


def _prove_current_build(spec, hf, *, log) -> bool:
    """Whether `spec`'s current weights are proven to work on this Mac,
    running the smoke test (models/smoke.py) when they never have.

    Only Mynah's own builds (registry `mirror_only`) need proof; anything else
    is trusted as before. A pass is recorded in the cache dir (mark_proven), so
    a later sweep may delete the earlier build. A failure (the model would not
    load, crashed, hung, or said something unrelated to the clip) is logged,
    and the build is DELETED: it must not stand in the way of the earlier one,
    which keeps serving (or is fetched), and the next try downloads it afresh.
    Never raises."""
    from .models import is_proven, mark_proven, remove_current
    from .models import smoke

    if not spec.mirror_only:
        return True
    try:
        if is_proven(spec, hf):
            return True
    except Exception:  # noqa: BLE001 - unreadable: test it again
        pass
    print(f"    testing {spec.hf_repo} on this Mac ({smoke.describe(spec)})...")
    log(f"smoke test: {spec.hf_repo} (timeout {smoke.TIMEOUT_S:.0f} s)")
    try:
        res = smoke.run(spec, hf, log=log)
    except Exception as exc:  # noqa: BLE001 - run() should not raise; belt and braces
        res = smoke.SmokeResult(False, f"test could not run: {exc}")
    if res.ok:
        try:
            mark_proven(spec, hf, detail=res.as_dict())
        except Exception as exc:  # noqa: BLE001
            res = smoke.SmokeResult(False, f"passed, but the proof could not be recorded: {exc}")
        else:
            print(f"    {spec.hf_repo} works on this Mac: {res.detail}")
            log(f"smoke test PASSED: {spec.hf_repo}: {res.detail}; text={res.text!r}")
            return True
    print(f"    Mynah's build {spec.hf_repo} did not work on this Mac ({res.detail}); "
          f"it is removed and the earlier build stays in use", file=sys.stderr)
    log(f"smoke test FAILED: {spec.hf_repo}: {res.detail}; removing it, earlier build kept")
    try:
        remove_current(spec, hf)
    except Exception as exc:  # noqa: BLE001
        # Still unproven, so the earlier build serves and is never deleted.
        log(f"could not remove {spec.hf_repo} after its failed test: {exc}")
    return False


def _sweep_earlier_builds(hf, *, log) -> int:
    """Delete every earlier build whose model's current weights are whole.

    The delete normally follows the download that made them whole, but a
    Cancel (SIGTERM) or a crash between the two, or a delete that failed, would
    leave the earlier build on disk with nothing to retry it: the model reads
    as up to date, so the app never downloads it again. Every `models
    download` run therefore starts with this sweep. Same checks as the delete
    after a download (remove_legacy re-checks that the current weights are
    whole); a model with nothing left over is not touched. Returns bytes
    freed."""
    from .models import registry, status as model_status

    freed = 0
    for spec in registry.all_models():
        if not spec.legacy_repos:
            continue
        try:
            st = model_status(spec, hf)
        except Exception:  # noqa: BLE001 - a sweep never stops a download
            continue
        if st.serving_repo == spec.hf_repo and st.legacy_on_disk_bytes > 0:
            # Never under another run's feet: a download of this model still
            # going (one a quit app left running) does its own delete.
            from .models import DownloadBusyError, download_lock
            try:
                with download_lock(spec.id):
                    freed += _drop_earlier_build(spec, hf, log=log)
            except DownloadBusyError:
                log(f"sweep: {spec.id} is being downloaded by another run; left to it")
    return freed


def _drop_earlier_build(spec, hf, *, log) -> int:
    """Delete `spec`'s earlier build now that its current weights are here.

    Gin's decision (2026-11-15): once the 8-bit Accurate build is downloaded
    AND whole, the old 4.7 GB fp16 cache goes automatically; until then the
    fp16 build keeps serving. Since the TASK-210 review (F1) "whole" also
    means proven: the build passed its smoke test on this Mac
    (`_prove_current_build`). Called right after the current weights arrived
    from the mirror (sha256-verified against the manifest when it lists one)
    and passed that test, and when a download finds them already whole and
    proven (`_keep_current_build`, `_sweep_earlier_builds`); remove_legacy()
    checks again that they are whole and proven on disk and deletes nothing
    otherwise, so a download that fell back to the earlier build (which then
    IS the model) never deletes it, and an uncertain state keeps both builds.

    A meeting engine already running on the fp16 weights is unaffected:
    macOS keeps an unlinked file's data for every process that still has it
    open or mapped, and the engine loads and warms its weights at start. It
    switches to the 8-bit build on its next start (`mynah restart`, a crash,
    the next login); nothing restarts it here, because no hook knows whether
    a meeting is being transcribed right now.

    Never raises: the download succeeded, and an earlier build left behind
    only costs disk (`models remove` still frees it). Returns bytes freed."""
    from .models import remove_legacy

    if not spec.legacy_repos:
        return 0
    try:
        res = remove_legacy(spec, hf)
    except Exception as exc:  # noqa: BLE001 - see docstring
        print(f"    could not delete the earlier build ({exc}); it stays on disk "
              f"until `mynah models remove {spec.id}`", file=sys.stderr)
        log(f"earlier build of {spec.id} not deleted: {exc}")
        return 0
    if not res.removed:
        return 0
    print(f"    deleted the earlier build ({res.path}), freed {_human_bytes(res.freed_bytes)}; "
          f"the engine switches to {spec.hf_repo} on its next start")
    log(f"deleted earlier build of {spec.id}: {res.path}, freed {res.freed_bytes} bytes")
    return res.freed_bytes


def _download_as_before(spec, hf, *, source: str, mirror_base: str, token, no_fallback: bool,
                        log, mirror_failed=None, label: str = "") -> str:
    """The configured source: the mirror (when set) with the HuggingFace
    fallback unless `no_fallback`, else HuggingFace. `mirror_failed` is that
    mirror's error from a moment ago (its manifest would not load): it is not
    asked again."""
    from .models import (GatedModelError, MirrorError, cleanup_staging, download,
                         download_from_mirror)

    use_mirror = source == "mirror" and bool(mirror_base)
    via = " via mirror" if use_mirror else ""
    print(f"\n==> downloading {label or spec.id} ({spec.hf_repo}, ~{spec.approx_gb:.1f} GB){via}...")
    log(f"==> download {spec.id} ({spec.hf_repo}) source={source or 'official'}"
        f"{' mirror=' + mirror_base if via else ''}")
    if not use_mirror:
        return download(spec, hf, token=token if spec.gated else None)
    try:
        if mirror_failed is not None:
            raise mirror_failed
        return download_from_mirror(spec, mirror_base, hf, log=log)
    except MirrorError as mexc:
        if no_fallback:
            # The app drives the HF fallback itself (probe HF reachability,
            # then ask the user) — don't silently try HF here, which on a
            # blocked network just fails again with a confusing "both sources
            # failed".
            log(f"mirror failed ({mexc}); --no-fallback set, not trying HuggingFace")
            raise MirrorError(str(mexc)) from mexc
        print(f"    mirror unavailable ({mexc}); falling back to HuggingFace", file=sys.stderr)
        log(f"mirror failed ({mexc}); falling back to HuggingFace")
        try:
            path = download(spec, hf, token=token if spec.gated else None)
            # The mirror left a partial staging tarball; HF wrote the real
            # cache dir, so drop the now-useless partial.
            cleanup_staging(spec, hf)
            return path
        except GatedModelError:
            raise
        except Exception as hexc:  # noqa: BLE001
            # Both sources failed. Name both — a China user who only sees the
            # bare HF timeout has no idea the mirror was even tried (or how to
            # report it).
            log(f"HuggingFace fallback also failed: {hexc}")
            raise RuntimeError(
                f"both download sources failed:\n"
                f"      mirror {mirror_base}: {mexc}\n"
                f"      HuggingFace ({spec.hf_repo}): {hexc}\n"
                f"      Check your network connection, then retry; "
                f"if the mirror URL is unreachable, report it."
            ) from hexc


def _remove_blocker(spec, cfg) -> tuple[str, str] | None:
    """Why deleting `spec` right now would break something — or None.

    Two distinct hazards, each with its own code so the app can say something
    true about it instead of a generic "can't":

      "required" — an ENABLED instance in config.toml references this model.
        Deleting it parks that role as `failed` on the next boot ("model <id>
        not downloaded"). `models list --json` already publishes the same fact
        as `required: true`, so a well-behaved app never even offers the
        button — this is the backstop for the terminal and for a stale UI.

      "running"  — config no longer references the model, but its engine is
        STILL ALIVE. Instance toggles only take effect on `mynah restart`, so
        "I disabled it" and "the process is gone" are different moments. The
        weights are already mapped, so deletion looks like it worked and then
        the engine dies at its next cold load with nothing to explain why.
        That silent time-bomb is the whole reason this guard exists.
    """
    if cfg:
        from .models import registry
        enabled = cfg.enabled_instances()
        role = registry.needed_models(enabled).get(spec.id)
        if role is not None:
            if any(inst.model == spec.id for inst in enabled):
                return "required", f"referenced by enabled instance '{role}'"
            # A companion (the aligner, TASK-182.09): `needed_by`, not
            # `required`, in the report; same code, the app's "in use" answer fits.
            return "required", f"needed by enabled instance '{role}' (recordings)"
    # Only trust the state file while its supervisor is alive: a stale file left
    # by a crashed supervisor can name PIDs the OS has long since recycled, and
    # refusing on a recycled PID would be an unfixable "can't delete" for the user.
    running, _pid = _supervisor_running()
    if running:
        st = sstate.read()
        for inst in (st.instances if st else []):
            if inst.model == spec.id and sstate.pid_alive(inst.child_pid):
                return "running", (
                    f"instance '{inst.role}' is still serving this model "
                    f"(pid {inst.child_pid}) — run `mynah restart` first")
    return None


def _models_remove(args, cfg, hf) -> int:
    """`mynah models remove <id>` — delete ONE model's weights from the HF cache.

    Deliberately separate from `mynah instance disable`: disabling stops a
    process, removing reclaims disk. They were conflated before, and the app
    promised "frees disk space" for an action that freed none — the only way to
    actually reclaim anything was `uninstall --models`, all five models at once.

    `--partial` deletes only an unfinished download of the current weights
    (never an earlier build the model still runs on, never whole weights), so
    the required/running refusals do not apply to it.

    Exit codes: 0 removed (or already absent), 2 unknown id, 3 refused
    (required/running), 1 the delete itself failed. In --json mode the `error`
    field is the contract; stdout carries the JSON object and nothing else.
    """
    from .models import registry, remove as remove_model, remove_partial, UnsafeCachePath

    json_mode = getattr(args, "json", False)
    force = bool(getattr(args, "force", False))
    partial = bool(getattr(args, "partial", False))

    try:
        spec = registry.get(args.id)
    except KeyError:
        known = [m.id for m in registry.all_models()]
        detail = f"unknown model id '{args.id}' — known ids: {', '.join(known)}"
        if json_mode:
            print(json.dumps({"error": "unknown_model", "detail": detail, "known": known}))
        else:
            _err(detail)
        return 2

    warning = ""
    # --partial (TASK-210) deletes only an unfinished download of the current
    # weights: nothing an engine runs on, so neither hazard applies.
    blocker = None if partial else _remove_blocker(spec, cfg)
    if blocker:
        code, detail = blocker
        if not force:
            if json_mode:
                print(json.dumps({"error": code, "detail": detail}))
            else:
                _err(f"'{spec.id}' is {detail}")
                _err("refusing to delete it. Re-run with --force to delete anyway.")
            return 3
        warning = f"{spec.id} is {detail}"
        if not json_mode:
            # Loud on purpose: --force here is the one path that can leave a
            # working install broken, and it must not read like a footnote.
            print("!" * 72, file=sys.stderr)
            print(f"!! WARNING: {warning}.", file=sys.stderr)
            print("!! Deleting it anyway (--force). That instance will fail to start until",
                  file=sys.stderr)
            print("!! you re-download the model (`mynah models download "
                  f"{spec.id}`) or point", file=sys.stderr)
            print("!! it at a different one.", file=sys.stderr)
            print("!" * 72, file=sys.stderr)

    try:
        res = remove_partial(spec, hf) if partial else remove_model(spec, hf)
    except (UnsafeCachePath, OSError) as exc:
        detail = f"{spec.id}: {exc}"
        if json_mode:
            print(json.dumps({"error": "delete_failed", "detail": detail}))
        else:
            _err(detail)
        return 1

    if not res.removed:
        note = "no unfinished download" if partial else "not present"
        if json_mode:
            print(json.dumps({"removed": None, "freed_bytes": 0, "note": note}))
        else:
            print(f"{spec.id}: {note} — nothing to remove.")
        return 0

    payload = {"removed": spec.id, "freed_bytes": res.freed_bytes, "path": res.path}
    if partial:
        payload["partial"] = True
    if warning:
        payload["warning"] = warning
    if json_mode:
        print(json.dumps(payload))
    else:
        what = f"the unfinished download of {spec.id}" if partial else spec.id
        print(f"removed {what} — freed {_human_bytes(res.freed_bytes)}")
        print(f"  {res.path}")
    return 0


def _runtime_missing(spec) -> str | None:
    """Why `spec`'s engine cannot run in THIS interpreter — or None."""
    if spec.engine == "fireredasr-sherpa":
        import importlib.util
        if importlib.util.find_spec("sherpa_onnx") is None:
            return ("the sherpa-onnx runtime is not installed in this Mynah "
                    "(pip install 'mynah[fire]' / sherpa-onnx)")
    if spec.engine == "fireredasr-mlx":
        import importlib.util
        if importlib.util.find_spec("mlx_audio") is None:
            return ("the mlx-audio runtime is not installed in this Mynah "
                    "(pip install 'mynah[fire-mlx]' / mlx-audio)")
    return None


def _models_use(args, cfg, hf) -> int:
    """`mynah models use <id>` — choose the dictation engine/model.

    Writes engine + model of the `dictation` instance into config.toml
    atomically (config.set_instance_fields); the running supervisor reloads the
    file by itself, exactly like `instance enable|disable`. Refuses a model that
    is not downloaded (the instance would just park on "model not downloaded").

    Exit codes: 0 ok (or already active), 2 unknown / not selectable, 3 refused
    (not downloaded / runtime missing), 1 config trouble.
    """
    from .models import registry, status as model_status

    json_mode = getattr(args, "json", False)

    def fail(code: int, error: str, detail: str, **extra) -> int:
        if json_mode:
            print(json.dumps({"error": error, "detail": detail, **extra}))
        else:
            _err(detail)
        return code

    try:
        spec = registry.get(args.id)
    except KeyError:
        known = [m.id for m in registry.all_models() if registry.is_selectable(m)]
        return fail(2, "unknown_model",
                    f"unknown model id '{args.id}' — selectable ids: {', '.join(known)}",
                    known=known)
    if not registry.is_selectable(spec):
        return fail(2, "not_selectable",
                    f"'{spec.id}' ({spec.role}) cannot be used as the dictation engine")
    if not model_status(spec, hf).present:
        return fail(3, "not_downloaded",
                    f"'{spec.id}' is not downloaded — run `mynah models download {spec.id}` first")
    missing = _runtime_missing(spec)
    if missing:
        return fail(3, "runtime_missing", missing)
    if cfg is None:
        return fail(1, "config", f"no usable config at {paths.config_path()} — run `mynah init`")
    inst = cfg.instance_by_role("dictation")
    if inst is None:
        return fail(1, "config", "config has no 'dictation' instance")

    changed = not (inst.model == spec.id and inst.engine == spec.engine)
    if changed:
        try:
            config_mod.set_instance_fields("dictation", {"engine": spec.engine, "model": spec.id})
        except (config_mod.ConfigError, OSError) as exc:
            return fail(1, "config", str(exc))
    if json_mode:
        print(json.dumps({"active_dictation_model": spec.id, "engine": spec.engine,
                          "changed": changed}))
    elif changed:
        print(f"dictation engine -> {spec.id} ({spec.engine}); the running service reloads the config by itself")
    else:
        print(f"dictation engine already {spec.id}")
    return 0


def _models_tidy(args, cfg) -> int:
    """`mynah models tidy on|off` — casing/punctuation tidy of the dictation instance.

    Same atomic, validated, line-level config edit as `models use`; the running
    supervisor sees the changed spawn signature and restarts that engine.
    """
    json_mode = getattr(args, "json", False)
    want = args.state == "on"

    def fail(error: str, detail: str) -> int:
        if json_mode:
            print(json.dumps({"error": error, "detail": detail}))
        else:
            _err(detail)
        return 1

    if cfg is None:
        return fail("config", f"no usable config at {paths.config_path()} — run `mynah init`")
    inst = cfg.instance_by_role("dictation")
    if inst is None:
        return fail("config", "config has no 'dictation' instance")
    changed = inst.tidy_effective != want or inst.tidy_text is None
    if changed:
        try:
            config_mod.set_instance_fields("dictation", {"tidy_text": want})
        except (config_mod.ConfigError, OSError) as exc:
            return fail("config", str(exc))
    if json_mode:
        print(json.dumps({"tidy_text": want, "changed": changed,
                          "applies_to": inst.engine.startswith("fireredasr")}))
    else:
        note = "" if inst.engine.startswith("fireredasr") else " (only FireRed engines use it)"
        print(f"text tidy {'on' if want else 'off'}{note}")
    return 0


def _models_fallback(args, cfg, hf) -> int:
    """`mynah models fallback <qwen3-asr-0.6b|qwen3-asr-1.7b|off>`.

    Same atomic config edit as `models tidy`. The 1.7B target is served by the
    already-running meeting instance (no second copy is loaded), so it is
    refused unless that model is downloaded and the meeting instance enabled.
    Exit codes: 0 ok, 3 refused (1.7B prerequisites), 1 config trouble.
    """
    from .models import registry, status as model_status

    json_mode = getattr(args, "json", False)
    target = args.target

    def fail(code: int, error: str, detail: str) -> int:
        if json_mode:
            print(json.dumps({"error": error, "detail": detail}))
        else:
            _err(detail)
        return code

    if cfg is None:
        return fail(1, "config", f"no usable config at {paths.config_path()} — run `mynah init`")
    inst = cfg.instance_by_role("dictation")
    if inst is None:
        return fail(1, "config", "config has no 'dictation' instance")
    if target == "qwen3-asr-1.7b":
        if not model_status(registry.get("qwen3-asr-1.7b"), hf).present:
            return fail(3, "not_downloaded",
                        "qwen3-asr-1.7b is not downloaded — run `mynah models download qwen3-asr-1.7b` first")
        meeting = cfg.instance_by_role("meeting")
        if meeting is None or not meeting.enabled:
            return fail(3, "meeting_disabled",
                        "the 1.7B fallback is answered by the meeting instance, which is not enabled — "
                        "run `mynah instance enable meeting` first")
    changed = inst.fallback_effective != target or inst.fallback != target
    if changed:
        try:
            config_mod.set_instance_fields("dictation", {"fallback": target})
        except (config_mod.ConfigError, OSError) as exc:
            return fail(1, "config", str(exc))
    applies = inst.engine.startswith("fireredasr")
    if json_mode:
        print(json.dumps({"dictation_fallback": target, "changed": changed, "applies_to": applies}))
    else:
        note = "" if applies else " (only FireRed engines use it)"
        print(f"fallback -> {target}{note}")
    return 0


def _human_bytes(n: int) -> str:
    # Deleting a half-finished download is a normal reason to run this, and
    # "freed 0.00 GB" reads like nothing happened. Scale to the number's size.
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= size:
            return f"{n / size:.2f} {unit}"
    return f"{n} bytes"


def _select_download_specs(args, cfg):
    from .models import registry
    if args.all:
        # skip gated by default unless explicitly named / diarization enabled
        want_gated = bool(cfg and cfg.diarization.enabled)
        return [s for s in registry.all_models()
                if not s.advanced and (want_gated or not s.gated)]
    if args.role:
        return registry.by_role(args.role)
    if args.id:
        try:
            return [registry.get(args.id)]
        except KeyError as exc:
            _err(str(exc))
            return []
    # default: what the enabled instances need (their models, then companions
    # such as the meeting instance's aligner) — the models `needed_by` names.
    if cfg:
        seen = []
        for model_id in registry.needed_models(cfg.enabled_instances()):
            try:
                seen.append(registry.get(model_id))
            except KeyError:
                pass
        return seen
    return []


def cmd_licenses(args) -> int:
    """Third-party Python-dependency license inventory (legal compliance).

    Enumerates the INSTALLED distributions of THIS interpreter — so run it with
    the interpreter whose deps you want inventoried (the pkg build runs it with
    the staged interpreter, capturing exactly the bundled set).
    """
    if args.licenses_cmd == "thirdparty":
        from . import licenses as lic_mod
        records = lic_mod.build_inventory()
        out = getattr(args, "out", None)
        if out:
            dest = Path(out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(lic_mod.render(records), encoding="utf-8")
            print(dest)
        else:
            sys.stdout.write(lic_mod.render(records))
        # The audit summary goes to stderr so it surfaces in build logs without
        # polluting stdout (which carries the file path / the rendered file).
        if getattr(args, "audit", False):
            sys.stderr.write("\n" + lic_mod.render_summary(records))
        return 0
    _err("usage: mynah licenses thirdparty [--out FILE] [--audit]")
    return 64


def cmd_instance(args) -> int:
    """Toggle an [[instances]] block's `enabled` flag (mynah instance enable|disable).

    The config file carries comments, the api key and multi-line prompts, so a
    TOML re-render would destroy user content — instead do a line-oriented edit
    that touches ONLY the `enabled` line inside the matching block, inserting
    one if absent (the dataclass default is enabled=True, so absence means
    enabled). The edited text is validated with tomllib BEFORE it replaces the
    file, so a failed edit can never leave a broken config behind.
    """
    import re
    import tomllib

    want = bool(args.enable)
    value = "true" if want else "false"
    p = paths.config_path()
    if not p.exists():
        _err(f"no config at {p} — run `mynah init` first")
        return 3
    original = p.read_text(encoding="utf-8")
    try:
        data = tomllib.loads(original)
    except tomllib.TOMLDecodeError as exc:
        _err(f"config does not parse: {exc}")
        return 1

    roles = [raw.get("role", "?") for raw in data.get("instances", [])]
    if args.role not in roles:
        _err(f"no instance with role '{args.role}' (available: {', '.join(roles) or 'none'})")
        return 2
    idx = roles.index(args.role)

    # Locate the idx-th [[instances]] block: its header line up to the next
    # table header (or EOF). tomllib preserves array-of-tables source order,
    # so block N in the text is instances[N] in the parsed data.
    lines = original.splitlines(keepends=True)
    header_re = re.compile(r"^\s*\[\[instances\]\]\s*(#.*)?$")
    starts = [i for i, ln in enumerate(lines) if header_re.match(ln)]
    if idx >= len(starts):
        _err("could not locate the [[instances]] block — edit config.toml manually")
        return 1
    start = starts[idx]
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if re.match(r"^\s*\[", lines[i]):
            end = i
            break

    enabled_re = re.compile(r"^(\s*enabled\s*=\s*)(true|false)")
    for i in range(start + 1, end):
        if enabled_re.match(lines[i]):
            lines[i] = enabled_re.sub(rf"\g<1>{value}", lines[i], count=1)
            break
    else:
        # No `enabled` line in the block — append one after its last non-blank
        # line so the blank line separating blocks survives.
        j = end
        while j > start + 1 and lines[j - 1].strip() == "":
            j -= 1
        lines.insert(j, f"enabled = {value}\n")
    new_text = "".join(lines)

    # verify BEFORE writing: must still parse, and the target must reflect the
    # new state — otherwise keep the original file untouched.
    try:
        check = tomllib.loads(new_text)
        ok = check["instances"][idx].get("enabled", True) is want
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        # No rollback: nothing has been written yet — the edit lives entirely in
        # `new_text`. The old "restore the original" line was pure risk with no
        # upside, because rewriting the file was itself another truncate+write
        # (a window in which a concurrent reader sees an empty config — the very
        # failure mode of the 2026-08-18 incident).
        _err("edit produced an invalid config; nothing was written")
        return 1
    paths.atomic_write_text(p, new_text, mode=0o600)
    print(f"instance '{args.role}': enabled = {value}")
    return 0


def cmd_transcribe(args) -> int:
    cfg = _require_config()
    from .meetings import transcribe_file
    try:
        result = transcribe_file(
            cfg, args.audio,
            role=args.role,
            context=args.context,
            diarize=args.diarize,
            output_format=args.format,
            output_dir=args.output_dir,
            clean=args.clean,
            summary=args.summary,
        )
    except Exception as exc:  # noqa: BLE001
        _err(str(exc))
        return 1
    if args.output_dir and not result.output_files:
        outp = Path(args.output_dir).expanduser() / (Path(args.audio).stem + f".{args.format}")
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(result.text, encoding="utf-8")
        print(f"wrote {outp}")
    else:
        sys.stdout.write(result.text if result.text.endswith("\n") else result.text + "\n")
    if result.output_files:
        print("files: " + ", ".join(result.output_files), file=sys.stderr)
    return 0


def cmd_clean(args) -> int:
    cfg = _require_config()
    from .cleanup import get_cleaner
    text = sys.stdin.read() if args.input == "-" else Path(args.input).expanduser().read_text(encoding="utf-8")
    cleaner = get_cleaner(cfg.cleanup)
    if not cleaner.available():
        _err(f"cleanup backend '{cfg.cleanup.backend}' not reachable at {cfg.cleanup.endpoint}")
        return 1
    out = cleaner.clean(text, mode="summary" if args.summary else "cleanup")
    if args.output:
        Path(args.output).expanduser().write_text(out, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        sys.stdout.write(out + ("\n" if not out.endswith("\n") else ""))
    return 0


def cmd_doctor(args) -> int:
    if getattr(args, "json", False):
        # Must always print valid JSON (the app decodes it); degrade an
        # unexpected crash to a FAIL report in the same {checks, overall} shape.
        try:
            report = appapi.doctor_report()
        except Exception as exc:  # noqa: BLE001
            report = {
                "checks": [{"level": doctor.FAIL, "name": "doctor",
                            "detail": f"doctor crashed: {type(exc).__name__}: {exc}"}],
                "overall": doctor.FAIL,
            }
        print(json.dumps(report))
        return 1 if report["overall"] == doctor.FAIL else 0
    checks = doctor.run_checks()
    for c in checks:
        print(f"  {_SYM.get(c.level, '?')} {c.level:4s} {c.name:24s} {c.detail}")
    overall = doctor.summarize(checks)
    print(f"\noverall: {_SYM.get(overall)} {overall}")
    return 1 if overall == doctor.FAIL else 0


def cmd_version(args) -> int:
    """Version + backend-contract handshake payload (see D2)."""
    info = appapi.version_info()
    if getattr(args, "json", False):
        print(json.dumps(info))
    else:
        print(f"{info['name']} {info['version']}  (backend_api {info['backend_api']})")
    return 0


def cmd_uninstall(args) -> int:
    """Remove the backend's runtime + (optionally) downloaded models.

    Stops the service, removes the launchd agent, and deletes the runtime home
    (~/.mynah: config, logs, run-state). With --models it also deletes the
    registry models from the HF cache. It does NOT delete the app's Library
    (voice + transcripts live in the app's Application Support, handled app-side)
    nor the Python package/venv it is running from (a process can't reliably
    delete its own interpreter — printed as a manual follow-up instead).
    """
    removed: list[str] = []
    errors: list[str] = []
    json_mode = getattr(args, "json", False)

    # 1. stop the service (best-effort) and remove the launchd agent.
    #    In --json mode, swallow cmd_down's human stdout so the ONLY thing on
    #    stdout is the JSON payload the app parses.
    def _stop() -> None:
        try:
            cmd_down(args)
        except SystemExit:
            pass
        except Exception as exc:  # noqa: BLE001
            errors.append(f"stop: {exc}")

    if json_mode:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            _stop()
    else:
        _stop()
    if launchd.is_installed():
        try:
            launchd.uninstall()
            removed.append(str(launchd.plist_path()))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"launchd: {exc}")

    # 2. optionally delete downloaded models from the HF cache
    if args.models:
        from .models import legacy_variants, registry
        cfg = _optional_config()
        hf = cfg.hf_home() if cfg else paths.default_hf_home()
        for spec in registry.all_models():
            # The model's own cache dir and any legacy one (TASK-210).
            for variant in (spec, *legacy_variants(spec)):
                cdir = hf / "hub" / ("models--" + variant.hf_repo.replace("/", "--"))
                if cdir.exists():
                    try:
                        import shutil
                        shutil.rmtree(cdir)
                        removed.append(str(cdir))
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"model {spec.id}: {exc}")

    # 3. delete the runtime home (~/.mynah): config, logs, run-state
    home = paths.home()
    if home.exists():
        try:
            import shutil
            shutil.rmtree(home)
            removed.append(str(home))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"home: {exc}")

    venv_hint = str(Path(sys.executable).parent.parent)
    if getattr(args, "json", False):
        print(json.dumps({"removed": removed, "errors": errors, "venv_hint": venv_hint}))
    else:
        for r in removed:
            print(f"  removed {r}")
        for e in errors:
            _err(e)
        print(f"\nDone. The Python package/venv remains at:\n  {venv_hint}")
        print("Remove it manually (e.g. `uv tool uninstall mynah` or delete the venv) to fully uninstall.")
    return 1 if errors else 0


def cmd_install_launchd(args) -> int:
    _require_config()
    # A supervisor of ANY provenance (detached `mynah up`, an older launchd
    # job) must be fully gone before the new job bootstraps, or the two
    # generations fight over the engine ports (the first-run EADDRINUSE
    # storm). The old guard only ran when NO plist existed — exactly backwards
    # for reinstalls.
    if launchd.is_installed():
        launchd.plist.bootout()  # stops a launchd-managed one; harmless otherwise
    running, pid = _supervisor_running()
    if not running:
        # supervisor.json can miss a live supervisor (pre-first-persist
        # startup, mid-shutdown after state clear) — the flock is the
        # authority, so consult its holder as the fallback signal.
        from .supervisor.manager import read_lock_holder
        holder = read_lock_holder()
        if holder:
            running, pid = True, holder
    if running:
        print("Stopping running supervisor before installing launchd...")
        _stop_supervisor_pid(pid)
    p = launchd.install()
    print(f"installed + loaded: {p}")
    print("The service will start now and at every login. `mynah status` to verify.")
    return 0


def cmd_btm_refile(args) -> int:
    # Spawned detached by install-launchd (TASK-254); see launchd.plist.btm_refile.
    launchd.plist.btm_refile()
    return 0


def cmd_uninstall_launchd(args) -> int:
    launchd.uninstall()
    print("launchd agent unloaded + removed.")
    return 0


def cmd_rotate_key(args) -> int:
    # Deliberately does NOT go through _require_config(): a blank/missing
    # [server].api_key is exactly the state this command REPAIRS, and load()
    # now (correctly) refuses to return such a config. Only the file's
    # existence and its api_key line matter here.
    if not config_mod.exists():
        _err("no config found — run `mynah init` first")
        return 2
    from .keygen import new_api_key
    key = new_api_key()
    # rewrite config preserving everything else: simplest safe path is regenerate default
    # but we must keep user edits -> do a targeted text replace of the api_key line.
    p = paths.config_path()
    text = p.read_text(encoding="utf-8")
    import re
    new_text, n = re.subn(r'(?m)^(\s*api_key\s*=\s*)".*"', rf'\1"{key}"', text, count=1)
    if n == 0:
        _err("could not find api_key line to rotate; edit config.toml manually")
        return 1
    paths.atomic_write_text(p, new_text, mode=0o600)
    print(f"new api key: {key}")
    print("Update VoiceInk / MacWhisper, then `mynah restart`.")
    return 0


def cmd_config_repair(args) -> int:
    """Rebuild an unusable config.toml, keeping the api key in use (TASK-204).

    The app's Health "Make a new settings file" calls `mynah config repair --json`.
    Unlike `init`, this never prints the key — only whether it was kept and
    where it came from. Exit 0 when the config is usable afterwards (repaired,
    created, or already fine), 1 when the repair failed.
    """
    from . import config_repair
    res = config_repair.repair()
    if getattr(args, "json", False):
        print(json.dumps(res))
        return 0 if res["ok"] else 1
    if not res["ok"]:
        _err(f"repair failed: {res['error']}")
        return 1
    if res["action"] == "none":
        print(f"config at {res['config_path']} loads fine — nothing to repair.")
        return 0
    if res["moved_to"]:
        print(f"moved the unreadable config aside: {res['moved_to']}")
    print(f"wrote a fresh default config: {res['config_path']}")
    if res["key_kept"]:
        where = {"supervisor": "the running service", "broken_file": "the old file"}
        print(f"kept the api key in use (from {where.get(res['source'], res['source'])}); "
              f"your apps keep working.")
    else:
        print("could not recover the old api key — a NEW one was minted. "
              "Copy it from config.toml into VoiceInk / MacWhisper.")
    if res["settings_reset"]:
        # No restart: the running service reloads config.toml on its own.
        print("all other settings are back to their defaults, and the running service "
              "picks that up by itself within seconds"
              + (f" — your old settings are in {res['moved_to']}." if res["moved_to"] else "."))
    return 0


def cmd_supervise(args) -> int:
    from .supervisor import supervise
    try:
        return supervise()
    except (config_mod.ConfigError, FileNotFoundError) as exc:
        # Belt and braces — as of 2026-08-20 `supervise()` handles an unusable
        # config itself, by coming up DEGRADED: zero engines, the reason written
        # to run/supervisor.json, self-healing on the next tick. Exiting here is
        # what used to happen, and it was wrong: launchd respawned us every ~10s
        # while we died before ever writing the state file the app reads, so the
        # user got an endless spinner and no reason at all (DECISIONS §18).
        # If a config error still reaches this line it is a bug in that path;
        # say so plainly rather than tracebacking at the user.
        _err(str(exc))
        return 1


# ----------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROJECT, description=f"{DISPLAY_NAME} — local voice backend")
    p.add_argument("--version", action="version", version=f"{DISPLAY_NAME} {__version__}")
    sub = p.add_subparsers(dest="cmd")

    sp = sub.add_parser("init", help="create config + api key")
    sp.add_argument("--force", action="store_true", help="overwrite existing config")
    sp.set_defaults(func=cmd_init)

    for name, fn, help_ in (
        ("up", cmd_up, "start the service"),
        ("down", cmd_down, "stop the service"),
        ("restart", cmd_restart, "restart the service"),
        ("status", cmd_status, "show service + instance status"),
    ):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(func=fn)

    s = sub.add_parser("logs", help="tail logs")
    s.add_argument("--role", choices=["dictation", "meeting", "supervisor"], default=None)
    s.add_argument("-f", "--follow", action="store_true")
    s.add_argument("-n", "--lines", type=int, default=40)
    s.set_defaults(func=cmd_logs)

    s = sub.add_parser("models", help="list/download/remove models")
    s.add_argument("--json", action="store_true", help="machine-readable output (list/status)")
    msub = s.add_subparsers(dest="models_cmd")
    ls = msub.add_parser("list", help="list registry + cache status")
    ls.add_argument("--json", action="store_true", help="machine-readable output")
    st = msub.add_parser("status", help="alias of list")
    st.add_argument("--json", action="store_true", help="machine-readable output")
    d = msub.add_parser("download", help="download models")
    d.add_argument("id", nargs="?", help="a registry id")
    d.add_argument("--role", choices=["dictation", "meeting", "aligner", "diarize"])
    d.add_argument("--all", action="store_true", help="all non-gated (+gated if diarization enabled)")
    d.add_argument("--no-fallback", action="store_true",
                   help="mirror only — do NOT auto-fall back to HuggingFace on failure "
                        "(the app orchestrates the HF fallback itself, gated on a reachability probe)")
    d.add_argument("--legacy-build", action="store_true",
                   help="for a model whose current weights only Mynah's mirror has (e.g. "
                        "qwen3-asr-1.7b), fetch its earlier build (Qwen/Qwen3-ASR-1.7B, fp16) "
                        "through the configured source instead; other models are unaffected")
    rm = msub.add_parser("remove", help="delete ONE downloaded model from the HF cache "
                                        "(disabling an instance does NOT free disk)")
    rm.add_argument("id", help="a registry id (see `mynah models list`)")
    # default=SUPPRESS, unlike its siblings, so `models --json remove X` works too.
    # A subparser's ordinary default OVERWRITES the parent's parsed value, which
    # on a read-only command is a cosmetic annoyance — here it would mean a
    # DESTRUCTIVE command silently running in human mode while the caller waits
    # for JSON on stdout, sees prose, and concludes the delete failed.
    rm.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                    help="machine-readable output")
    rm.add_argument("--force", action="store_true",
                    help="delete even if an enabled instance still references the model, "
                         "or its engine is still running (that role will fail to start)")
    rm.add_argument("--partial", action="store_true",
                    help="delete only an unfinished download of the model's current weights; "
                         "an earlier build it still runs on (e.g. qwen3-asr-1.7b's fp16 one) "
                         "stays, and whole current weights are left alone")
    us = msub.add_parser("use", help="choose the dictation engine/model (must be downloaded)")
    us.add_argument("id", help="a selectable registry id (see `mynah models list --json`)")
    us.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                    help="machine-readable output")
    td = msub.add_parser("tidy", help="turn FireRed casing/punctuation tidy (整理大小写与标点) on or off")
    td.add_argument("state", choices=("on", "off"))
    td.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                    help="machine-readable output")
    fb = msub.add_parser("fallback", help="choose who answers when FireRed returns empty/errors")
    fb.add_argument("target", choices=("qwen3-asr-0.6b", "qwen3-asr-1.7b", "off"))
    fb.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                    help="machine-readable output")
    pr = msub.add_parser("probe-hf", help="probe HuggingFace reachability from THIS process's env")
    pr.add_argument("--repo", default=None, help="repo to probe (default: the enhance model)")
    pr.add_argument("--json", action="store_true", help="machine-readable output")
    nt = msub.add_parser("notices",
                         help="emit third-party model redistribution NOTICES.txt (+ license texts)")
    nt.add_argument("--dir", default=None,
                    help="write NOTICES.txt + the vendored license texts into this dir "
                         "(default: print NOTICES.txt to stdout)")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("licenses", help="third-party dependency license inventory")
    lsub = s.add_subparsers(dest="licenses_cmd", required=True)
    tp = lsub.add_parser("thirdparty",
                         help="emit THIRD-PARTY-LICENSES.txt for the bundled Python deps "
                              "(inventories THIS interpreter's installed distributions)")
    tp.add_argument("--out", default=None,
                    help="write THIRD-PARTY-LICENSES.txt here (default: print to stdout)")
    tp.add_argument("--audit", action="store_true",
                    help="also print a family summary + copyleft/unknown flags to stderr")
    s.set_defaults(func=cmd_licenses)

    s = sub.add_parser("instance", help="enable/disable a configured instance")
    isub = s.add_subparsers(dest="instance_cmd", required=True)
    for name, want in (("enable", True), ("disable", False)):
        # Not "takes effect on `mynah restart`" any more: since the supervisor
        # re-reads config.toml every ~5s (DECISIONS §17/§19) a running service
        # picks this up by itself — including from a service standing by with
        # zero engines because everything was disabled.
        i = isub.add_parser(name, help=f"{name} an instance (a running service picks it up in ~5s)")
        i.add_argument("role", help="instance role, e.g. dictation | meeting | enhance")
        i.set_defaults(func=cmd_instance, enable=want)

    s = sub.add_parser("transcribe", help="transcribe a file")
    s.add_argument("audio")
    s.add_argument("--role", default="meeting", help="which instance/model (default meeting)")
    s.add_argument("--context", default=None, help="domain vocab/hotwords to bias recognition")
    s.add_argument("--diarize", action="store_true", help="speaker labels (offline CLI path)")
    s.add_argument("-f", "--format", default="txt", choices=["txt", "srt", "vtt", "json", "tsv"])
    s.add_argument("-o", "--output-dir", default=None)
    s.add_argument("--clean", action="store_true", help="pipe through cleanup LLM")
    s.add_argument("--summary", action="store_true", help="produce minutes via cleanup LLM")
    s.set_defaults(func=cmd_transcribe)

    s = sub.add_parser("clean", help="run cleanup LLM on a text file or stdin")
    s.add_argument("input", help="text file, or - for stdin")
    s.add_argument("-o", "--output", default=None)
    s.add_argument("--summary", action="store_true")
    s.set_defaults(func=cmd_clean)

    s = sub.add_parser("doctor", help="preflight checks")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("version", help="version + backend-contract handshake")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    s.set_defaults(func=cmd_version)

    s = sub.add_parser("uninstall", help="remove backend runtime (config/logs/launchd); --models also deletes weights")
    s.add_argument("--models", action="store_true", help="also delete downloaded models from the HF cache")
    s.add_argument("--yes", action="store_true", help="do not prompt (reserved; uninstall is non-interactive)")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    s.set_defaults(func=cmd_uninstall)

    s = sub.add_parser("install-launchd", help="auto-start at login")
    s.set_defaults(func=cmd_install_launchd)
    s = sub.add_parser("uninstall-launchd", help="remove launchd agent")
    s.set_defaults(func=cmd_uninstall_launchd)

    s = sub.add_parser("rotate-key", help="generate a new api key")
    s.set_defaults(func=cmd_rotate_key)

    s = sub.add_parser("config", help="repair the config file")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    csub = s.add_subparsers(dest="config_cmd", required=True)
    cr = csub.add_parser("repair", help="rebuild an unreadable config.toml, keeping the api key in use "
                                        "(the old file is kept as config.toml.broken-<time>)")
    cr.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                    help="machine-readable output (never contains the key)")
    cr.set_defaults(func=cmd_config_repair)

    s = sub.add_parser("_supervise", help=argparse.SUPPRESS)
    s.set_defaults(func=cmd_supervise)
    s = sub.add_parser("_btm-refile", help=argparse.SUPPRESS)
    s.set_defaults(func=cmd_btm_refile)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
