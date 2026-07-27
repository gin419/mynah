"""Preflight checks. Each returns (level, message): level in PASS/WARN/FAIL."""
from __future__ import annotations

import platform
import socket
import sys
from dataclasses import dataclass

from . import config as config_mod
from . import paths
from . import toolprobe
from .models import registry, status as model_status, free_disk_bytes

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class Check:
    level: str
    name: str
    detail: str


def _port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def _guarded(checks: list[Check], name: str, body) -> None:
    """Run one check body; a crash becomes a FAIL entry instead of a traceback.

    `mynah doctor --json` feeds the app — a single check blowing up on an
    unexpected machine state (fresh account, odd permissions) must degrade to
    one failed row, never kill the whole report.
    """
    try:
        body()
    except Exception as exc:  # noqa: BLE001
        checks.append(Check(FAIL, name, f"check crashed: {type(exc).__name__}: {exc}"))


def run_checks() -> list[Check]:
    checks: list[Check] = []

    # 1. Apple Silicon
    if platform.machine() == "arm64":
        checks.append(Check(PASS, "Apple Silicon", platform.machine()))
    else:
        checks.append(Check(FAIL, "Apple Silicon", f"{platform.machine()} — MLX needs Metal/arm64"))

    # 2. Python version (must be <3.14 for MLX/pyannote wheels)
    v = sys.version_info
    if (v.major, v.minor) in ((3, 11), (3, 12), (3, 13)):
        checks.append(Check(PASS, "Python", f"{v.major}.{v.minor}.{v.micro}"))
    elif (v.major, v.minor) >= (3, 14):
        checks.append(Check(FAIL, "Python",
                            f"{v.major}.{v.minor} too new — reinstall with `uv tool install --python 3.12`"))
    else:
        checks.append(Check(WARN, "Python", f"{v.major}.{v.minor} — 3.12 recommended"))

    # 3. engine + deps importable
    for mod, label in (("mlx_qwen3_asr", "mlx-qwen3-asr"), ("mlx", "mlx"),
                       ("huggingface_hub", "huggingface_hub"), ("httpx", "httpx")):
        checks.append(_import_check(mod, label))

    # 4. ffmpeg — verified by EXECUTING it, not by `shutil.which`. A file on
    # PATH is not a working tool (wrong arch under Rosetta, dangling symlink,
    # quarantine all satisfy `which` and fail at transcode time), and a wrong
    # answer here tells a user who already HAS ffmpeg to go install ffmpeg.
    # Caveat this report cannot escape: it describes the environment of
    # whichever process ran `doctor`. The authoritative reading is the engine's
    # own — GET /mynah/env on the serving port (see _engine_serve).
    ff = toolprobe.probe_ffmpeg()
    checks.append(Check(PASS if ff.ok else WARN, "ffmpeg", ff.detail))

    # config-dependent checks
    if not config_mod.exists():
        checks.append(Check(WARN, "config", "no config yet — run `mynah init`"))
        return checks

    try:
        cfg = config_mod.load()
    except Exception as exc:  # noqa: BLE001 — a corrupt config must not traceback
        checks.append(Check(FAIL, "config", f"config does not load: {exc}"))
        return checks

    hf = cfg.hf_home()
    missing_bytes = [0]          # list so the closures below can accumulate into it
    models_check_ok = [False]    # set True only when check_models ran to completion

    # 5. ports — PASS if free, healthily served, or held by our own instance
    # mid-boot. Only a listener the running supervisor doesn't account for is
    # a real conflict — a warming engine (or the meeting relay, which binds
    # its public port while the upstream engine loads) used to be mislabeled
    # "another process", scaring first-run users during normal startup.
    def check_ports() -> None:
        from .backends import get_backend
        from .supervisor import state as sstate
        from .supervisor.instance import listener_pids
        from .supervisor.manager import _is_engine_process, _pid_command
        st = sstate.read()
        # Identity, not just existence: supervisor.json outlives a crash and
        # its pid can be recycled by an unrelated process — only trust it when
        # that pid is actually running our supervisor entrypoint.
        sup = st if (st and sstate.pid_alive(st.pid)
                     and "_supervise" in _pid_command(st.pid)) else None
        for inst in cfg.enabled_instances():
            base = cfg.base_url(inst)
            if get_backend(inst.engine).health(base, cfg.server.api_key, timeout=2.0):
                checks.append(Check(PASS, f"port {inst.port} ({inst.role})", "served by mynah (healthy)"))
            elif _port_free(inst.port):
                checks.append(Check(PASS, f"port {inst.port} ({inst.role})", "free"))
            else:
                own = sup and next((i for i in sup.instances if i.port == inst.port), None)
                pids = listener_pids(inst.port)
                # "held by mynah" needs BOTH the supervisor's account of the
                # role AND the listener actually being ours (recorded child,
                # our relay, or an engine-shaped process) — a foreign app
                # squatting during the pre-boot window must stay a WARN.
                ours = (not pids) or (own is not None and own.child_pid in pids) \
                    or any(_is_engine_process(p) for p in pids)
                if own is not None and own.status not in ("failed", "stopped") and ours:
                    checks.append(Check(PASS, f"port {inst.port} ({inst.role})",
                                        "held by mynah (engine starting)"))
                else:
                    checks.append(Check(WARN, f"port {inst.port} ({inst.role})",
                                        "in use by another process (not mynah)"))
    _guarded(checks, "ports", check_ports)

    # 6. models — sized, deliberately NOT reported as per-model check rows.
    #
    # A model that is not on disk is not a fault: either it has not been
    # downloaded yet, or the user chose not to install it. Amber means "this
    # needs your attention", and neither of those does — a not-yet-downloaded
    # model is the *download* surface's business (`mynah models list`, the
    # wizard, the Models section), and a declined one is nobody's. Emitting
    # `WARN model qwen3-asr-0.6b` painted the health panel amber for exactly
    # the two states where nothing is wrong, which is the same cry-wolf bug the
    # wizard's false "not downloaded" red rows were (Gin, on-device 2026-07-27).
    #
    # Note the declined case never reached here anyway — `enabled_instances()`
    # filters it out, so an opt-out was already invisible to doctor. What this
    # removes is the amber for "haven't downloaded it yet".
    #
    # Nothing is lost: the byte total still feeds the disk check below (which
    # now states the remaining download at PASS level, and still FAILs when the
    # disk genuinely cannot hold it), per-model presence is one command away in
    # `mynah models list --json` — which the app's diagnostics bundle already
    # collects alongside doctor.json — and whether an engine can actually serve
    # is answered by the supervisor/engine rows, not by a weights-on-disk check.
    def check_models() -> None:
        for inst in cfg.enabled_instances():
            spec = registry.get(inst.model)
            if not model_status(spec, hf).present:
                missing_bytes[0] += spec.approx_bytes
        models_check_ok[0] = True
    _guarded(checks, "models", check_models)

    # 7. cleanup endpoint
    def check_cleanup() -> None:
        from .cleanup import get_cleaner
        ok = get_cleaner(cfg.cleanup).available()
        checks.append(Check(PASS if ok else WARN, f"cleanup ({cfg.cleanup.backend})",
                            cfg.cleanup.endpoint + (" reachable" if ok else " NOT reachable (optional)")))
    if cfg.cleanup.backend != "none":
        _guarded(checks, "cleanup", check_cleanup)

    # 8. diarization gate
    def check_diarization() -> None:
        from .models import resolve_token
        tok = resolve_token(cfg.diarization.token or None)
        checks.append(Check(PASS if tok else WARN, "diarization token",
                            "token found" if tok else "no HF/pyannote token — accept gated model + set token"))
    if cfg.diarization.enabled:
        _guarded(checks, "diarization", check_diarization)

    # 9. disk
    def check_disk() -> None:
        free = free_disk_bytes(hf)
        if not models_check_ok[0]:
            # check_models crashed partway: missing_bytes is a PARTIAL total,
            # and PASSing free space against it would be a lie.
            checks.append(Check(WARN, "disk",
                                f"{free/1e9:.0f} GB free; cannot size missing models — models check failed"))
        elif free < missing_bytes[0]:
            checks.append(Check(FAIL, "disk",
                                f"{free/1e9:.0f} GB free < ~{missing_bytes[0]/1e9:.0f} GB needed for missing models"))
        elif missing_bytes[0]:
            # Says what is still to come WITHOUT calling it a problem — this is
            # where the per-model WARN rows went (see check_models). PASS: the
            # disk can hold it, so there is nothing for the user to act on here.
            checks.append(Check(PASS, "disk",
                                f"{free/1e9:.0f} GB free · ~{missing_bytes[0]/1e9:.1f} GB still to download"
                                " (`mynah models list`)"))
        else:
            checks.append(Check(PASS, "disk", f"{free/1e9:.0f} GB free"))
    _guarded(checks, "disk", check_disk)

    return checks


def _import_check(mod: str, label: str) -> Check:
    import importlib.util
    spec = importlib.util.find_spec(mod)
    return Check(PASS if spec else FAIL, label, "importable" if spec else "NOT installed")


def summarize(checks: list[Check]) -> str:
    return FAIL if any(c.level == FAIL for c in checks) else (
        WARN if any(c.level == WARN for c in checks) else PASS)
