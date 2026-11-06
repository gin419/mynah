"""Preflight checks. Each returns (level, message): level in PASS/WARN/FAIL.

House rule for everything in this file (learned the hard way, three times):
**a check may only report on what the user actually opted into.** Amber means
"this needs your attention" — something the user declined needs nothing, and a
report that says otherwise trains people to ignore the health panel.

So when adding a check, don't stop at "which config flag turns this on"; ask
whether a *more specific* opt-out sits underneath it. A feature flag says the
user wants the feature; the `[[instances]]` block that has to serve it says
whether the machinery for it exists at all, and the narrower answer wins.
`check_ports`/`check_models` obey this through `cfg.enabled_instances()`;
`check_cleanup` didn't — `backend != "none"` alone probed an endpoint served by
an instance the user had switched off, so everyone who declined the Enhance
model got a permanent "NOT reachable" warning (Gin, on-device 2026-08-01).
"""
from __future__ import annotations

import ipaddress
import platform
import socket
import sys
from dataclasses import dataclass
from urllib.parse import urlsplit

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


def _is_local_host(cfg: config_mod.Config, host: str) -> bool:
    """Would a listener of ours answer at `host`? (loopback, unspecified, or our bind address)"""
    if host in ("", "localhost") or host.endswith(".localhost"):
        return True
    if host == (cfg.server.host or "").strip().lower():
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False          # a real name (lan.local, some-box, a domain) — not us
    return ip.is_loopback or ip.is_unspecified


def managed_instance_for(cfg: config_mod.Config, endpoint: str) -> config_mod.InstanceCfg | None:
    """The configured instance that is supposed to serve `endpoint`, if any.

    Matching is host+port, deliberately not role or model: an endpoint is "ours"
    exactly when a `[[instances]]` block claims that address, whether or not that
    block is enabled — the caller decides what a disabled owner means.

    Returns None for anything we don't run: another host, a name we can't prove
    is us, or a local port no instance claims (LM Studio on :1234, a hand-rolled
    llama.cpp, a colleague's box). Those stay fully checked — the user is running
    that service on purpose, so it being down is a real finding.

    The two ways this can be wrong, and why the asymmetry is deliberate:
      * missing an owner (odd spelling of localhost, an alias hostname) →
        the endpoint is merely checked as if external: at worst one WARN too
        many, which is the behaviour we already had;
      * claiming one wrongly (a foreign service squatting the exact port of a
        DISABLED instance, e.g. LM Studio moved onto :8767) → the row goes
        silent. Narrow, and that port is mynah's by configuration anyway.
    Erring toward "external" therefore costs noise; erring the other way costs
    a missed outage, so ambiguity resolves to external.
    """
    try:
        u = urlsplit(endpoint if "//" in endpoint else "//" + endpoint)
        host = (u.hostname or "").lower()
        port = u.port or (443 if u.scheme == "https" else 80)
    except ValueError:        # malformed port etc. — treat as somebody else's
        return None
    if not _is_local_host(cfg, host):
        return None
    for inst in cfg.instances:
        # engine_port too: with a relay the public port fronts an engine hidden
        # on port+10000, and both addresses are equally ours.
        if port in (inst.port, inst.engine_port):
            return inst
    return None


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


def _live_supervisor_state():
    """run/supervisor.json — but only if the pid in it IS our supervisor.

    Identity, not mere existence: the file outlives a crash and its pid gets
    recycled by unrelated processes (same rule as `check_ports`), and quoting a
    dead supervisor's old account sends the reader chasing a ghost. Returns None
    when there is no live supervisor to quote.
    """
    from .supervisor import state as sstate
    from .supervisor.manager import _pid_command
    st = sstate.read()
    if st is None or not (sstate.pid_alive(st.pid) and "_supervise" in _pid_command(st.pid)):
        return None
    return st


def _standby_checks(cfg: config_mod.Config) -> list[Check]:
    """"No instance is enabled" — reported, and reported at PASS level.

    Both halves are deliberate (DECISIONS §19).

    Reported, because with nothing enabled `check_ports` and `check_models`
    iterate an empty `enabled_instances()` and emit no rows at all: the report
    would come back all-green with no mention that nothing is serving, which
    reads as "everything is running". Said plainly, it is a one-line answer to
    "why is dictation doing nothing".

    At PASS, because of this file's house rule: amber means "this needs your
    attention", and a user who switched every engine off needs nothing. This is
    the same distinction the supervisor draws in state — a `config_error` is a
    fault and gets FAIL/WARN above; `standby` is a setting and gets this.
    """
    if cfg.enabled_instances():
        return []
    try:
        from .supervisor import state as sstate
        st = _live_supervisor_state()
        sb = (st.standby if st is not None else None) \
            or sstate.standby_for_config(str(paths.config_path()))
        detail = sb.message
        if st is not None:
            # Worth naming: "no engines" plus a live pid is confusing until you
            # know the process is up ON PURPOSE, holding the fort for the moment
            # the user re-enables something.
            detail = f"supervisor up (pid {st.pid}) and standing by — {detail}"
        return [Check(PASS, "engines", detail)]
    except Exception:  # noqa: BLE001 — a diagnostic must never break the report
        return []


def _service_config_fault_checks() -> list[Check]:
    """What the RUNNING supervisor says about its own config, if anything.

    Since 2026-08-20 a supervisor whose config.toml does not load stays alive
    with zero engines instead of crash-looping (DECISIONS §18). That is far
    better than dying, but it is invisible unless someone repeats it — and
    doctor is where people look. Returns [] when there is no live supervisor or
    it has no complaint.
    """
    try:
        st = _live_supervisor_state()
        if st is None or st.config_error is None:
            return []
        ce = st.config_error
        if ce.degraded:
            return [Check(FAIL, "service",
                          f"running (pid {st.pid}) with NO engines — {ce.kind}: {ce.message} "
                          f"It re-reads the file every ~5s and starts the engines by "
                          f"itself the moment it loads; nothing to restart.")]
        # The "and nothing is enabled" variant became reachable on 2026-08-20
        # (DECISIONS §19): a supervisor standing by with zero engines can watch
        # its config file break under it, and telling that user "engines are
        # fine" would be describing engines it does not have.
        consequence = ("Engines are fine until the next restart, which would come up "
                       "with none." if st.instances else
                       "No engine is affected — none are enabled — but a restart would "
                       "come up unable to read the file at all.")
        return [Check(WARN, "service",
                      f"running (pid {st.pid}) on the last known-good config — the file "
                      f"on disk does NOT load: {ce.kind}: {ce.message} {consequence}")]
    except Exception:  # noqa: BLE001 — a diagnostic must never break the report
        return []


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
    except config_mod.ConfigError as exc:
        # Already a full, actionable sentence ("config at … is empty or
        # truncated — run `mynah init --force`"); don't bury it behind a prefix.
        checks.append(Check(FAIL, "config", str(exc)))
        checks.extend(_service_config_fault_checks())
        return checks
    except Exception as exc:  # noqa: BLE001 — a corrupt config must not traceback
        checks.append(Check(FAIL, "config", f"config does not load: {exc}"))
        checks.extend(_service_config_fault_checks())
        return checks

    # The running supervisor may know something this process does not: its
    # config went bad AFTER it booted, so it is still serving from the last
    # known-good copy. Nothing is broken yet, but the next restart would come up
    # with no engines — say so while it is still cheap to fix.
    checks.extend(_service_config_fault_checks())
    # And the config may enable nothing at all, in which case every row below is
    # silently skipped and this is the only one that will mention it.
    checks.extend(_standby_checks(cfg))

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
            probe = get_backend(inst.engine).health(base, cfg.server.api_key, timeout=2.0)
            if probe:
                checks.append(Check(PASS, f"port {inst.port} ({inst.role})", "served by mynah (healthy)"))
            elif _port_free(inst.port):
                checks.append(Check(PASS, f"port {inst.port} ({inst.role})", "free"))
            elif getattr(probe, "auth_failed", False):
                # Answering 401/403 means an engine IS there — it just was not
                # started with the key now in config.toml. Without this branch
                # the port lands in the "in use by another process" bucket,
                # which sends the reader hunting for a squatter that isn't there.
                # (Checked after `_port_free` on purpose: a free port cannot
                # have answered anything, so "free" is the stronger evidence.)
                checks.append(Check(WARN, f"port {inst.port} ({inst.role})",
                                    f"engine running but rejects the config's api_key "
                                    f"(HTTP {probe.status}) — it was started with a "
                                    f"different key; run `mynah restart`"))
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
        # The required set incl. companions (the meeting instance's aligner).
        for model_id in registry.required_models(cfg.enabled_instances()):
            spec = registry.get(model_id)
            if not model_status(spec, hf).present:
                missing_bytes[0] += spec.approx_bytes
        models_check_ok[0] = True
    _guarded(checks, "models", check_models)

    # 7. cleanup endpoint — probed only when someone is meant to be listening.
    #
    # `backend != "none"` is not that question. The default config wires cleanup
    # to the supervised `enhance` instance on :8767, so a user who declines the
    # Enhance model (`mynah instance disable enhance`, or just saying no in the
    # wizard) leaves a config that names an endpoint nothing will ever serve.
    # Probing it then reports the user's own choice back to them as a warning —
    # the panel went amber forever for exactly the people who had installed
    # precisely what they wanted (Gin, on-device 2026-08-01). Same philosophy as
    # check_models above: what you didn't ask for isn't a fault, and shouldn't
    # even be a row.
    #
    # The silence is scoped to endpoints WE own: point [cleanup] at LM Studio,
    # at some other local server, at another machine — anything no instance
    # claims — and it is checked exactly as before, because you chose to run
    # that and its being down is a genuine finding. See managed_instance_for.
    #
    # Resolved inside the guarded body on purpose: an endpoint string is user
    # input, and a crash while parsing it must degrade to one row like every
    # other check, not take the whole report down.
    def check_cleanup() -> None:
        owner = managed_instance_for(cfg, cfg.cleanup.endpoint)
        if owner is not None and not owner.enabled:
            return          # served by an instance the user switched off — no row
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
