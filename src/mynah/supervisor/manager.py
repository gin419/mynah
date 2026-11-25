"""Supervisor: spawn + babysit all enabled engine instances as one service.

Runs in the foreground under launchd (via `mynah _supervise`). Provides ordered
startup, warmup, per-instance crash-restart with exponential backoff, and writes
run/supervisor.json for `mynah status`.
"""
from __future__ import annotations

import fcntl
import os
import re
import signal
import socket
import subprocess
import sys
import time
from dataclasses import replace
from importlib import resources
from pathlib import Path

from ..config import Config, ConfigError, InstanceCfg
from .. import paths
from .instance import ServeInstance, fire_extra_args, listener_pids
from . import control
from . import state as state_mod
from .state import ConfigErrorState, StandbyState, SupervisorState

_BACKOFF = [1, 2, 4, 8, 15, 30]  # seconds, capped
_MAX_RESTARTS = 5   # consecutive failed restarts before the breaker trips (then give up)
_RECOVER_TICKS = 2  # monitor ticks (~10s) of sustained health needed to declare recovery

# Command-line shapes of every process we may legitimately spawn. Used to tell
# "stale mynah engine we may kill to reclaim a port" from "someone else's app
# we must never touch". `mlx_lm server` covers orphans from versions that
# spawned the Enhance LLM without the `mynah._llm_serve` wrapper.
_OWN_CMD_MARKERS = ("mynah._engine_serve", "mynah.diarize_serve", "mynah._fire_serve",
                    "mynah.relay", "mynah._llm_serve", "mlx_lm server")


def _is_engine_command(cmd: str) -> bool:
    """Marker match alone is spoofable-by-coincidence; every process we spawn
    is a `python -m …` invocation, so require a python argv[0] too before we
    ever treat a pid as killable-ours (pgrep matches are re-checked here)."""
    if not cmd or not any(marker in cmd for marker in _OWN_CMD_MARKERS):
        return False
    exe = os.path.basename(cmd.split(" ", 1)[0]).lower()
    return exe.startswith("python")


def _is_engine_process(pid: int) -> bool:
    return _is_engine_command(_pid_command(pid))


# Port flags every process we may spawn carries: the engines and the legacy raw
# `mlx_lm server` take --port; the relay takes --listen (the public port) and
# --upstream (the engine port behind it).
_PORT_FLAGS = ("--port", "--listen", "--upstream")

# Explicit non-digit boundary instead of \b, matching the discipline the legacy
# pgrep pattern below had to adopt (macOS pgrep's POSIX ERE reads \b as a
# literal "b"). Keeping ONE boundary style across both matchers means "--port
# 8765" can never be read out of "--port 87650" in either place. The prefix is
# likewise anchored on a flag terminator so "--listen-host 127.0.0.1" and
# "--upstream-host 127.0.0.1" contribute no port.
_PORT_RE = re.compile(r"(?:" + "|".join(_PORT_FLAGS) + r")[= ](\d+)(?:[^0-9]|$)")


def _argv_ports(cmd: str) -> set[int]:
    """Every port number an engine command line asks to bind or forward to."""
    return {int(m) for m in _PORT_RE.findall(cmd)}


def _our_ports(cfg: Config | None) -> set[int]:
    """Every TCP port an instance in OUR config would bind: the public port plus
    the internal port a relayed instance's engine hides on.

    Deliberately NOT limited to enabled instances — an engine we spawned before
    the user disabled that role is still ours to clean up, and a role can be
    unloaded at runtime (control.json) while staying enabled in config.
    """
    ports: set[int] = set()
    for inst in (cfg.instances if cfg else []):
        ports.add(inst.port)
        ports.add(inst.engine_port)
    return ports


def _pgrep(pattern: str) -> set[int]:
    """Pids whose full command line matches an ERE (empty when pgrep is unusable).

    Single seam for every sweep so the matching quirks (and the tests' mocks)
    live in one place. NB: macOS pgrep speaks POSIX ERE — no \b, no lookaround.
    """
    try:
        out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    except Exception:  # noqa: BLE001 — pgrep being unavailable must not block boot
        return set()
    return {int(t) for t in out.stdout.split() if t.isdigit()}


def _pid_command(pid: int) -> str:
    try:
        out = subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 — identification is best-effort
        return ""


def _pid_environ(pid: int) -> str:
    """`ps -E` dump (argv followed by the environment) for a pid, "" when
    unreadable.

    macOS shows the environment of processes owned by the SAME user, which is
    exactly our case (supervisor and engines share Gin's uid); anything else —
    another user's process, a vanished pid, no ps — yields "" and therefore no
    evidence either way. `-ww` disables ps's terminal-width truncation, which
    would otherwise cut the environment short and turn a present stamp into an
    absent one. Kept separate from `_pid_command` on purpose: port parsing must
    see argv ONLY, or an env var whose value contains "--port 8765" would forge
    an ownership proof.
    """
    try:
        out = subprocess.run(["ps", "-Eww", "-p", str(pid), "-o", "command="],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 — identification is best-effort
        return ""


def _home_stamp(pid: int, home: str) -> str:
    """Whose Mynah instance does this pid say it belongs to?

    Returns "ours" | "other" | "unknown". "unknown" covers both an unreadable
    environment AND a child of a version that predates the stamp — the two are
    indistinguishable from outside, and both must stay killable through other
    evidence, or upgrading would leave every pre-upgrade orphan immortal and
    permanently wedge the port it holds.

    Matching is anchored on OUR exact value rather than parsed into a token,
    because a home path may contain spaces; the value must then be followed by
    the start of another `VAR=` (or the end of the dump) so a longer foreign
    home cannot masquerade as a prefix match of ours.
    """
    dump = _pid_environ(pid)
    var = paths.home_env_var()
    if not dump or f"{var}=" not in dump:
        return "unknown"
    if re.search(rf"(?:^|\s){re.escape(var)}={re.escape(home)}"
                 rf"(?=\s+[A-Za-z_][A-Za-z0-9_]*=|\s*$)", dump):
        return "ours"
    return "other"


def _port_bound(port: int, host: str = "127.0.0.1") -> bool:
    """Would the supervised child's bind of (host, port) fail right now?

    Invariant: the probe must mirror the child's real bind flags — and every
    process we spawn binds with SO_REUSEADDR (verified in the shipped runtime:
    uvicorn.run's single-process path goes through asyncio create_server,
    whose POSIX default is reuse_address=True; relay.py's asyncio.start_server
    takes the same path; mlx_lm's ThreadingHTTPServer inherits http.server's
    allow_reuse_address=1). With matching flags the probe IS the child's bind:
    probe passes ⇒ the child's bind will pass; probe fails ⇒ the child would
    die at bind. Callers pass the host the child will actually bind.

    Learned 2026-08-09: a bare probe (no SO_REUSEADDR) is STRICTER than the
    child. The app holds keep-alive connections to the engines, so killing an
    engine leaves that port's connection pairs in TIME_WAIT (~30s on macOS);
    a bare bind then EADDRINUSEs although the child's SO_REUSEADDR bind would
    succeed instantly. The gate's 3s reclaim wait can't outlast TIME_WAIT, so
    restarts of a *healthy* setup were blocked with "port still bound after
    reclaiming a stale engine" and escalated into backoff + breaker storms.

    Wildcard squatters (why the flag was once deliberately omitted): with
    SO_REUSEADDR a specific-address probe coexists with a live 0.0.0.0
    listener on macOS/BSD — that is now the CORRECT verdict, not a blind
    spot: the child binds with the same flag so it will succeed identically,
    loopback traffic prefers the specific bind over the wildcard, and
    _listeners_ours() tolerates wildcard co-listeners by design (see its
    docstring). A live listener on the SAME specific (host, port) still
    EADDRINUSEs even with SO_REUSEADDR (coexisting there would need
    SO_REUSEPORT), so _port_conflict_error's lsof stale/foreign triage keeps
    firing on genuine conflicts. All three behaviors verified on macOS 26.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return False
        except OSError:
            return True


def _kill_pid(pid: int) -> bool:
    try:
        os.kill(pid, signal.SIGKILL)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def acquire_singleton_lock():
    """One supervisor per user, enforced with an exclusive flock.

    Every dual-supervisor vector (detached `mynah up` + launchd install, an
    install-launchd race, a double `up`) is closed here in one place: whoever
    holds run/supervisor.lock is THE supervisor; a second one must exit instead
    of spawning children that lose the bind race after a full model warmup.
    Returns the open file handle (hold it for the process lifetime) or None
    when another live supervisor already holds the lock — the flock dies with
    its process, so a crashed supervisor never wedges the next one.
    """
    paths.ensure_dirs()
    fh = (paths.run_dir() / "supervisor.lock").open("a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def read_lock_holder() -> int | None:
    """Pid of the live supervisor holding run/supervisor.lock, else None.

    supervisor.json alone can miss a live supervisor (pre-first-persist
    startup, mid-shutdown after state clear) — the flock is the authority.
    Non-destructive: never truncates, releases immediately when un-held.
    """
    try:
        fh = (paths.run_dir() / "supervisor.lock").open("r")
    except OSError:
        return None
    with fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            try:
                return int(fh.read().strip() or 0) or None
            except ValueError:
                return None
        fcntl.flock(fh, fcntl.LOCK_UN)
        return None


def _reap_orphan_engines(cfg: Config | None = None) -> int:
    """Kill stray engine processes left over from a previously crashed supervisor.

    Only relevant at startup: a clean supervisor exit already stops its engines,
    so any engine child alive when we boot is an orphan holding a port.

    TWO questions must both answer "yes" before anything dies:

      A. *Is this a Mynah engine at all?*  `_is_engine_command` (module marker
         plus a python argv[0]), re-checked from `ps` at kill time for every
         candidate, so a recycled pid or a coincidental pgrep substring hit can
         never be SIGKILLed.
      B. *Is this engine MINE?*  A marker match proves only that SOMEBODY's
         Mynah engine is running — it matches a second instance on the same
         machine just as well (a dev checkout, a test run, another MYNAH_HOME).
         On 2026-08-20 that gap let an unmocked test's reaper SIGKILL the live
         desktop instance's three engines (exit -9) while they were in use.

    Ownership (B) is the UNION of independent proofs, never one gate:
      1. recorded — the pid is a child_pid in OUR run/supervisor.json;
      2. port     — the pid's argv binds a port OUR config owns;
      3. stamp    — the pid's environment carries OUR $MYNAH_HOME.
    A union is required in every direction. Dropping (1) strands children whose
    command line no pattern matches. Dropping (2) strands the orphans of a
    version that predates the stamp: they carry no $MYNAH_HOME, so a
    stamp-only gate would make every pre-upgrade orphan immortal and wedge the
    port it holds forever. Dropping (3) strands a child of ours on a port we
    have since edited out of the config.

    On top of the union sits one VETO: a stamp naming a DIFFERENT home is
    positive proof the process belongs to another instance, so it is spared
    even when its ports collide with ours. That is the direction this whole
    function leans — sparing an orphan costs a port conflict, which the
    pre-spawn gate already reports in plain words (2026-08-09), while killing a
    stranger costs silent data loss. So an unreadable environment grants no
    proof AND casts no veto: it simply is not evidence.
    """
    # Pass 1: the recorded child_pids of the previous supervisor generation —
    # the only proof that survives a child whose command line matches nothing.
    recorded: set[int] = set()
    prior = state_mod.read()
    if prior is not None:
        for inst in prior.instances:
            pid = inst.child_pid
            if pid and state_mod.pid_alive(pid):
                recorded.add(pid)

    # Pass 2: every Mynah serve module ANYWHERE on this machine. Machine-wide
    # by necessity (an orphan's parent is long gone, so there is no process
    # tree to walk); ownership is decided per-pid below, never by this sweep.
    swept = _pgrep(r"mynah\.(_engine_serve|diarize_serve|_fire_serve|relay|_llm_serve)")

    # Pass 3: legacy raw `mlx_lm server` orphans on OUR configured ports
    # (spawned by versions predating the `mynah._llm_serve` wrapper, so pass 2
    # cannot see them). Scoped to our ports by construction — that IS the
    # ownership proof, which is why this pass needed no widening.
    legacy: set[int] = set()
    for inst in (cfg.enabled_instances() if cfg else []):
        # ([^0-9]|$) as the number boundary: macOS pgrep's POSIX ERE has
        # no \b (it matches a literal "b" — verified), which silently
        # turned this whole pass into dead code.
        legacy |= _pgrep(rf"mlx_lm server.*--port {inst.engine_port}([^0-9]|$)")

    our_ports = _our_ports(cfg)
    home = str(paths.home())
    candidates = (recorded | swept | legacy) - {os.getpid()}

    killed = 0
    for pid in sorted(candidates):
        cmd = _pid_command(pid)
        if not _is_engine_command(cmd):
            continue
        stamp = _home_stamp(pid, home)
        if stamp == "other":
            reason = "stamped for another MYNAH_HOME"
        elif (pid in recorded or pid in legacy or stamp == "ours"
                or (our_ports & _argv_ports(cmd))):
            if _kill_pid(pid):
                killed += 1
            continue
        else:
            reason = (f"argv ports {sorted(_argv_ports(cmd)) or 'unknown'} "
                      f"are not ours {sorted(our_ports) or 'unknown'}, no stamp")
        # A Mynah engine that is not provably ours to kill. Say so: silence
        # here is what made the 2026-08-20 cross-instance kill invisible.
        print(f"  leaving engine pid {pid} alone — {reason}", flush=True)
    return killed


def config_stamp() -> tuple | None:
    """Cheap change-detector for ~/.mynah/config.toml, or None when unreadable.

    (mtime_ns, size, inode): an atomic write lands a NEW inode, so this also
    catches a rewrite that happens to reuse the same mtime and size.

    IMPORTANT — stamp BEFORE reading, never after. Stamping after the read
    would record the new file's identity against the old file's contents if a
    write slipped between the two, and we would never reload. That ordering IS
    the bug being fixed here, one level up.
    """
    try:
        st = paths.config_path().stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _spawn_signature(cfg: Config, inst: InstanceCfg) -> tuple:
    """Everything that, if it changes, makes a RUNNING child stale.

    Includes the server-level values because they are baked into the child at
    spawn time and cannot be updated in place: the api_key becomes the
    child's $MYNAH_API_KEY (TASK-256; `--api-key …` argv before that), the
    host becomes its bind address, hf_home becomes its HF_HOME. A change in any of them means "stop this child and start a new
    one", not "keep going and hope".
    """
    return (cfg.server.host, cfg.server.api_key, str(cfg.hf_home()),
            inst.engine, inst.model, inst.port, inst.engine_port,
            inst.dtype, inst.relay, inst.diarize, inst.warmup, inst.tidy_effective,
            fire_extra_args(cfg, inst))


def _warmup_wav() -> Path | None:
    try:
        with resources.as_file(resources.files("mynah") / "data" / "warmup_1s.wav") as p:
            return Path(p)
    except (FileNotFoundError, ModuleNotFoundError):
        return None


class Supervisor:
    def __init__(self, cfg: Config, cfg_stamp: tuple | None = None):
        self.cfg = cfg
        self.instances = [ServeInstance(cfg, i) for i in cfg.enabled_instances()]
        # Config is re-read on change, NOT frozen at boot. `cfg_stamp` must be
        # sampled BEFORE `cfg` was read (see supervise()); defaulting to "now"
        # is only for callers that build a Config in memory (tests).
        self._cfg_stamp = cfg_stamp if cfg_stamp is not None else config_stamp()
        # Why the on-disk config is unusable, or None. Doubles as the log-dedup
        # key (see _record_config_fault) and is published in supervisor.json.
        self._config_error: ConfigErrorState | None = None
        self._degraded = False   # True = we hold NO usable config, hence no engines
        self._standby_since = 0.0  # when the "config enables nothing" state began (0 = not in it)
        self._started_at = 0.0   # real value set by run_foreground; safe to snapshot before
        self._stop = False
        self._backoff_idx: dict[str, int] = {}
        self._unhealthy_count: dict[str, int] = {}
        # crash-loop breaker + honest-recovery bookkeeping
        self._consec_fail: dict[str, int] = {}    # restarts since last SUSTAINED health
        self._healthy_ticks: dict[str, int] = {}  # consecutive healthy monitor ticks
        self._broken: set[str] = set()            # roles whose breaker has tripped
        self._awaiting_model: set[str] = set()    # roles parked until their model is downloaded
        self._port_conflict: set[str] = set()     # roles whose last boot failed the port gate
        self._auth_drift: set[str] = set()        # roles whose engine rejects our api_key
        self._lock_fh = None                      # singleton flock, held for our lifetime

    # -- degraded bootstrap: alive with no engines rather than dead ------------
    @classmethod
    def degraded(cls, exc: BaseException) -> "Supervisor":
        """A supervisor for a machine whose config.toml does not load.

        Envoy/kubelet school, not systemd's: the service does NOT exit. It comes
        up carrying ZERO engines, publishes the real reason in
        run/supervisor.json, and re-reads the config on every tick — so the
        moment the file is repaired the ordinary `_apply_config` path boots
        every enabled instance, with no restart and no user action.

        Why not `return 1`, which is what we did until 2026-08-20: launchd's
        KeepAlive={SuccessfulExit:False} respawns us ~every 10s, and we died
        BEFORE writing run/supervisor.json — the one file the app reads to learn
        what the backend is doing. So a broken config produced a permanent
        spinner and not one word of explanation, which is the same disease as
        the incident that motivated all of this. A backend that cannot serve
        must still be alive enough to say why.
        """
        sup = cls(Config())
        # No config we trust ⇒ no stamp to compare against, so every tick
        # re-reads. `config_stamp()` returning None for a still-absent file is
        # what keeps that from becoming a busy loop.
        sup._cfg_stamp = None
        sup._degraded = True
        sup._record_config_fault(exc)
        return sup

    def _record_config_fault(self, exc: BaseException) -> bool:
        """Remember why the on-disk config is unusable; True if the record moved.

        Dedup lives here so a permanently broken file can neither flood the log
        nor rewrite supervisor.json every 5 seconds — the caller logs and
        persists only when this returns True. `since` therefore marks when the
        fault FIRST appeared, not when it was last seen.
        """
        kind, message = type(exc).__name__, str(exc)
        prev = self._config_error
        if prev is not None and (prev.kind, prev.message) == (kind, message):
            return False
        self._config_error = ConfigErrorState(
            path=str(paths.config_path()), kind=kind, message=message, since=time.time(),
        )
        return True

    # -- standby: zero engines because the user asked for zero engines ---------
    def _standby_state(self) -> StandbyState | None:
        """"Every instance is switched off" — reported as a fact, not a fault.

        The second way to end up with no engines, and the honest half of the
        pair (DECISIONS §19): the config read perfectly, it just enables
        nothing. Two zero-engine states, two records, deliberately never one —
        `config_error` means "fix this", `standby` means "you chose this", and a
        surface that cannot tell them apart will either alarm a user who is
        fine or reassure one who is broken.

        Mutually exclusive with a degraded bootstrap BY CONSTRUCTION: degraded
        means we could not read the config at all, so we do not know what the
        user enabled and have no standing to call anything a choice.

        Derived on every snapshot exactly like `config_error.degraded`, so it
        can never be a stale lie. `since` is the one thing remembered, and only
        for as long as the state holds.

        This is NOT the runtime unload channel — see StandbyState's docstring
        and `_tick`: a role unloaded through run/control.json stays in
        `self.instances`, so we never reach here for it.
        """
        if self._degraded or self.instances:
            self._standby_since = 0.0
            return None
        if not self._standby_since:
            self._standby_since = time.time()
        return state_mod.standby_for_config(str(paths.config_path()), self._standby_since)

    def _log_standby_transition(self) -> None:
        """Say it once, the tick on which the last enabled instance goes away.

        Disabling the final instance in a RUNNING service is the same state the
        boot banner announces, reached by a different door, and the supervisor
        log must not silently go quiet on it.

        `_standby_since` doubles as the "already said" marker — it is 0 until
        `_standby_state()` stamps it (which happens right here, and again in the
        `_persist()` that follows) and is reset to 0 the moment an instance
        comes back. One flag, no second one to keep in sync.
        """
        if self._degraded or self.instances or self._standby_since:
            return
        print(f"  [config] {self._standby_state().message}", flush=True)

    # -- state bookkeeping --
    def _snapshot(self) -> SupervisorState:
        ce = self._config_error
        if ce is not None:
            # `degraded` is derived, never stored: instances come and go (a
            # repaired config, a control.json unload) and a stale flag here
            # would be exactly the kind of quiet lie this whole branch is about.
            ce = replace(ce, degraded=self._degraded)
        return SupervisorState(
            started_at=self._started_at,
            instances=[si.state for si in self.instances],
            config_error=ce,
            standby=self._standby_state(),
        )

    def _persist(self) -> None:
        state_mod.write(self._snapshot())

    def _reset_health(self, role: str) -> None:
        """Clear all crash-loop counters for a role (a fresh start)."""
        self._backoff_idx[role] = 0
        self._consec_fail[role] = 0
        self._healthy_ticks[role] = 0
        self._unhealthy_count[role] = 0
        self._auth_drift.discard(role)

    # Log lines that never explain a crash: routine access logs plus known
    # startup banners printed on EVERY launch (the mlx_lm deprecation banner
    # used to mask the real terminal exception in last_error).
    _LOG_NOISE = ("/v1/models", '] "GET ', '] "POST ',
                  "directly is deprecated")

    def _crash_reason(self, si: ServeInstance) -> str:
        """Exit code + the last meaningful line of the engine log, so a crashed
        engine says WHY in supervisor.json instead of an empty last_error."""
        code = si.proc.returncode if si.proc else None
        tail = ""
        try:
            with si.log_path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - 4000))
                lines = fh.read().decode("utf-8", "replace").splitlines()
            # last line that isn't known noise is the useful one
            for ln in reversed(lines):
                s = ln.strip()
                if s and not any(noise in s for noise in self._LOG_NOISE):
                    tail = s[:300]
                    break
        except OSError:
            pass
        parts = []
        if code is not None:
            parts.append(f"exit code {code}")
        if tail:
            parts.append(tail)
        parts.append(f"see {si.log_path.name}")
        return "; ".join(parts)

    # -- signals --
    def _install_signals(self) -> None:
        def handler(signum, frame):
            self._stop = True
        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)

    def _model_missing(self, si: ServeInstance) -> str | None:
        """Human-readable reason when the instance's model is absent from the
        HF cache, else None.

        Uses cfg.hf_home() — the same path the engine child will see (the
        launchd plist renders HF_HOME from config too), otherwise a customized
        hf_home yields false presence results.
        """
        from ..models import status as model_status
        try:
            st = model_status(si.spec_model, self.cfg.hf_home())
        except Exception:  # noqa: BLE001 — a broken presence check must not block boot
            return None
        if st.present:
            return None
        return (f"model {si.inst.model} not downloaded — "
                f"open Mynah > Models or run `mynah models download`")

    # -- port gate: never spawn a full model warmup into a bound port --
    def _port_conflict_error(self, si: ServeInstance) -> str | None:
        """Check every port this instance must bind BEFORE spawning.

        A stale mynah engine (orphan of a dead supervisor generation) gets
        killed and the port reclaimed; a foreign listener returns a clear
        error string instead. Without this gate a doomed child spends a full
        model load before dying at bind — and the stale listener's health 200s
        made the supervisor call that boot "ready", defeating backoff and the
        breaker (the first-run EADDRINUSE storm).
        """
        # Probe the address each process will ACTUALLY bind (instance.py start):
        # the public port binds cfg.server.host; a relayed engine hides on
        # engine_port at 127.0.0.1.
        ports = [(si.inst.port, self.cfg.server.host)]
        if si.inst.relay:
            ports.append((si.inst.engine_port, "127.0.0.1"))
        for port, host in ports:
            if not _port_bound(port, host):
                continue
            stale, foreign = [], []
            for p in listener_pids(port):
                cmd = _pid_command(p)
                if _is_engine_command(cmd):
                    stale.append(p)
                elif not cmd and not state_mod.pid_alive(p):
                    pass  # died between lsof and ps — vanished, not foreign
                else:
                    foreign.append((p, cmd))
            if foreign:
                pid, cmd = foreign[0]
                return (f"port {port} is in use by another app "
                        f"(pid {pid}: {cmd[:80] or 'unknown process'}) — quit "
                        f"it, or change the port in config.toml and restart")
            for pid in stale:
                print(f"  [{si.inst.role}] reclaiming port {port} from stale "
                      f"engine pid {pid}", flush=True)
                _kill_pid(pid)
            deadline = time.monotonic() + 3.0
            while _port_bound(port, host) and time.monotonic() < deadline:
                time.sleep(0.2)
            if _port_bound(port, host):
                return (f"port {port} still bound after reclaiming a stale "
                        f"engine — retry, or change the port in config.toml")
        return None

    # -- boot one instance (start + wait + warmup) --
    def _boot(self, si: ServeInstance) -> None:
        role = si.inst.role
        # Pre-boot gate: a missing model is knowable BEFORE spawning. Without
        # this, HF_HUB_OFFLINE engines crash-loop into the breaker on a fresh
        # account, burning the restart budget on a condition a restart can
        # never fix. Park the role instead; _tick re-checks every cycle and
        # boots it the moment the download lands (free auto-recovery after the
        # wizard finishes).
        missing = self._model_missing(si)
        if missing:
            self._awaiting_model.add(role)
            si.state.status = "failed"
            si.state.ready = False
            si.state.last_error = missing
            self._persist()
            print(f"  [{role}] {missing}", flush=True)
            return
        self._awaiting_model.discard(role)
        conflict = self._port_conflict_error(si)
        if conflict:
            # Fail fast with the real diagnosis. The monitor's restart path
            # sees a dead, not-ready instance, so backoff escalates and the
            # breaker trips instead of hot-looping — and last_error carries
            # the port story to every surface that renders it.
            self._port_conflict.add(role)
            si.state.status = "failed"
            si.state.ready = False
            si.state.last_error = conflict
            self._persist()
            print(f"  [{role}] {conflict}", flush=True)
            return
        self._port_conflict.discard(role)
        si.start()
        self._persist()
        ready = si.wait_until_ready(timeout_s=240.0)
        self._persist()
        if ready and si.inst.warmup:
            wav = _warmup_wav()
            if wav and wav.exists():
                si.warmup(wav)
                self._persist()

    # -- config reload: the snapshot must never outlive the file ---------------
    def _forget(self, role: str) -> None:
        """Drop every scrap of bookkeeping for a role that is going away."""
        for d in (self._backoff_idx, self._unhealthy_count,
                  self._consec_fail, self._healthy_ticks):
            d.pop(role, None)
        for st in (self._broken, self._awaiting_model,
                   self._port_conflict, self._auth_drift):
            st.discard(role)

    def reload_config_if_changed(self) -> bool:
        """Re-read config.toml when it changed on disk; True if anything moved.

        THIS is the fix for the 39-hour outage. The old supervisor called
        `config.load()` exactly once, in `supervise()`, and `__init__` froze the
        result — so the empty config it happened to read during a login-time
        write window was still being handed to every respawn 39 hours later,
        with no way to recover short of restarting the service.

        A failed reload keeps the last known-good config. That rule is the soul
        of this fix: a truncated file must never be allowed to replace a working
        configuration, no matter how many times we re-read it.

        This is ALSO the self-heal path for a degraded bootstrap (DECISIONS §18):
        a supervisor that started with no usable config carries `_cfg_stamp is
        None`, so every tick re-reads, and the first load that succeeds boots the
        whole instance set through `_apply_config` — no restart, no new code.
        """
        stamp = config_stamp()
        # `stamp is None` = the file is absent/unreadable. Keep whatever we have
        # (a deleted config must not tear down running engines) and, when we have
        # nothing, simply wait — the absence IS the answer, so there is nothing
        # to retry until the file shows up and the stamp stops being None.
        if stamp is None or stamp == self._cfg_stamp:
            return False
        from ..config import load as load_config
        try:
            new_cfg = load_config()
        except Exception as exc:  # noqa: BLE001 — incl. ConfigError / TOMLDecodeError
            # Deliberately do NOT advance the stamp: keep retrying every tick so
            # the moment the file becomes valid again we pick it up. Log once
            # per distinct reason so a permanently broken file can't flood the
            # supervisor log — and persist at the same moment, so the reason
            # reaches supervisor.json without waiting for an unrelated change.
            if self._record_config_fault(exc):
                what = ("still unusable — running with NO engines"
                        if self._degraded else
                        "changed but does NOT load — keeping the previous config")
                print(f"  [config] {what}: {type(exc).__name__}: {exc}", flush=True)
                self._persist()
            return False
        self._cfg_stamp = stamp
        if self._config_error is not None:
            self._config_error = None
            print("  [config] reloaded successfully"
                  + (" — starting engines" if self._degraded else ""), flush=True)
        self._degraded = False
        return self._apply_config(new_cfg)

    def _apply_config(self, new_cfg: Config) -> bool:
        """Adopt a freshly loaded config; reconcile the running instance set.

        Reuses the SAME add/remove machine control.json already drives: a role
        that must (re)start is left as a not-alive instance with
        `status == "stopped"`, and `_tick` boots it on this very cycle with
        fresh counters. Nothing here spawns a process directly.
        """
        old_cfg, self.cfg = self.cfg, new_cfg
        changed = old_cfg is not new_cfg
        wanted = {i.role: i for i in new_cfg.enabled_instances()}

        # 1. roles that vanished from the config (deleted, or enabled=false)
        for si in list(self.instances):
            role = si.inst.role
            if role in wanted:
                continue
            print(f"  [{role}] removed from config; stopping", flush=True)
            try:
                si.stop(timeout_s=6.0)
            except Exception:  # noqa: BLE001 — a stubborn child must not abort the reload
                pass
            self.instances.remove(si)
            self._forget(role)
            changed = True

        # 2. roles that stayed but whose child is now stale (api_key, port,
        #    model, dtype, relay, diarize, host, hf_home). The api_key case is
        #    the incident's own recovery path: the running engine was spawned
        #    with the old value and cannot be told the new one.
        for idx, si in enumerate(list(self.instances)):
            role = si.inst.role
            new_inst = wanted[role]
            if _spawn_signature(new_cfg, new_inst) == _spawn_signature(old_cfg, si.inst):
                si.cfg = new_cfg  # nothing spawn-relevant moved; just stay current
                continue
            print(f"  [{role}] config changed; restarting with the new settings", flush=True)
            try:
                si.stop(timeout_s=6.0)
            except Exception:  # noqa: BLE001
                pass
            fresh = ServeInstance(new_cfg, new_inst)
            fresh.state.restarts = 0
            fresh.state.status = "stopped"  # -> _tick boots it this cycle
            self.instances[idx] = fresh
            self._forget(role)
            changed = True

        # 3. roles the config just introduced (or re-enabled)
        have = {si.inst.role for si in self.instances}
        for role, inst in wanted.items():
            if role in have:
                continue
            print(f"  [{role}] added by config; starting", flush=True)
            fresh = ServeInstance(new_cfg, inst)
            fresh.state.status = "stopped"  # -> _tick boots it this cycle
            self.instances.append(fresh)
            self._forget(role)
            changed = True

        return changed

    def run_foreground(self) -> int:
        self._started_at = time.time()
        self._install_signals()
        self._lock_fh = acquire_singleton_lock()
        if self._lock_fh is None:
            st = state_mod.read()
            other = st.pid if st else "?"
            print(f"Another supervisor is already running (pid {other}); exiting.",
                  file=sys.stderr, flush=True)
            # Exit 0: under launchd, KeepAlive={SuccessfulExit: False} must not
            # respawn the loser of the lock race into an endless duel.
            return 0
        if self._degraded:
            ce = self._config_error
            print(f"Supervisor up with NO engines — {ce.kind}: {ce.message}", flush=True)
            print(f"  Not exiting: re-reading {ce.path} every 5s; every enabled instance "
                  f"starts by itself the moment it loads. `mynah status` and "
                  f"`mynah doctor` print this same reason.", flush=True)
        elif not self.instances:
            # The OTHER zero-engine case, and the opposite kind of news: the
            # config read fine and enables nothing. Until 2026-08-20 this
            # printed to stderr and `return 1`-ed — which handed launchd
            # (KeepAlive={SuccessfulExit:False}, ~10s) the same respawn loop as
            # the broken-config path, and for the same reason left the app with
            # no run/supervisor.json at all: an eternal spinner in the one state
            # where the truthful answer ("you turned everything off") is both
            # short and reassuring. Stay up, publish the reason, self-heal
            # (DECISIONS §19). Note the tone: a statement, on stdout, no
            # "error" — the user meant to do this.
            sb = self._standby_state()
            print(f"Supervisor standing by — {sb.message}", flush=True)

        reaped = _reap_orphan_engines(self.cfg)
        if reaped:
            print(f"Reaped {reaped} orphaned engine process(es) from a prior crash.", flush=True)
            time.sleep(1.0)  # let the OS release the ports

        if self.instances:
            print(f"Supervisor starting {len(self.instances)} instance(s)...", flush=True)
        disabled = control.read_disabled()
        for si in self.instances:
            self._reset_health(si.inst.role)
            if si.inst.role in disabled:
                si.state.status = "stopped"
                self._persist()
                print(f"  [{si.inst.role}] unloaded (disabled) — skipping boot", flush=True)
                continue
            self._boot(si)
            status = si.state.status
            print(f"  [{si.inst.role}] {si.inst.model} :{si.inst.port} -> {status}", flush=True)

        # Unconditional: with zero instances nothing above wrote supervisor.json,
        # and a supervisor whose state file never appears is indistinguishable
        # from one that never started — which is exactly the failure this branch
        # exists to end.
        self._persist()

        # monitor loop
        while not self._stop:
            time.sleep(5.0)
            if self._stop:
                break
            # Re-read the config BEFORE ticking, so every respawn this cycle
            # uses the latest values and an edited config self-heals without a
            # service restart.
            changed = self.reload_config_if_changed()
            disabled = control.read_disabled()
            retry = control.consume_retry()
            for si in self.instances:
                if self._tick(si, disabled, retry):
                    changed = True
            if changed:
                self._log_standby_transition()
                self._persist()

        self._shutdown()
        return 0

    def _tick(self, si: ServeInstance, disabled, retry: frozenset[str] = frozenset()) -> bool:
        """One monitor step for one instance; returns True if state changed.

        Extracted from the monitor loop so the crash-loop / recovery logic is
        unit-testable without spinning up the whole supervisor.
        """
        role = si.inst.role
        if role in disabled:
            # User unloaded this model (to reclaim RAM). Stop it if running and
            # DON'T auto-restart — it stays down until re-loaded. Also clears a
            # tripped breaker, so a re-load is a genuine fresh start.
            self._broken.discard(role)
            self._awaiting_model.discard(role)
            changed = False
            if si.is_alive():
                print(f"  [{role}] unloaded by request; stopping to free memory", flush=True)
                si.stop(timeout_s=6.0)
                changed = True
            elif si.state.status != "stopped":
                # a failed/dead role → mark stopped so a later re-load boots cleanly
                si.state.status = "stopped"
                changed = True
            self._reset_health(role)
            return changed

        if role in retry:
            # App-requested recovery (control.json {"retry": [role]}, already
            # consumed from the file by the monitor loop): treat it like a
            # deliberate re-load — clear the breaker and every crash-loop
            # counter, then boot NOW. Still behind the model-presence gate in
            # _boot: a missing model parks the role with the clear "not
            # downloaded" error instead of burning restart budget.
            print(f"  [{role}] retry requested; starting fresh", flush=True)
            self._broken.discard(role)
            self._awaiting_model.discard(role)
            self._reset_health(role)
            si.state.restarts = 0
            if si.is_alive():
                si.stop(timeout_s=6.0)
            self._boot(si)
            return True

        if role in self._awaiting_model:
            # Parked on a missing model: no restarts, no budget burn. The
            # moment the model shows up on disk, boot with fresh counters —
            # this is the auto-recovery path after the wizard download.
            if self._model_missing(si) is not None:
                return False
            print(f"  [{role}] model now present; starting", flush=True)
            self._awaiting_model.discard(role)
            self._reset_health(role)
            si.state.restarts = 0
            self._boot(si)
            return True

        if role in self._broken:
            # breaker tripped: stay "failed", no auto-restart, until the user
            # re-loads (unload→load) or the supervisor is restarted — EXCEPT
            # when the crash-loop's cause is a missing model (e.g. it tripped
            # before this gate existed, or the cache was deleted mid-run):
            # hand the role to the model gate above so downloading the model
            # auto-recovers it without a manual re-load.
            missing = self._model_missing(si)
            if missing:
                self._broken.discard(role)
                self._awaiting_model.add(role)
                si.state.last_error = missing
                return True
            return False

        if not si.is_alive():
            self._unhealthy_count[role] = 0
            self._healthy_ticks[role] = 0
            if si.state.status == "stopped":
                # was unloaded, now re-loaded → clean boot. A deliberate re-load is
                # a fresh slate, so drop the (possibly scary) cumulative restart count.
                print(f"  [{role}] loaded by request; starting", flush=True)
                self._reset_health(role)
                si.state.restarts = 0
                self._boot(si)
            else:
                self._restart(si)
            return True

        probe = si.health()
        if not probe and getattr(probe, "auth_failed", False):
            # The engine is ALIVE and answering — it just refuses our api_key
            # (401/403). Restarting cannot fix that: we would hand the new child
            # the very same stale key. On 2026-08-18 this branch (as a plain
            # "unhealthy") force-restarted a perfectly healthy engine 5× and
            # tripped its breaker, then wrote thousands of self-inflicted 403s
            # into engine-dictation.log.
            #
            # So: no restart, no backoff, no crash-loop budget, no breaker. Just
            # report the real reason and wait. The config-reload path above is
            # the actual cure — the moment config.toml's key differs from the
            # one this child was spawned with, the child is replaced.
            self._unhealthy_count[role] = 0
            self._healthy_ticks[role] = 0
            msg = (f"engine rejected our api_key (HTTP {probe.status}) — config "
                   f"drift; restart the supervisor or fix [server].api_key in "
                   f"config.toml")
            changed = False
            if role not in self._auth_drift:
                self._auth_drift.add(role)
                print(f"  [{role}] {msg} (not restarting — a restart cannot fix "
                      f"a key mismatch)", flush=True)
                changed = True
            # NOTE (cross-repo contract): status stays within the existing
            # vocabulary. run/supervisor.json is read by the Swift app, which
            # treats anything that is not "failed"/"stopped" as "still
            # starting" (SetupStatus.conclusiveDictationFailure, Preflight,
            # OnboardingController) — a NEW status value would hide this from
            # the user behind a permanent spinner. The reason goes in
            # last_error, which the app already surfaces verbatim.
            if (si.state.status, si.state.ready, si.state.last_error) != ("failed", False, msg):
                si.state.status = "failed"
                si.state.ready = False
                si.state.last_error = msg
                changed = True
            return changed

        if not probe:
            # process alive but endpoint unhealthy (e.g. uvicorn wedged on a stuck
            # request). Give it a few checks, then force a restart so a wedged engine
            # self-heals instead of hanging forever.
            self._unhealthy_count[role] = self._unhealthy_count.get(role, 0) + 1
            self._healthy_ticks[role] = 0
            changed = False
            if si.state.status != "unhealthy":
                si.state.status = "unhealthy"
                changed = True
            if self._unhealthy_count[role] >= 3:  # ~15s of unhealthiness
                print(f"  [{role}] unhealthy for {self._unhealthy_count[role]} checks; "
                      f"forcing restart", flush=True)
                self._unhealthy_count[role] = 0
                si.state.last_error = "endpoint unhealthy (wedged); forced restart"
                self._restart(si)  # si.stop() SIGKILLs a wedged process
                changed = True
            return changed

        # alive AND healthy — only SUSTAINED health (>= _RECOVER_TICKS) counts as a
        # real recovery: a start-then-crash loop briefly reports ready every cycle.
        # On real recovery, clear the crash-loop bookkeeping AND the restart counter
        # so a since-fixed engine stops showing a scary cumulative count.
        self._unhealthy_count[role] = 0
        self._auth_drift.discard(role)
        self._healthy_ticks[role] = self._healthy_ticks.get(role, 0) + 1
        if self._healthy_ticks[role] >= _RECOVER_TICKS and (
            self._backoff_idx.get(role) or self._consec_fail.get(role) or si.state.restarts
        ):
            self._backoff_idx[role] = 0
            self._consec_fail[role] = 0
            si.state.restarts = 0
            return True
        return False

    def _restart(self, si: ServeInstance) -> None:
        role = si.inst.role
        # Record WHY it went down (exit code + log tail) BEFORE relaunching — a
        # crash that happened after the engine had gone ready used to leave
        # last_error empty in supervisor.json. A port-gate failure keeps its
        # own diagnosis: no child ever spawned, so the log tail is stale noise.
        if not si.is_alive() and role not in self._port_conflict:
            si.state.last_error = self._crash_reason(si)

        # Crash-loop breaker: count restarts since the last SUSTAINED health; once
        # we've burned through _MAX_RESTARTS, stop hammering and surface "failed"
        # instead of restarting every second forever.
        self._consec_fail[role] = self._consec_fail.get(role, 0) + 1
        if self._consec_fail[role] > _MAX_RESTARTS:
            si.state.status = "failed"
            si.state.ready = False
            si.state.last_error = (
                f"crash-looped {_MAX_RESTARTS}×, giving up — re-load to retry. "
                f"Last: {si.state.last_error}"
            )
            self._broken.add(role)
            self._persist()
            print(f"  [{role}] crash-looped {_MAX_RESTARTS}×; giving up "
                  f"(breaker tripped) — re-load to retry", flush=True)
            return

        idx = min(self._backoff_idx.get(role, 0), len(_BACKOFF) - 1)
        delay = _BACKOFF[idx]
        si.state.restarts += 1
        si.state.status = "restarting"
        self._persist()
        print(f"  [{role}] engine down; restart #{si.state.restarts} in {delay}s", flush=True)
        # sleep in small slices so SIGTERM stays responsive
        waited = 0.0
        while waited < delay and not self._stop:
            time.sleep(0.5)
            waited += 0.5
        if self._stop:
            return
        try:
            si.stop(timeout_s=3.0)
        except Exception:
            pass
        self._boot(si)
        # Do NOT reset backoff just because boot reported ready — a start-then-crash
        # engine reports ready every cycle. Only SUSTAINED health (monitor loop)
        # resets it; here we only ESCALATE when boot didn't even reach ready.
        if not si.state.ready:
            self._backoff_idx[role] = idx + 1

    def _shutdown(self) -> None:
        print("Supervisor stopping instances...", flush=True)
        for si in self.instances:
            si.stop(timeout_s=6.0)
        self._persist()
        state_mod.clear()
        print("Supervisor stopped.", flush=True)


def supervise() -> int:
    """Entry point for `mynah _supervise` (foreground, launchd target)."""
    from ..config import load

    # Stamp BEFORE reading: if config.toml is rewritten between these two lines
    # we hold the OLD stamp against the OLD contents, so the very first monitor
    # tick notices the mismatch and reloads. Stamping afterwards would silently
    # bless a stale snapshot — which is precisely how 2026-08-18 happened.
    stamp = config_stamp()
    try:
        cfg = load()
    except (ConfigError, OSError, ValueError) as exc:
        # ConfigError: empty document / no api_key. OSError: absent or
        # unreadable (FileNotFoundError, PermissionError). ValueError:
        # tomllib.TOMLDecodeError. Operationally these are one condition —
        # "there is no config we can serve from" — and dying fixes none of them.
        # Note the deliberately NARROW tuple: anything else escaping `load()` is
        # a bug in us and must still crash loudly rather than be filed away as
        # a config fault the user is expected to fix.
        return Supervisor.degraded(exc).run_foreground()
    return Supervisor(cfg, cfg_stamp=stamp).run_foreground()
