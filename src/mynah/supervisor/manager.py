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
from importlib import resources
from pathlib import Path

from ..config import Config
from .. import paths
from .instance import ServeInstance, listener_pids
from . import control
from . import state as state_mod
from .state import SupervisorState

_BACKOFF = [1, 2, 4, 8, 15, 30]  # seconds, capped
_MAX_RESTARTS = 5   # consecutive failed restarts before the breaker trips (then give up)
_RECOVER_TICKS = 2  # monitor ticks (~10s) of sustained health needed to declare recovery

# Command-line shapes of every process we may legitimately spawn. Used to tell
# "stale mynah engine we may kill to reclaim a port" from "someone else's app
# we must never touch". `mlx_lm server` covers orphans from versions that
# spawned the Enhance LLM without the `mynah._llm_serve` wrapper.
_OWN_CMD_MARKERS = ("mynah._engine_serve", "mynah.diarize_serve",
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
    swept = _pgrep(r"mynah\.(_engine_serve|diarize_serve|relay|_llm_serve)")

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


def _warmup_wav() -> Path | None:
    try:
        with resources.as_file(resources.files("mynah") / "data" / "warmup_1s.wav") as p:
            return Path(p)
    except (FileNotFoundError, ModuleNotFoundError):
        return None


class Supervisor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.instances = [ServeInstance(cfg, i) for i in cfg.enabled_instances()]
        self._stop = False
        self._backoff_idx: dict[str, int] = {}
        self._unhealthy_count: dict[str, int] = {}
        # crash-loop breaker + honest-recovery bookkeeping
        self._consec_fail: dict[str, int] = {}    # restarts since last SUSTAINED health
        self._healthy_ticks: dict[str, int] = {}  # consecutive healthy monitor ticks
        self._broken: set[str] = set()            # roles whose breaker has tripped
        self._awaiting_model: set[str] = set()    # roles parked until their model is downloaded
        self._port_conflict: set[str] = set()     # roles whose last boot failed the port gate
        self._lock_fh = None                      # singleton flock, held for our lifetime

    # -- state bookkeeping --
    def _snapshot(self) -> SupervisorState:
        return SupervisorState(
            started_at=self._started_at,
            instances=[si.state for si in self.instances],
        )

    def _persist(self) -> None:
        state_mod.write(self._snapshot())

    def _reset_health(self, role: str) -> None:
        """Clear all crash-loop counters for a role (a fresh start)."""
        self._backoff_idx[role] = 0
        self._consec_fail[role] = 0
        self._healthy_ticks[role] = 0
        self._unhealthy_count[role] = 0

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
        if not self.instances:
            print("No enabled instances in config. Nothing to supervise.", file=sys.stderr)
            return 1

        reaped = _reap_orphan_engines(self.cfg)
        if reaped:
            print(f"Reaped {reaped} orphaned engine process(es) from a prior crash.", flush=True)
            time.sleep(1.0)  # let the OS release the ports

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

        # monitor loop
        while not self._stop:
            time.sleep(5.0)
            if self._stop:
                break
            disabled = control.read_disabled()
            retry = control.consume_retry()
            changed = False
            for si in self.instances:
                if self._tick(si, disabled, retry):
                    changed = True
            if changed:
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

        if not si.health():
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

    cfg = load()
    return Supervisor(cfg).run_foreground()
