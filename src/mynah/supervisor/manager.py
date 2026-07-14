"""Supervisor: spawn + babysit all enabled engine instances as one service.

Runs in the foreground under launchd (via `mynah _supervise`). Provides ordered
startup, warmup, per-instance crash-restart with exponential backoff, and writes
run/supervisor.json for `mynah status`.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from importlib import resources
from pathlib import Path

from ..config import Config
from .instance import ServeInstance
from . import control
from . import state as state_mod
from .state import SupervisorState

_BACKOFF = [1, 2, 4, 8, 15, 30]  # seconds, capped
_MAX_RESTARTS = 5   # consecutive failed restarts before the breaker trips (then give up)
_RECOVER_TICKS = 2  # monitor ticks (~10s) of sustained health needed to declare recovery


def _reap_orphan_engines() -> int:
    """Kill stray engine processes left over from a previously crashed supervisor.

    Only relevant at startup: a clean supervisor exit already stops its engines, so
    any `mynah._engine_serve` process alive when we boot is an orphan holding a port.
    """
    killed = 0
    try:
        out = subprocess.run(["pgrep", "-f", r"mynah\.(_engine_serve|diarize_serve|relay)"],
                             capture_output=True, text=True)
    except Exception:
        return 0
    for tok in out.stdout.split():
        try:
            pid = int(tok)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            killed += 1
        except (ProcessLookupError, PermissionError):
            pass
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
            # last line that isn't a routine access-log entry is the useful one
            for ln in reversed(lines):
                s = ln.strip()
                if s and "/v1/models" not in s and "] \"GET " not in s and "] \"POST " not in s:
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

    # -- boot one instance (start + wait + warmup) --
    def _boot(self, si: ServeInstance) -> None:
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
        if not self.instances:
            print("No enabled instances in config. Nothing to supervise.", file=sys.stderr)
            return 1

        reaped = _reap_orphan_engines()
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
            changed = False
            for si in self.instances:
                if self._tick(si, disabled):
                    changed = True
            if changed:
                self._persist()

        self._shutdown()
        return 0

    def _tick(self, si: ServeInstance, disabled) -> bool:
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

        if role in self._broken:
            # breaker tripped: stay "failed", no auto-restart, until the user
            # re-loads (unload→load) or the supervisor is restarted.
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
        # last_error empty in supervisor.json.
        if not si.is_alive():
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
