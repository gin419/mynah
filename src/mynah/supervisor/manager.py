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
from .. import paths
from .instance import ServeInstance
from . import control
from . import state as state_mod
from .state import SupervisorState

_BACKOFF = [1, 2, 4, 8, 15, 30]  # seconds, capped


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

    # -- state bookkeeping --
    def _snapshot(self) -> SupervisorState:
        return SupervisorState(
            started_at=self._started_at,
            instances=[si.state for si in self.instances],
        )

    def _persist(self) -> None:
        state_mod.write(self._snapshot())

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
            self._backoff_idx[si.inst.role] = 0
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
                role = si.inst.role
                if role in disabled:
                    # User unloaded this model (to reclaim RAM). Stop it if running
                    # and DON'T auto-restart — it stays down until re-loaded.
                    if si.is_alive():
                        print(f"  [{role}] unloaded by request; stopping to free memory", flush=True)
                        si.stop(timeout_s=6.0)
                        self._unhealthy_count[role] = 0
                        self._backoff_idx[role] = 0
                        changed = True
                    continue
                if not si.is_alive():
                    changed = True
                    self._unhealthy_count[role] = 0
                    if si.state.status == "stopped":
                        # was unloaded, now re-loaded → clean boot (no backoff/restart count)
                        print(f"  [{role}] loaded by request; starting", flush=True)
                        self._backoff_idx[role] = 0
                        self._boot(si)
                    else:
                        self._restart(si)
                elif not si.health():
                    # process alive but endpoint unhealthy (e.g. uvicorn wedged on a
                    # stuck request). Give it a few checks, then force a restart so a
                    # wedged engine self-heals instead of hanging forever.
                    self._unhealthy_count[role] = self._unhealthy_count.get(role, 0) + 1
                    if si.state.status != "unhealthy":
                        si.state.status = "unhealthy"
                        changed = True
                    if self._unhealthy_count[role] >= 3:  # ~15s of unhealthiness
                        print(f"  [{role}] unhealthy for {self._unhealthy_count[role]} checks; "
                              f"forcing restart", flush=True)
                        self._unhealthy_count[role] = 0
                        self._restart(si)  # si.stop() SIGKILLs a wedged process
                        changed = True
                else:
                    self._unhealthy_count[role] = 0
            if changed:
                self._persist()

        self._shutdown()
        return 0

    def _restart(self, si: ServeInstance) -> None:
        idx = min(self._backoff_idx.get(si.inst.role, 0), len(_BACKOFF) - 1)
        delay = _BACKOFF[idx]
        si.state.restarts += 1
        si.state.status = "restarting"
        self._persist()
        print(f"  [{si.inst.role}] engine down; restart #{si.state.restarts} in {delay}s", flush=True)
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
        if si.state.ready:
            self._backoff_idx[si.inst.role] = 0
        else:
            self._backoff_idx[si.inst.role] = idx + 1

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
