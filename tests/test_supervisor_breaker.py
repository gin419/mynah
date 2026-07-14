"""Crash-loop breaker, last_error capture, and restart-counter reset.

Drives Supervisor._restart / ._tick with a fake engine (no real subprocesses) to
prove what the old code got wrong:
  1. a crash records WHY into last_error (was empty after 147 crashes);
  2. backoff escalates 1→2→4→8… instead of being stuck at "in 1s";
  3. after _MAX_RESTARTS the breaker trips to "failed" and stops hammering;
  4. sustained health OR a deliberate re-load clears the cumulative restart count
     (so a since-fixed engine stops showing a scary number like 147).
"""
from __future__ import annotations

import types

import pytest

from mynah.supervisor import manager
from mynah.supervisor.manager import Supervisor, _MAX_RESTARTS, _RECOVER_TICKS
from mynah.supervisor.state import InstanceState


class _FakeProc:
    def __init__(self, returncode: int = 1):
        self.returncode = returncode

    def poll(self):
        return self.returncode


class _FakeInstance:
    """ServeInstance stand-in with controllable alive/healthy state."""

    def __init__(self, role: str, log_path, alive: bool = False, healthy: bool = False):
        self.inst = types.SimpleNamespace(role=role, model="m", port=1, warmup=False)
        self.state = InstanceState(role=role, port=1, model="m")
        self.proc = _FakeProc(returncode=1)
        self.log_path = log_path
        self._alive = alive
        self._healthy = healthy

    def is_alive(self) -> bool:
        return self._alive

    def health(self) -> bool:
        return self._healthy

    def start(self) -> None:
        pass

    def stop(self, timeout_s: float = 0.0) -> None:
        self._alive = False
        self.state.status = "stopped"


def _make_supervisor(instances):
    sup = Supervisor.__new__(Supervisor)  # bypass __init__ (needs a real Config)
    sup._stop = False
    sup._backoff_idx = {}
    sup._unhealthy_count = {}
    sup._consec_fail = {}
    sup._healthy_ticks = {}
    sup._broken = set()
    sup.instances = list(instances)
    sup._persist = lambda: None   # no on-disk state during the test
    sup._boot = lambda si: None   # boot is a no-op; engine stays not-ready
    return sup


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(manager.time, "sleep", lambda *_a, **_k: None)


def test_crash_reason_is_captured(tmp_path):
    log = tmp_path / "engine-enhance.log"
    log.write_text(
        '127.0.0.1 - - [14/Jul/2026 10:42:13] "GET /v1/models HTTP/1.1" 200 -\n'
        "Traceback (most recent call last):\n"
        "ValueError: model id is empty\n"
    )
    si = _FakeInstance("enhance", log)
    sup = _make_supervisor([si])

    sup._restart(si)

    assert "exit code 1" in si.state.last_error
    assert "ValueError: model id is empty" in si.state.last_error  # access-log line skipped
    assert "engine-enhance.log" in si.state.last_error


def test_backoff_escalates_not_stuck_at_1s(tmp_path):
    si = _FakeInstance("enhance", tmp_path / "e.log")
    (tmp_path / "e.log").write_text("boom\n")
    sup = _make_supervisor([si])

    seen = [sup._backoff_idx["enhance"] for _ in range(4) if not sup._restart(si)]
    # each failed restart pushes the backoff index up, never resets to 0
    assert seen == [1, 2, 3, 4]


def test_breaker_trips_after_max_restarts(tmp_path):
    si = _FakeInstance("enhance", tmp_path / "e.log")
    (tmp_path / "e.log").write_text("boom\n")
    sup = _make_supervisor([si])

    for _ in range(_MAX_RESTARTS):
        sup._restart(si)
        assert "enhance" not in sup._broken   # still trying
        assert si.state.status != "failed"

    sup._restart(si)                          # the next failure trips the breaker
    assert "enhance" in sup._broken
    assert si.state.status == "failed"
    assert "giving up" in si.state.last_error
    assert str(_MAX_RESTARTS) in si.state.last_error

    restarts_at_trip = si.state.restarts      # …and it stops hammering
    sup._restart(si)
    assert si.state.restarts == restarts_at_trip


def test_sustained_health_resets_restart_counter(tmp_path):
    si = _FakeInstance("enhance", tmp_path / "e.log", alive=True, healthy=True)
    sup = _make_supervisor([si])
    si.state.restarts = 7                      # a scary cumulative count (like 147)
    sup._backoff_idx["enhance"] = 3
    sup._consec_fail["enhance"] = 3

    for _ in range(_RECOVER_TICKS - 1):        # not stable long enough yet
        assert sup._tick(si, set()) is False
        assert si.state.restarts == 7

    assert sup._tick(si, set()) is True        # _RECOVER_TICKS reached → real recovery
    assert si.state.restarts == 0
    assert sup._backoff_idx["enhance"] == 0
    assert sup._consec_fail["enhance"] == 0


def test_reload_resets_restart_counter(tmp_path):
    si = _FakeInstance("enhance", tmp_path / "e.log", alive=False)
    sup = _make_supervisor([si])
    si.state.restarts = 9
    si.state.status = "stopped"                # was unloaded; now re-loaded (not disabled)

    assert sup._tick(si, set()) is True        # → "loaded by request" clean boot
    assert si.state.restarts == 0


def test_unload_clears_tripped_breaker(tmp_path):
    si = _FakeInstance("enhance", tmp_path / "e.log", alive=False)
    sup = _make_supervisor([si])
    sup._broken.add("enhance")
    si.state.status = "failed"

    sup._tick(si, {"enhance"})                  # user unloads the failed role
    assert "enhance" not in sup._broken         # breaker cleared
    assert si.state.status == "stopped"         # marked stopped so a re-load boots clean
