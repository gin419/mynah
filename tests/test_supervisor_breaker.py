"""Crash-loop breaker + last_error capture for the supervisor.

Drives Supervisor._restart with a fake, always-dead engine (no real subprocesses)
to prove three things the old code got wrong:
  1. a crash records WHY into last_error (was empty after 147 crashes);
  2. backoff escalates 1→2→4→8… instead of being stuck at "in 1s";
  3. after _MAX_RESTARTS the breaker trips to "failed" and stops hammering.
"""
from __future__ import annotations

import types

import pytest

from mynah.supervisor import manager
from mynah.supervisor.manager import Supervisor, _MAX_RESTARTS
from mynah.supervisor.state import InstanceState


class _FakeProc:
    def __init__(self, returncode: int = 1):
        self.returncode = returncode

    def poll(self):
        return self.returncode


class _FakeInstance:
    """A ServeInstance stand-in: a dead engine that never comes back ready."""

    def __init__(self, role: str, log_path):
        self.inst = types.SimpleNamespace(role=role, model="m", port=1, warmup=False)
        self.state = InstanceState(role=role, port=1, model="m")
        self.proc = _FakeProc(returncode=1)
        self.log_path = log_path

    def is_alive(self) -> bool:
        return False  # always dead → every _restart sees a crash

    def stop(self, timeout_s: float = 0.0) -> None:
        pass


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
    # the useful line is kept; the routine access-log line is skipped
    assert "ValueError: model id is empty" in si.state.last_error
    assert "engine-enhance.log" in si.state.last_error


def test_backoff_escalates_not_stuck_at_1s(tmp_path):
    log = tmp_path / "engine-enhance.log"
    log.write_text("boom\n")
    si = _FakeInstance("enhance", log)
    sup = _make_supervisor([si])

    seen = []
    for _ in range(4):
        sup._restart(si)
        seen.append(sup._backoff_idx["enhance"])
    # each failed restart pushes the backoff index up, never resets to 0
    assert seen == [1, 2, 3, 4]


def test_breaker_trips_after_max_restarts(tmp_path):
    log = tmp_path / "engine-enhance.log"
    log.write_text("boom\n")
    si = _FakeInstance("enhance", log)
    sup = _make_supervisor([si])

    for _ in range(_MAX_RESTARTS):
        sup._restart(si)
        assert "enhance" not in sup._broken   # still trying
        assert si.state.status != "failed"

    # the next failure trips the breaker
    sup._restart(si)
    assert "enhance" in sup._broken
    assert si.state.status == "failed"
    assert "giving up" in si.state.last_error
    assert str(_MAX_RESTARTS) in si.state.last_error

    # …and it stops hammering: further _restart calls don't bump the restart count
    restarts_at_trip = si.state.restarts
    sup._restart(si)
    assert si.state.restarts == restarts_at_trip
