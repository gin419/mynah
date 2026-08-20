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

import json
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
    sup._awaiting_model = set()
    sup._port_conflict = set()
    sup._auth_drift = set()
    sup.instances = list(instances)
    sup._persist = lambda: None   # no on-disk state during the test
    sup._boot = lambda si: None   # boot is a no-op; engine stays not-ready
    sup._model_missing = lambda si: None  # model present unless a test says otherwise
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


# ---- pre-boot model-presence gate (fresh-account regression) -----------------


def test_boot_parks_role_when_model_missing(tmp_path):
    """A missing model must not spawn/crash-loop: park as 'failed' with a
    human-readable reason and consume NO restart budget."""
    si = _FakeInstance("dictation", tmp_path / "d.log")
    sup = _make_supervisor([si])
    sup._model_missing = lambda _si: "model qwen3-asr-0.6b not downloaded — open Mynah > Models"
    sup._boot = Supervisor._boot.__get__(sup)   # the real _boot (gated)

    sup._boot(si)

    assert si.state.status == "failed"
    assert "not downloaded" in si.state.last_error
    assert "dictation" in sup._awaiting_model
    assert si.state.restarts == 0
    assert sup._consec_fail.get("dictation", 0) == 0


def test_parked_role_never_restarts_then_auto_boots_when_model_appears(tmp_path):
    si = _FakeInstance("dictation", tmp_path / "d.log", alive=False)
    sup = _make_supervisor([si])
    missing = {"v": "model qwen3-asr-0.6b not downloaded"}
    sup._model_missing = lambda _si: missing["v"]
    sup._awaiting_model.add("dictation")
    si.state.status = "failed"
    si.state.restarts = 4                       # from a pre-gate crash-loop

    # still missing: no restart attempts, budget untouched
    assert sup._tick(si, set()) is False
    assert sup._consec_fail.get("dictation", 0) == 0
    assert si.state.restarts == 4

    # the wizard download lands → auto-boot with fresh counters
    missing["v"] = None
    booted = []
    sup._boot = lambda s: booted.append(s)
    assert sup._tick(si, set()) is True
    assert booted == [si]
    assert si.state.restarts == 0
    assert "dictation" not in sup._awaiting_model


def test_broken_role_with_missing_model_moves_to_gate(tmp_path):
    """A role that crash-looped into the breaker BECAUSE its model is absent
    must come back automatically once the model is downloaded."""
    si = _FakeInstance("dictation", tmp_path / "d.log", alive=False)
    sup = _make_supervisor([si])
    sup._broken.add("dictation")
    si.state.status = "failed"
    sup._model_missing = lambda _si: "model qwen3-asr-0.6b not downloaded"

    assert sup._tick(si, set()) is True
    assert "dictation" not in sup._broken
    assert "dictation" in sup._awaiting_model
    assert "not downloaded" in si.state.last_error

    # …and once present, the gate boots it (previous test covers the counters)
    sup._model_missing = lambda _si: None
    booted = []
    sup._boot = lambda s: booted.append(s)
    assert sup._tick(si, set()) is True
    assert booted == [si]


def test_broken_role_with_model_present_stays_broken(tmp_path):
    """The gate must NOT auto-revive roles broken for other reasons (a genuine
    engine bug keeps requiring an explicit re-load)."""
    si = _FakeInstance("enhance", tmp_path / "e.log", alive=False)
    sup = _make_supervisor([si])
    sup._broken.add("enhance")
    si.state.status = "failed"

    assert sup._tick(si, set()) is False
    assert "enhance" in sup._broken


def test_retry_marker_clears_tripped_breaker(tmp_path, monkeypatch):
    """The app-side recovery path: {"retry": [role]} in control.json must clear
    the breaker + counters and boot the role NOW (model present), and the
    supervisor must rewrite control.json without the retry key while every
    other key (e.g. disabled) survives. Mirrors test_unload_clears_tripped_breaker
    but through the cross-repo control-file protocol."""
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah import paths
    from mynah.supervisor import control

    si = _FakeInstance("enhance", tmp_path / "e.log", alive=False)
    (tmp_path / "e.log").write_text("boom\n")
    sup = _make_supervisor([si])           # _model_missing → None: model PRESENT

    for _ in range(_MAX_RESTARTS + 1):     # trip the breaker
        sup._restart(si)
    assert "enhance" in sup._broken and si.state.status == "failed"

    # the app requests recovery, merging retry into the existing control keys
    paths.ensure_dirs()
    (paths.run_dir() / "control.json").write_text(
        json.dumps({"disabled": ["meeting"], "retry": ["enhance"]}), encoding="utf-8")

    booted = []
    sup._boot = lambda s: booted.append(s)
    retry = control.consume_retry()        # the monitor loop's consume step
    assert sup._tick(si, control.read_disabled(), retry) is True

    assert booted == [si]                  # role boots now
    assert "enhance" not in sup._broken    # breaker cleared
    assert sup._consec_fail["enhance"] == 0      # counters reset
    assert sup._backoff_idx["enhance"] == 0
    assert si.state.restarts == 0

    data = json.loads((paths.run_dir() / "control.json").read_text(encoding="utf-8"))
    assert "retry" not in data             # one-shot: consumed on the tick
    assert data["disabled"] == ["meeting"] # other keys survive the rewrite


def test_crash_reason_skips_mlxlm_deprecation_banner(tmp_path):
    """The mlx_lm deprecation banner is printed on every launch — last_error
    must carry the real terminal exception, not the banner."""
    log = tmp_path / "engine-enhance.log"
    log.write_text(
        "huggingface_hub.errors.LocalEntryNotFoundError: cannot find the requested files\n"
        "Calling `python -m mlx_lm.server...` directly is deprecated."
        " Use `python -m mlx_lm server ...` instead.\n"
    )
    si = _FakeInstance("enhance", log)
    sup = _make_supervisor([si])

    sup._restart(si)

    assert "LocalEntryNotFoundError" in si.state.last_error
    assert "deprecated" not in si.state.last_error


def test_set_disabled_preserves_pending_retry(tmp_path, monkeypatch):
    """Protocol symmetry: `mynah models load/unload` (control.set_disabled) must
    merge into control.json, not clobber it — a pending one-shot "retry" written
    by the app in the ≤5s window before the supervisor tick has to survive."""
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah import paths
    from mynah.supervisor import control

    paths.ensure_dirs()
    (paths.run_dir() / "control.json").write_text(
        json.dumps({"retry": ["enhance"], "disabled": ["meeting"]}), encoding="utf-8")

    control.set_disabled("dictation", True)
    data = json.loads((paths.run_dir() / "control.json").read_text(encoding="utf-8"))
    assert data["retry"] == ["enhance"]            # pending request survives
    assert sorted(data["disabled"]) == ["dictation", "meeting"]

    control.set_disabled("meeting", False)
    data = json.loads((paths.run_dir() / "control.json").read_text(encoding="utf-8"))
    assert data["retry"] == ["enhance"]
    assert data["disabled"] == ["dictation"]

    assert control.consume_retry() == {"enhance"}  # then fires exactly once
    data = json.loads((paths.run_dir() / "control.json").read_text(encoding="utf-8"))
    assert "retry" not in data and data["disabled"] == ["dictation"]
