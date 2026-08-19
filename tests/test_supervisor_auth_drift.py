"""A 401/403 health probe is auth drift, not a wedged engine — never restart it.

The most expensive link in the 2026-08-18 chain, because it turned a config bug
into a self-inflicted outage. The supervisor probed `/v1/models` with the SAME
empty api_key it had spawned the engine with, so of course the engine answered
403. The old code read any non-200 as "alive but wedged", waited three ticks, and
force-restarted — five times, straight into the crash-loop breaker. A perfectly
healthy engine was killed repeatedly by its own babysitter, and the thousands of
403s in engine-dictation.log were all the supervisor talking to itself.

A restart can never fix a key mismatch: the new child gets handed the same stale
key. So this path must cost no restart budget and trip no breaker — it must
report the real reason and wait for the config to be fixed (which the reload
path then acts on).

CROSS-REPO CONTRACT (checked against ~/Repo/mynah-app/Sources, read-only):
`run/supervisor.json`'s `status` is decoded by Swift as a plain String, so a new
value would not break decoding — but it WOULD break behavior. SetupStatus.swift
(`conclusiveDictationFailure`), Preflight.swift and OnboardingController.swift
all treat "not failed and not stopped" as "still starting", so a novel status
would leave the user staring at a spinner with the explanation hidden. We
therefore stay inside the existing vocabulary ("failed") and put the diagnosis in
`last_error`, which the app already renders verbatim.
"""
from __future__ import annotations

import types

import pytest

from mynah.backends.base import Health
from mynah.supervisor import manager
from mynah.supervisor.manager import Supervisor, _MAX_RESTARTS
from mynah.supervisor.state import InstanceState


class _Instance:
    """ServeInstance stand-in whose probe result the test drives directly."""

    def __init__(self, role: str = "dictation", probe: Health | None = None):
        self.inst = types.SimpleNamespace(role=role, model="m", port=8765, warmup=False)
        self.state = InstanceState(role=role, port=8765, model="m")
        self.state.status = "ready"
        self.state.ready = True
        self.probe = probe if probe is not None else Health(ok=True, status=200)
        self.stopped = 0

    def is_alive(self) -> bool:
        return True

    def health(self) -> Health:
        return self.probe

    def start(self) -> None:
        pass

    def stop(self, timeout_s: float = 0.0) -> None:
        self.stopped += 1


def _supervisor(*instances):
    sup = Supervisor.__new__(Supervisor)   # __init__ needs a real Config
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
    sup._persist = lambda: None
    sup._model_missing = lambda si: None
    sup.restarted = []
    sup._restart = lambda si: sup.restarted.append(si.inst.role)
    sup._boot = lambda si: None
    return sup


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(manager.time, "sleep", lambda *_a, **_k: None)


# --------------------------------------------------------- the probe carries WHY
@pytest.mark.parametrize("code", [401, 403])
def test_auth_status_is_recognised(code):
    h = Health(ok=False, status=code)
    assert not h
    assert h.auth_failed


@pytest.mark.parametrize("code", [404, 500, 503, None])
def test_everything_else_is_ordinary_unhealthiness(code):
    assert not Health(ok=False, status=code).auth_failed


def test_health_is_still_bool_ish():
    """Every existing `if backend.health(...)` call site keeps working."""
    assert bool(Health(ok=True, status=200)) is True
    assert bool(Health(ok=False, status=403)) is False


# ------------------------------------------------- no restart, no budget, no breaker
@pytest.mark.parametrize("code", [401, 403])
def test_auth_failure_never_restarts(code):
    si = _Instance(probe=Health(ok=False, status=code))
    sup = _supervisor(si)
    for _ in range(10):            # ~50s — far past the 3-tick wedged threshold
        sup._tick(si, set())
    assert sup.restarted == []
    assert si.stopped == 0
    assert si.state.restarts == 0


def test_auth_failure_burns_no_crash_loop_budget():
    """Five forced restarts is exactly what tripped the breaker on 2026-08-18."""
    si = _Instance(probe=Health(ok=False, status=403))
    sup = _supervisor(si)
    for _ in range(_MAX_RESTARTS * 3):
        sup._tick(si, set())
    assert sup._consec_fail.get("dictation", 0) == 0
    assert sup._backoff_idx.get("dictation", 0) == 0
    assert "dictation" not in sup._broken
    assert sup._unhealthy_count.get("dictation", 0) == 0


def test_auth_failure_is_reported_as_config_drift():
    si = _Instance(probe=Health(ok=False, status=403))
    sup = _supervisor(si)
    assert sup._tick(si, set()) is True
    assert si.state.ready is False
    assert "rejected our api_key" in si.state.last_error
    assert "403" in si.state.last_error
    assert "config" in si.state.last_error.lower()


def test_status_stays_inside_the_app_s_vocabulary():
    """The Swift app treats anything but failed/stopped as "still starting", so a
    new status value would hide this behind a permanent spinner. See the module
    docstring for the exact call sites this was checked against."""
    si = _Instance(probe=Health(ok=False, status=403))
    sup = _supervisor(si)
    sup._tick(si, set())
    assert si.state.status in ("failed", "stopped")


def test_auth_failure_is_logged_once_not_every_tick(capsys):
    si = _Instance(probe=Health(ok=False, status=403))
    sup = _supervisor(si)
    sup._tick(si, set())
    assert "rejected our api_key" in capsys.readouterr().out
    for _ in range(5):
        assert sup._tick(si, set()) is False   # steady state: no churn, no log
    assert capsys.readouterr().out == ""


# --------------------------------------------- ordinary unhealthiness is UNCHANGED
def test_a_wedged_engine_is_still_force_restarted():
    """The wedged-uvicorn self-heal must not be collateral damage."""
    si = _Instance(probe=Health(ok=False, status=None, detail="ConnectError"))
    sup = _supervisor(si)
    for _ in range(3):
        sup._tick(si, set())
    assert sup.restarted == ["dictation"]
    assert "unhealthy" in si.state.last_error


def test_a_404_is_still_treated_as_unhealthy():
    """The mlxlm /v1/v1/models regression answered 404 — still restartable."""
    si = _Instance(probe=Health(ok=False, status=404))
    sup = _supervisor(si)
    for _ in range(3):
        sup._tick(si, set())
    assert sup.restarted == ["dictation"]


# -------------------------------------------------------------------- recovery
def test_recovery_clears_the_drift_marker():
    si = _Instance(probe=Health(ok=False, status=403))
    sup = _supervisor(si)
    sup._tick(si, set())
    assert "dictation" in sup._auth_drift

    si.probe = Health(ok=True, status=200)     # supervisor reloaded the real key
    sup._tick(si, set())
    assert "dictation" not in sup._auth_drift

    si.probe = Health(ok=False, status=403)    # a NEW drift must log again
    assert sup._tick(si, set()) is True
    assert "dictation" in sup._auth_drift


def test_a_dead_process_still_restarts_even_after_drift():
    """Auth drift parks the role; it must not make a genuinely dead engine sticky."""
    si = _Instance(probe=Health(ok=False, status=403))
    sup = _supervisor(si)
    sup._tick(si, set())
    si.is_alive = lambda: False
    sup._tick(si, set())
    assert sup.restarted == ["dictation"]


# --------------------------------------------- the human-facing surfaces say so too
def _config_at(tmp_path, monkeypatch, port: int):
    """An isolated config whose dictation instance points at `port`."""
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah import config, paths

    config.init()
    text = paths.config_path().read_text(encoding="utf-8")
    paths.atomic_write_text(paths.config_path(), text.replace("port    = 8765", f"port    = {port}"))


@pytest.fixture
def rejecting_server():
    """A local server that answers 403 to /v1/models — an engine with a different key."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class _H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(403)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.server_address[1]
    srv.shutdown()


def test_mynah_status_says_AUTH_not_DOWN(tmp_path, monkeypatch, capsys, rejecting_server):
    """`mynah status` printing DOWN for a running-but-rejecting engine is what
    made 2026-08-18 take 39 hours to diagnose."""
    from argparse import Namespace

    from mynah import cli

    _config_at(tmp_path, monkeypatch, rejecting_server)
    monkeypatch.setattr(cli.launchd, "is_installed", lambda: False)
    assert cli.cmd_status(Namespace()) == 0
    out = capsys.readouterr().out
    assert "[AUTH]" in out
    assert "rejected the api key" in out
    assert "403" in out


def test_doctor_port_row_names_the_key_mismatch(tmp_path, monkeypatch, rejecting_server):
    """Without this the port lands in the "in use by another process" bucket,
    sending the reader hunting for a squatter that isn't there."""
    from mynah import doctor

    _config_at(tmp_path, monkeypatch, rejecting_server)
    rows = [c for c in doctor.run_checks() if c.name.startswith(f"port {rejecting_server}")]
    assert rows, "the configured port must still produce a row"
    assert rows[0].level == doctor.WARN
    assert "rejects the config's api_key" in rows[0].detail
    assert "another process" not in rows[0].detail
