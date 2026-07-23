"""Port-conflict prevention: the fixes for the first-run EADDRINUSE storm.

Root cause (logs 2026-07-02 / 07-14): overlapping supervisor generations left
an orphan engine holding a port; each new child then finished a full model
warmup before dying at bind, while the orphan's health 200s made every doomed
boot look "ready" (so backoff never escalated and the breaker never tripped).

These tests pin the four defenses:
  1. singleton flock — a second supervisor exits instead of dueling;
  2. orphan reap by RECORDED pid (identity-checked, catches raw mlx_lm);
  3. pre-spawn port gate — reclaim stale mynah listeners, fail fast (with the
     real diagnosis, preserved across _restart) on foreign ones;
  4. wait_until_ready refuses a "ready" verdict from a foreign listener.
"""
from __future__ import annotations

import types

import pytest

from mynah.supervisor import instance as instance_mod
from mynah.supervisor import manager
from mynah.supervisor.instance import ServeInstance
from mynah.supervisor.manager import Supervisor
from mynah.supervisor.state import InstanceState, SupervisorState


class _FakeProc:
    def __init__(self, pid=111, returncode=None):
        self.pid = pid
        self.returncode = returncode

    def poll(self):
        return self.returncode


class _FakeInstance:
    def __init__(self, role="dictation", port=18765, relay=False):
        self.inst = types.SimpleNamespace(role=role, model="m", port=port,
                                          relay=relay, engine_port=port + 10000,
                                          warmup=False)
        self.state = InstanceState(role=role, port=port, model="m")
        self.proc = None
        self.started = False

    def is_alive(self):
        return False

    def start(self):
        self.started = True

    def stop(self, timeout_s=0.0):
        pass


def _make_supervisor(instances):
    sup = Supervisor.__new__(Supervisor)
    sup._stop = False
    sup._backoff_idx = {}
    sup._unhealthy_count = {}
    sup._consec_fail = {}
    sup._healthy_ticks = {}
    sup._broken = set()
    sup._awaiting_model = set()
    sup._port_conflict = set()
    sup.instances = list(instances)
    sup._persist = lambda: None
    sup._model_missing = lambda si: None
    return sup


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(manager.time, "sleep", lambda *_a, **_k: None)


# --- 1. singleton lock ------------------------------------------------------

def test_second_supervisor_cannot_take_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(manager.paths, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(manager.paths, "ensure_dirs", lambda: None)
    first = manager.acquire_singleton_lock()
    assert first is not None
    assert manager.acquire_singleton_lock() is None  # held → loser gets None
    first.close()
    third = manager.acquire_singleton_lock()          # released → next one wins
    assert third is not None
    third.close()


# --- 2. own-vs-foreign command classification -------------------------------

@pytest.mark.parametrize("cmd,ours", [
    ("/venv/bin/python -m mynah._engine_serve --port 8765", True),
    ("/venv/bin/python -m mynah.diarize_serve", True),
    ("/venv/bin/python -m mynah.relay --listen 8766", True),
    ("/venv/bin/python -m mynah._llm_serve --port 8767", True),
    ("/venv/bin/python -m mlx_lm server --model x --port 8767", True),  # legacy spawn
    ("/Applications/OtherApp.app/Contents/MacOS/OtherApp --serve", False),
    ("", False),
])
def test_is_engine_command(cmd, ours):
    assert manager._is_engine_command(cmd) is ours


# --- 3. pre-spawn port gate -------------------------------------------------

def test_gate_passes_when_port_free(monkeypatch):
    monkeypatch.setattr(manager, "_port_bound", lambda port: False)
    sup = _make_supervisor([])
    assert sup._port_conflict_error(_FakeInstance()) is None


def test_gate_reclaims_stale_mynah_listener(monkeypatch):
    bound = {18765: True}
    killed = []
    monkeypatch.setattr(manager, "_port_bound", lambda port: bound.get(port, False))
    monkeypatch.setattr(manager, "listener_pids", lambda port: [4242])
    monkeypatch.setattr(manager, "_pid_command",
                        lambda pid: "python -m mynah._engine_serve --port 18765")
    monkeypatch.setattr(manager, "_kill_pid",
                        lambda pid: (killed.append(pid), bound.update({18765: False}))[0] or True)
    sup = _make_supervisor([])
    assert sup._port_conflict_error(_FakeInstance()) is None
    assert killed == [4242]


def test_gate_fails_fast_on_foreign_listener(monkeypatch):
    killed = []
    monkeypatch.setattr(manager, "_port_bound", lambda port: True)
    monkeypatch.setattr(manager, "listener_pids", lambda port: [777])
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "SomeOtherApp --serve")
    monkeypatch.setattr(manager, "_kill_pid", lambda pid: killed.append(pid) or True)
    sup = _make_supervisor([])
    err = sup._port_conflict_error(_FakeInstance())
    assert err and "in use by another app" in err and "777" in err
    assert killed == []  # never kill what isn't ours


def test_gate_checks_both_ports_of_a_relayed_instance(monkeypatch):
    probed = []
    monkeypatch.setattr(manager, "_port_bound",
                        lambda port: probed.append(port) or False)
    sup = _make_supervisor([])
    assert sup._port_conflict_error(_FakeInstance(port=18766, relay=True)) is None
    assert probed == [18766, 28766]  # public + hidden engine port


def test_boot_parks_role_with_port_diagnosis_and_never_spawns(monkeypatch):
    monkeypatch.setattr(manager, "_port_bound", lambda port: True)
    monkeypatch.setattr(manager, "listener_pids", lambda port: [777])
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "SomeOtherApp")
    si = _FakeInstance()
    sup = _make_supervisor([si])
    sup._boot(si)
    assert si.started is False              # no model warmup burned on a doomed boot
    assert si.state.status == "failed"
    assert "in use by another app" in si.state.last_error
    assert si.inst.role in sup._port_conflict


def test_restart_preserves_port_conflict_diagnosis(monkeypatch):
    si = _FakeInstance()
    si.state.last_error = "port 18765 is in use by another app (pid 777: X)"
    sup = _make_supervisor([si])
    sup._port_conflict.add(si.inst.role)
    sup._boot = lambda _si: None
    sup._crash_reason = lambda _si: "exit code 1; stale log noise"
    sup._restart(si)
    assert "in use by another app" in si.state.last_error  # not overwritten


# --- reap by recorded pid ---------------------------------------------------

def _no_pgrep(monkeypatch):
    monkeypatch.setattr(manager.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(stdout="", returncode=1))


def test_reap_kills_recorded_child_verified_as_engine(monkeypatch):
    _no_pgrep(monkeypatch)
    prior = SupervisorState(pid=1, instances=[
        InstanceState(role="enhance", port=8767, model="m", child_pid=4242)])
    monkeypatch.setattr(manager.state_mod, "read", lambda: prior)
    monkeypatch.setattr(manager.state_mod, "pid_alive", lambda pid: pid == 4242)
    monkeypatch.setattr(manager, "_pid_command",
                        lambda pid: "python -m mlx_lm server --model x --port 8767")
    killed = []
    monkeypatch.setattr(manager, "_kill_pid", lambda pid: killed.append(pid) or True)
    assert manager._reap_orphan_engines() == 1
    assert killed == [4242]


def test_reap_spares_recycled_pid_running_someone_else(monkeypatch):
    _no_pgrep(monkeypatch)
    prior = SupervisorState(pid=1, instances=[
        InstanceState(role="enhance", port=8767, model="m", child_pid=4242)])
    monkeypatch.setattr(manager.state_mod, "read", lambda: prior)
    monkeypatch.setattr(manager.state_mod, "pid_alive", lambda pid: True)
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "Google Chrome Helper")
    killed = []
    monkeypatch.setattr(manager, "_kill_pid", lambda pid: killed.append(pid) or True)
    assert manager._reap_orphan_engines() == 0
    assert killed == []


# --- 4. readiness refuses a foreign listener --------------------------------

def _serve_instance(listener, monkeypatch):
    si = ServeInstance.__new__(ServeInstance)
    si.inst = types.SimpleNamespace(role="dictation", port=18765, relay=False,
                                    engine_port=18765)
    si.state = InstanceState(role="dictation", port=18765, model="m")
    si.proc = _FakeProc(pid=111)
    si.relay_proc = None
    monkeypatch.setattr(instance_mod, "listener_pids", lambda port: listener)
    si.health = lambda: True        # a listener answers — but WHOSE?
    si.is_alive = lambda: True
    return si


def test_ready_when_our_child_listens(monkeypatch):
    si = _serve_instance([111], monkeypatch)
    assert si.wait_until_ready(timeout_s=0.2, poll_s=0.01) is True
    assert si.state.ready is True


def test_not_ready_when_foreign_listener_answers(monkeypatch):
    si = _serve_instance([999], monkeypatch)
    monkeypatch.setattr(instance_mod.time, "sleep", lambda *_a: None)
    assert si.wait_until_ready(timeout_s=0.1, poll_s=0.01) is False
    assert si.state.ready is False


def test_lsof_unavailable_fails_open(monkeypatch):
    si = _serve_instance([], monkeypatch)   # listener_pids -> [] (unknowable)
    assert si.wait_until_ready(timeout_s=0.2, poll_s=0.01) is True
