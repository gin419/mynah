"""Orphan-reaper ownership — the reaper may only kill THIS instance's engines.

SAFETY NOTE — read this before adding anything to this file
===========================================================
`manager._reap_orphan_engines()` and `Supervisor.run_foreground()` SIGKILL real
processes on the developer's machine. On 2026-08-20 a test that reached the
UNMOCKED reaper killed the live desktop instance: dictation, meeting and Enhance
all died with exit code -9 in the middle of a working session, because a
machine-wide `pgrep` sweep could tell "a Mynah engine" from "someone else's app"
but not "mine" from "another instance's".

So: never call `_reap_orphan_engines()` or `run_foreground()` from a test until
every process-touching seam is replaced. The autouse
`_never_touch_real_processes` fixture below neutralises all of them for this
module — `_pgrep`, `_pid_command`, `_kill_pid`, and the raw `subprocess.run`
they sit on — and each test then installs its own fake for the seam it
exercises. Add any NEW seam in manager.py to that fixture too.

What the tests pin: a Mynah engine is killed only when its ownership is proven,
and the proofs are a UNION (recorded child_pid ∪ our configured port), because
either one alone breaks a direction that matters — see
`_reap_orphan_engines.__doc__`.
"""
from __future__ import annotations

import re

import pytest

from mynah.config import Config, InstanceCfg
from mynah.supervisor import manager
from mynah.supervisor.state import InstanceState, SupervisorState

PY = "/Users/dev/.venv/bin/python"


def _engine_cmd(port: int, module: str = "mynah._engine_serve") -> str:
    return (f"{PY} -m {module} --host 127.0.0.1 --port {port} "
            f"--api-key k --model Qwen/Qwen3-ASR-0.6B --dtype float16")


def _relay_cmd(public: int, engine: int) -> str:
    return (f"{PY} -m mynah.relay --listen-host 127.0.0.1 --listen {public} "
            f"--upstream-host 127.0.0.1 --upstream {engine}")


def _legacy_cmd(port: int) -> str:
    return f"{PY} -m mlx_lm server --model Qwen/Qwen3.5-4B --host 127.0.0.1 --port {port}"


def _cfg(*ports: int, relay_ports: tuple[int, ...] = (), disabled_ports: tuple[int, ...] = ()) -> Config:
    insts = [InstanceCfg(role=f"r{p}", port=p) for p in ports]
    insts += [InstanceCfg(role=f"relay{p}", port=p, relay=True) for p in relay_ports]
    insts += [InstanceCfg(role=f"off{p}", port=p, enabled=False) for p in disabled_ports]
    return Config(instances=insts)


@pytest.fixture(autouse=True)
def _never_touch_real_processes(monkeypatch):
    """No test in this module may reach a real process. See the SAFETY NOTE."""
    def _forbidden(*args, **kwargs):
        raise AssertionError(f"test reached a real subprocess: {args!r}")

    monkeypatch.setattr(manager.subprocess, "run", _forbidden)
    monkeypatch.setattr(manager, "_pgrep", lambda pattern: set())
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "")
    monkeypatch.setattr(manager, "_kill_pid",
                        lambda pid: pytest.fail(f"unmocked _kill_pid({pid})"))
    monkeypatch.setattr(manager.state_mod, "read", lambda: None)
    monkeypatch.setattr(manager.state_mod, "pid_alive",
                        lambda pid: pytest.fail(f"unmocked pid_alive({pid})"))


def _reap(monkeypatch, procs: dict[int, str], cfg: Config | None = None,
          prior: SupervisorState | None = None) -> tuple[int, list[int]]:
    """Run the reaper against a fake process table. Returns (count, killed pids).

    `_pgrep` is faked by applying the REAL sweep patterns to the fake table, so
    the patterns themselves stay under test (Python's `re` and macOS pgrep agree
    on the POSIX-ERE subset the patterns are written in).
    """
    killed: list[int] = []
    monkeypatch.setattr(manager, "_pid_command", lambda pid: procs.get(pid, ""))
    monkeypatch.setattr(
        manager, "_pgrep",
        lambda pattern: {pid for pid, cmd in procs.items() if re.search(pattern, cmd)})
    monkeypatch.setattr(manager, "_kill_pid", lambda pid: killed.append(pid) or True)
    if prior is not None:
        monkeypatch.setattr(manager.state_mod, "read", lambda: prior)
        monkeypatch.setattr(manager.state_mod, "pid_alive", lambda pid: pid in procs)
    return manager._reap_orphan_engines(cfg), killed


# --- the 2026-08-20 regression ---------------------------------------------

def test_engine_of_another_instance_on_foreign_ports_is_spared(monkeypatch):
    """THE incident test: a second Mynah instance's engines are not ours."""
    procs = {29848: _engine_cmd(19765), 29849: _engine_cmd(19766, "mynah.diarize_serve"),
             29850: _engine_cmd(19767, "mynah._llm_serve")}
    count, killed = _reap(monkeypatch, procs, _cfg(8765, 8766, 8767))
    assert killed == []
    assert count == 0


def test_reaper_without_a_config_kills_only_recorded_children(monkeypatch):
    """No config = no port proof. A bare sweep hit is then unattributable, and
    unattributable must mean "leave it alone"."""
    count, killed = _reap(monkeypatch, {29848: _engine_cmd(8765)}, cfg=None)
    assert killed == []
    assert count == 0


# --- still does its job: orphans on OUR ports die ---------------------------

def test_orphan_on_our_port_is_reaped(monkeypatch):
    procs = {4242: _engine_cmd(8765)}
    count, killed = _reap(monkeypatch, procs, _cfg(8765, 8767))
    assert killed == [4242]
    assert count == 1


def test_orphan_relay_is_reaped_by_its_listen_port(monkeypatch):
    procs = {4242: _relay_cmd(8766, 18766)}
    _, killed = _reap(monkeypatch, procs, _cfg(8765, relay_ports=(8766,)))
    assert killed == [4242]


def test_orphan_engine_behind_a_relay_is_reaped_by_its_internal_port(monkeypatch):
    """A relayed instance's engine binds port+10000; that internal port is ours
    too, or the next generation's engine can never start."""
    procs = {4242: _engine_cmd(18766)}
    _, killed = _reap(monkeypatch, procs, _cfg(8765, relay_ports=(8766,)))
    assert killed == [4242]


def test_port_of_a_disabled_instance_still_counts_as_ours(monkeypatch):
    """Disabling a role does not disown the engine we spawned for it."""
    procs = {4242: _engine_cmd(8766)}
    _, killed = _reap(monkeypatch, procs, _cfg(8765, disabled_ports=(8766,)))
    assert killed == [4242]


# --- pass 1 (recorded pid) and pass 3 (legacy mlx_lm) are unchanged ---------

def test_recorded_child_pid_is_reaped_even_without_port_evidence(monkeypatch):
    """Our own supervisor.json is proof enough — it is how a child whose port
    we no longer recognise (config edited between generations) still gets
    cleaned up."""
    procs = {4242: _engine_cmd(19765)}
    prior = SupervisorState(pid=1, instances=[
        InstanceState(role="dictation", port=19765, model="m", child_pid=4242)])
    _, killed = _reap(monkeypatch, procs, _cfg(8765), prior=prior)
    assert killed == [4242]


def test_recorded_pid_recycled_onto_a_stranger_is_still_spared(monkeypatch):
    procs = {4242: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome Helper"}
    prior = SupervisorState(pid=1, instances=[
        InstanceState(role="dictation", port=8765, model="m", child_pid=4242)])
    count, killed = _reap(monkeypatch, procs, _cfg(8765), prior=prior)
    assert (count, killed) == (0, [])


def test_legacy_mlx_lm_on_our_port_is_reaped(monkeypatch):
    """Pass 3: pre-wrapper orphans are invisible to the module sweep and are
    caught by their port alone."""
    procs = {4242: _legacy_cmd(8767)}
    _, killed = _reap(monkeypatch, procs, _cfg(8767))
    assert killed == [4242]


def test_legacy_mlx_lm_on_a_foreign_port_is_spared(monkeypatch):
    procs = {4242: _legacy_cmd(19767)}
    _, killed = _reap(monkeypatch, procs, _cfg(8767))
    assert killed == []


def test_pgrep_hit_that_is_not_a_python_process_is_never_killed(monkeypatch):
    """Identity (A) is still checked before ownership (B)."""
    procs = {4242: "/Applications/Foo.app/Contents/MacOS/mlx_lm server --port 8767"}
    count, killed = _reap(monkeypatch, procs, _cfg(8767))
    assert (count, killed) == (0, [])


# --- port parsing: the boundary rules the sweep depends on ------------------

@pytest.mark.parametrize("cmd, expected", [
    (_engine_cmd(8765), {8765}),
    (_relay_cmd(8766, 18766), {8766, 18766}),
    (_legacy_cmd(8767), {8767}),
    (f"{PY} -m mynah._engine_serve --port=8765", {8765}),
    # trailing digits must not be swallowed: 87650 is NOT 8765
    (f"{PY} -m mynah._engine_serve --port 87650", {87650}),
    # host flags share the --listen/--upstream prefix but carry no port
    (f"{PY} -m mynah.relay --listen-host 0.0.0.0 --upstream-host 127.0.0.1", set()),
    (f"{PY} -m mynah._engine_serve --config /etc/x.toml", set()),
])
def test_argv_ports(cmd, expected):
    assert manager._argv_ports(cmd) == expected


def test_engine_whose_port_is_unreadable_is_spared(monkeypatch):
    """An argv we cannot parse a port out of is not evidence of anything."""
    procs = {4242: f"{PY} -m mynah._engine_serve --config /etc/x.toml"}
    count, killed = _reap(monkeypatch, procs, _cfg(8765))
    assert (count, killed) == (0, [])


def test_our_ports_covers_public_and_internal_ports():
    assert manager._our_ports(_cfg(8765, relay_ports=(8766,))) == {8765, 8766, 18766}
    assert manager._our_ports(None) == set()
