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

import os
import re
import subprocess
import sys

import pytest

from mynah import paths
from mynah.config import Config, InstanceCfg
from mynah.supervisor import instance as instance_mod
from mynah.supervisor import manager
from mynah.supervisor.instance import ServeInstance
from mynah.supervisor.state import InstanceState, SupervisorState

PY = "/Users/dev/.venv/bin/python"

# Captured before any fixture can stub them out, for the one test that is
# allowed to run the real thing (read-only `ps` on our own pid — see its
# docstring). `manager.subprocess` and this module's `subprocess` are the SAME
# module object, so the fixture's guard replaces `subprocess.run` for everyone;
# only a reference taken at import time still points at the real function.
_REAL_PID_ENVIRON = manager._pid_environ
_REAL_SUBPROCESS_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen  # subprocess.run() is built on it, so both must return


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
    monkeypatch.setattr(instance_mod.subprocess, "Popen", _forbidden)
    monkeypatch.setattr(manager, "_pgrep", lambda pattern: set())
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "")
    # No stamp by default — i.e. every candidate looks like a child of a
    # version that predates the stamp. `_pid_environ` needs its OWN stub: it
    # swallows exceptions by design, so the `subprocess.run` guard above would
    # be caught and silently degrade to "no stamp" instead of failing the test.
    monkeypatch.setattr(manager, "_pid_environ", lambda pid: "")
    monkeypatch.setattr(manager, "_kill_pid",
                        lambda pid: pytest.fail(f"unmocked _kill_pid({pid})"))
    monkeypatch.setattr(manager.state_mod, "read", lambda: None)
    monkeypatch.setattr(manager.state_mod, "pid_alive",
                        lambda pid: pytest.fail(f"unmocked pid_alive({pid})"))


def _reap(monkeypatch, procs: dict[int, str], cfg: Config | None = None,
          prior: SupervisorState | None = None,
          envs: dict[int, str] | None = None) -> tuple[int, list[int]]:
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
    if envs is not None:
        monkeypatch.setattr(manager, "_pid_environ", lambda pid: envs.get(pid, ""))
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


# --- layer 2: the $MYNAH_HOME ownership stamp -------------------------------

def _env_dump(cmd: str, home: str | None, tail: str = "LANG=en_US.UTF-8") -> str:
    """What `ps -Eww -o command=` prints: argv, then the environment."""
    stamp = f"{paths.home_env_var()}={home} " if home is not None else ""
    return f"{cmd} HF_HOME=/Users/dev/.cache/huggingface {stamp}{tail}".strip()


def test_engine_stamped_for_another_home_is_spared_on_our_own_ports(monkeypatch):
    """The veto. Two instances sharing a port set is a config collision, not a
    licence to kill: a stamp naming another home is positive proof of whose
    process this is, and outranks every port coincidence."""
    procs = {29848: _engine_cmd(8765), 29850: _engine_cmd(8767, "mynah._llm_serve")}
    envs = {pid: _env_dump(cmd, "/Users/dev/checkout/.mynah-test")
            for pid, cmd in procs.items()}
    count, killed = _reap(monkeypatch, procs, _cfg(8765, 8767), envs=envs)
    assert (count, killed) == (0, [])


def test_recorded_child_pid_stamped_elsewhere_is_spared(monkeypatch):
    """The veto outranks our own supervisor.json too — a recorded pid that now
    answers for another home is a recycled pid, not our child."""
    procs = {4242: _engine_cmd(8765)}
    envs = {4242: _env_dump(procs[4242], "/Users/dev/checkout/.mynah-test")}
    prior = SupervisorState(pid=1, instances=[
        InstanceState(role="dictation", port=8765, model="m", child_pid=4242)])
    count, killed = _reap(monkeypatch, procs, _cfg(8765), prior=prior, envs=envs)
    assert (count, killed) == (0, [])


def test_our_stamp_authorises_the_kill_without_port_evidence(monkeypatch, tmp_path):
    """A child of ours on a port since edited out of the config is still ours."""
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    procs = {4242: _engine_cmd(19765)}
    envs = {4242: _env_dump(procs[4242], str(tmp_path / "home"))}
    _, killed = _reap(monkeypatch, procs, _cfg(8765), envs=envs)
    assert killed == [4242]


def test_unstamped_child_of_an_older_version_still_dies_by_port(monkeypatch):
    """The upgrade path: orphans spawned before the stamp existed carry no
    stamp at all. If "has a stamp" were the only gate they would be immortal
    and would wedge our port forever."""
    procs = {4242: _engine_cmd(8765), 4243: _legacy_cmd(8767)}
    envs = {pid: _env_dump(cmd, None) for pid, cmd in procs.items()}
    count, killed = _reap(monkeypatch, procs, _cfg(8765, 8767), envs=envs)
    assert sorted(killed) == [4242, 4243]
    assert count == 2


def test_unreadable_environment_grants_no_proof(monkeypatch):
    """`ps -E` blocked/failed: no stamp, and the ports are not ours — spare."""
    procs = {4242: _engine_cmd(19765)}
    count, killed = _reap(monkeypatch, procs, _cfg(8765), envs={4242: ""})
    assert (count, killed) == (0, [])


def test_unreadable_environment_casts_no_veto(monkeypatch):
    """...but it must not block a kill the port evidence already justifies, or
    a machine where `ps -E` is unavailable could never reclaim its own port."""
    procs = {4242: _engine_cmd(8765)}
    _, killed = _reap(monkeypatch, procs, _cfg(8765), envs={4242: ""})
    assert killed == [4242]


# --- _home_stamp parsing ----------------------------------------------------

@pytest.mark.parametrize("home, dump, expected", [
    ("/Users/dev/.mynah", _env_dump("cmd", "/Users/dev/.mynah"), "ours"),
    ("/Users/dev/.mynah", _env_dump("cmd", "/Users/dev/.mynah-test"), "other"),
    # a longer foreign home must not match ours as a prefix, nor ours theirs
    ("/Users/dev/.mynah-test", _env_dump("cmd", "/Users/dev/.mynah"), "other"),
    # homes may contain spaces: anchoring on our exact value survives them
    ("/Users/dev/My Home/.mynah", _env_dump("cmd", "/Users/dev/My Home/.mynah"), "ours"),
    ("/Users/dev/My", _env_dump("cmd", "/Users/dev/My Home/.mynah"), "other"),
    # last variable in the dump: end-of-string is a valid boundary
    ("/Users/dev/.mynah", _env_dump("cmd", "/Users/dev/.mynah", tail=""), "ours"),
    # no stamp at all (pre-upgrade child) and no dump at all (ps unreadable)
    ("/Users/dev/.mynah", _env_dump("cmd", None), "unknown"),
    ("/Users/dev/.mynah", "", "unknown"),
])
def test_home_stamp(monkeypatch, home, dump, expected):
    monkeypatch.setattr(manager, "_pid_environ", lambda pid: dump)
    assert manager._home_stamp(4242, home) == expected


def test_home_stamp_never_raises_on_a_regex_hostile_home(monkeypatch):
    """Home paths are user data, not patterns."""
    home = "/Users/dev/.mynah (backup) [+]"
    monkeypatch.setattr(manager, "_pid_environ", lambda pid: _env_dump("cmd", home))
    assert manager._home_stamp(4242, home) == "ours"


# --- the other half: children are actually born with the stamp --------------

class _FakeProc:
    pid = 4242

    def poll(self):
        return 0


def test_engine_child_is_born_with_the_home_stamp(monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setenv("MYNAH_HOME", str(home))
    cfg = Config(instances=[InstanceCfg(role="dictation", port=8765)])
    si = ServeInstance(cfg, cfg.instances[0])
    captured = {}

    def fake_serve(spec, *, stdout, stderr):
        captured["env"] = dict(spec.env)
        return _FakeProc()

    monkeypatch.setattr(si.backend, "serve", fake_serve)
    si.start()
    si._log_fh.close()
    assert captured["env"][paths.home_env_var()] == str(home)
    assert "HF_HOME" in captured["env"]  # the pre-existing pin is untouched


def test_relay_child_is_born_with_the_home_stamp(monkeypatch, tmp_path):
    """The relay holds the PUBLIC port, so it is the process an orphan sweep
    most needs to attribute — it must carry the stamp too."""
    home = tmp_path / "home"
    monkeypatch.setenv("MYNAH_HOME", str(home))
    cfg = Config(instances=[InstanceCfg(role="meeting", port=8766, relay=True)])
    si = ServeInstance(cfg, cfg.instances[0])
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        return _FakeProc()

    monkeypatch.setattr(si.backend, "serve", lambda spec, **kw: _FakeProc())
    monkeypatch.setattr(instance_mod.subprocess, "Popen", fake_popen)
    si.start()
    si._relay_log_fh.close()
    assert captured["env"][paths.home_env_var()] == str(home)
    assert "PATH" in captured["env"]  # inherits the ambient env, plus the stamp


@pytest.mark.skipif(sys.platform != "darwin", reason="ps -E semantics are macOS's")
def test_ps_really_exposes_our_own_environment(monkeypatch):
    """The one platform assumption the stamp rests on, checked for real.

    Safe despite the SAFETY NOTE, and the ONLY test here allowed to spawn
    anything: it restores the subprocess seams and the real `_pid_environ` but
    never `_kill_pid` (which stays fatal), and the single command it runs is a
    read-only `ps` against THIS pytest process's own pid.

    Worth the exception because the failure it catches is silent: if macOS ever
    stops exposing a same-user process's environment, every stamp degrades to
    "unknown", the reaper quietly falls back to port evidence alone, and
    nothing else in this file would notice.
    """
    monkeypatch.setattr(manager.subprocess, "run", _REAL_SUBPROCESS_RUN)
    monkeypatch.setattr(manager.subprocess, "Popen", _REAL_POPEN)
    dump = _REAL_PID_ENVIRON(os.getpid())
    assert dump, "ps -Eww returned nothing for our own pid"
    assert "PATH=" in dump, f"no environment in the ps dump: {dump[:200]!r}"
