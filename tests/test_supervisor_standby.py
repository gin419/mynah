"""Zero engines because the user asked for zero engines: stand by, don't exit.

The seventh and last self-exit path out of the 2026-08-18 outage, closed on
2026-08-20. `run_foreground()` used to end with

    if not self.instances and not self._degraded:
        print("No enabled instances in config. Nothing to supervise.", …)
        return 1

so a config that loads perfectly but has every `[[instances]]` block at
`enabled = false` died on boot — and launchd (`KeepAlive={SuccessfulExit:False}`,
default ~10s) brought it straight back to die again. Identical disease to the
broken-config path fixed in DECISIONS §18: the process died BEFORE writing
`run/supervisor.json`, so the app had nothing to read and showed a spinner
instead of the one-line truth. And this case is the more unjust of the two —
the user deliberately switched the engines off; that is a legitimate setting,
not a fault.

The contract pinned here (DECISIONS §19):
  * a config that enables nothing yields a live supervisor with ZERO engines;
  * it is published as `standby` in supervisor.json — a record SEPARATE from
    `config_error`, because "you chose this" and "this is broken" must never
    look alike to any reader;
  * `standby` is derived on every snapshot, so it can never be a stale lie;
  * the existing mtime-reload heals it: re-enable an instance and it boots on
    the next tick, no restart;
  * the runtime unload channel (run/control.json, `mynah models unload`, the
    app's stop button) is NOT this path and must never set `standby`;
  * `mynah status` and `mynah doctor` state it accurately and calmly.

SAFETY NOTE for anyone extending this file: `_reap_orphan_engines` pgreps the
WHOLE machine and SIGKILLs anything engine-shaped, ignoring MYNAH_HOME. Every
test here drives `run_foreground`, so the stub is installed autouse below —
on 2026-08-20 a test that reached the real one killed the engines the developer
was using at that moment.
"""
from __future__ import annotations

import json
import os
from argparse import Namespace

import pytest

from mynah.supervisor import manager
from mynah.supervisor import state as sstate
from mynah.supervisor.manager import Supervisor


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    yield tmp_path


@pytest.fixture(autouse=True)
def never_touch_real_processes(monkeypatch):
    """Autouse, not per-test, and deliberately so — see the SAFETY NOTE above.

    `_reap_orphan_engines` is stubbed because `run_foreground` calls it on every
    boot; `_kill_pid` is stubbed to a hard failure so that even a future edit
    which calls the reaper directly cannot signal a real process.
    """
    monkeypatch.setattr(manager, "_reap_orphan_engines", lambda cfg=None: 0)
    monkeypatch.setattr(manager, "_kill_pid",
                        lambda pid: pytest.fail(f"a test tried to SIGKILL pid {pid}"))


# ------------------------------------------------------------------------ helpers
def _set_enabled(role: str, enabled: bool) -> None:
    """Toggle a role through the REAL CLI edit (atomic write, new inode).

    Mutating a `Config` in memory would not move `config_stamp()`, and half of
    what is under test here is the supervisor noticing the file changed.
    """
    from mynah import cli

    assert cli.cmd_instance(Namespace(role=role, enable=enabled)) == 0


def _disable_everything() -> None:
    from mynah import config

    config.init()
    for inst in config.load().instances:
        _set_enabled(inst.role, False)
    assert config.load().enabled_instances() == []


def _standby_supervisor() -> Supervisor:
    """Exactly what `supervise()` builds for a config that enables nothing."""
    from mynah import config

    _disable_everything()
    stamp = manager.config_stamp()
    sup = Supervisor(config.load(), cfg_stamp=stamp)
    assert sup.instances == []
    return sup


def _run_ticks(sup: Supervisor, monkeypatch, n: int = 1, on_tick=None) -> list[float]:
    """Drive the real monitor loop for `n` iterations, then stop it.

    `time.sleep` is the loop's only blocking call, so replacing it is enough to
    run the genuine `run_foreground` body in a unit test — no threads, no
    wall-clock waiting, and no chance of a test hanging the suite.
    """
    slept: list[float] = []

    def fake_sleep(seconds):
        slept.append(seconds)
        if on_tick is not None:
            on_tick(len(slept))
        if len(slept) >= n:
            sup._stop = True

    monkeypatch.setattr(manager.time, "sleep", fake_sleep)
    return slept


def _run_capturing(sup: Supervisor, monkeypatch, n: int = 1, on_tick=None) -> list:
    """Drive the loop and return what run/supervisor.json held at each tick.

    Inside the loop is the ONLY place a live supervisor's published state can be
    observed: `_shutdown()` deletes the file on a clean exit, deliberately, so a
    stopped service never leaves behind a file claiming it is running.
    `snaps[0]` is what the boot wrote; `snaps[i]` is the state after tick i.
    """
    from mynah import paths

    snaps: list = []

    def tick(i):
        p = paths.state_file()
        snaps.append(json.loads(p.read_text(encoding="utf-8")) if p.exists() else None)
        if on_tick is not None:
            on_tick(i)

    _run_ticks(sup, monkeypatch, n=n, on_tick=tick)
    assert sup.run_foreground() == 0
    return snaps


# ----------------------------------------------------------- it stays up and says why
def test_a_config_that_enables_nothing_does_not_exit(tmp_home, monkeypatch, capsys):
    """The whole fix: no `return 1`, hence no launchd respawn loop."""
    sup = _standby_supervisor()
    slept = _run_ticks(sup, monkeypatch)
    assert sup.run_foreground() == 0   # 0 = SuccessfulExit, launchd stays out of it
    assert slept == [5.0]              # it really did reach the monitor loop
    out = capsys.readouterr().out
    assert "standing by" in out
    assert "not a fault" in out


def test_the_reason_reaches_supervisor_json_before_it_waits(tmp_home, monkeypatch):
    """The app reads this file and nothing else; it must be there by the time we
    are merely waiting, not only after something changes."""
    sup = _standby_supervisor()
    raw = _run_capturing(sup, monkeypatch)[0]
    assert raw is not None            # published BEFORE the first sleep, not later
    assert raw["instances"] == []
    assert raw["config_error"] is None
    assert raw["standby"]["reason"] == "no_enabled_instances"
    assert raw["standby"]["path"].endswith("config.toml")
    assert raw["standby"]["since"] > 0
    # A human must be able to act on this without reading any code.
    assert "mynah instance enable" in raw["standby"]["message"]


def test_supervisor_json_stays_decodable_by_an_older_reader(tmp_home, monkeypatch):
    """Cross-repo contract (see state.py): we only ADD a top-level key.

    The Swift side decodes `pid`/`started_at`/`instances` and ignores everything
    it does not know — proven in production by `child_pid`, which has never been
    in its model. A reader that predates `standby` must still decode this file.
    """
    sup = _standby_supervisor()
    raw = _run_capturing(sup, monkeypatch)[0]
    assert {"pid", "started_at", "instances"} <= set(raw)   # nothing removed
    assert isinstance(raw["pid"], int) and isinstance(raw["instances"], list)
    assert raw["standby"]["reason"] == "no_enabled_instances"   # only added


def test_entering_standby_while_running_is_logged_exactly_once(tmp_home, monkeypatch, capsys):
    """Disabling the LAST instance in a running service reaches the same state
    through a different door — the log must say so, and then shut up. A line per
    5s tick would bury every other supervisor message within an hour."""
    from mynah import config

    config.init()
    sup = Supervisor(config.load(), cfg_stamp=manager.config_stamp())
    sup._boot = lambda si: None
    assert sup.instances                      # a normal, working supervisor
    capsys.readouterr()

    _run_ticks(sup, monkeypatch, n=6,
               on_tick=lambda n: _disable_everything() if n == 1 else None)
    assert sup.run_foreground() == 0
    assert sup.instances == []

    out = capsys.readouterr().out
    assert out.count("is enabled, so there are no engines to run") == 1


def test_a_permanently_idle_service_neither_reloads_nor_logs(tmp_home, monkeypatch, capsys):
    """Standing by is not a retry loop: nothing changed on disk, so the tick
    does one `stat` and goes back to sleep."""
    from mynah import config

    sup = _standby_supervisor()
    _run_capturing(sup, monkeypatch)
    capsys.readouterr()

    loads = []
    monkeypatch.setattr(config, "load", lambda: loads.append(1))
    for _ in range(20):
        assert sup.reload_config_if_changed() is False
    assert loads == []
    assert capsys.readouterr().out == ""


def test_the_tick_interval_is_unchanged(tmp_home, monkeypatch):
    """Standby must not poll faster than the normal monitor cadence."""
    sup = _standby_supervisor()
    slept = _run_ticks(sup, monkeypatch, n=3)
    assert sup.run_foreground() == 0
    assert slept == [5.0, 5.0, 5.0]


# --------------------------------------------- a setting is not a fault (the tone)
def test_standby_is_not_recorded_as_a_config_error(tmp_home, monkeypatch):
    """The core design point. Both states mean "zero engines"; only one of them
    is something to fix, and a reader must be able to tell WITHOUT parsing
    English out of a message field."""
    sup = _standby_supervisor()
    raw = _run_capturing(sup, monkeypatch)[0]
    assert raw["config_error"] is None      # nothing is wrong with the config
    assert raw["standby"] is not None
    assert sup._degraded is False


def test_a_degraded_boot_is_not_recorded_as_standby(tmp_home):
    """…and the mirror image: an unreadable config never claims the user chose
    it. We do not know what they enabled, so we have no standing to call it a
    choice — that would be inventing consent."""
    from mynah import paths

    paths.ensure_dirs()
    paths.config_path().write_text("", encoding="utf-8")
    from mynah import config

    with pytest.raises(config.ConfigError) as exc:
        config.load()
    sup = Supervisor.degraded(exc.value)

    st = sup._snapshot()
    assert st.instances == []
    assert st.standby is None                  # NOT a choice
    assert st.config_error is not None and st.config_error.degraded is True


def test_the_two_zero_engine_states_never_coexist(tmp_home):
    """Belt and braces on the invariant above, from the degraded side: a
    degraded supervisor also has zero instances, so the ONLY thing keeping
    `standby` off it is the explicit `_degraded` guard."""
    from mynah import config, paths

    paths.ensure_dirs()
    paths.config_path().write_text("", encoding="utf-8")
    try:
        config.load()
    except Exception as exc:  # noqa: BLE001
        sup = Supervisor.degraded(exc)
    assert sup.instances == [] and sup._degraded is True
    assert sup._standby_state() is None


# ------------------------------------------------------------------------- self-heal
def test_re_enabling_an_instance_boots_it_with_no_restart(tmp_home, monkeypatch, capsys):
    """The payoff, and the reason no new machinery was written: re-enable a role
    and the ORDINARY config-reload path adds it, the ORDINARY tick boots it."""
    sup = _standby_supervisor()
    booted: list[str] = []
    sup._boot = lambda si: booted.append(si.inst.role)
    capsys.readouterr()

    _run_ticks(sup, monkeypatch, n=2,
               on_tick=lambda n: _set_enabled("dictation", True) if n == 1 else None)
    assert sup.run_foreground() == 0

    assert booted == ["dictation"]
    assert [si.inst.role for si in sup.instances] == ["dictation"]
    assert "added by config; starting" in capsys.readouterr().out


def test_standby_is_derived_so_it_cannot_go_stale(tmp_home, monkeypatch):
    """`standby` is recomputed on every snapshot, exactly like
    `config_error.degraded`. A stored flag would survive the instance coming
    back and leave the app looking at a file that says "idle by choice" while
    an engine is loading — the quiet kind of lie this whole branch is against."""
    sup = _standby_supervisor()
    assert sup._snapshot().standby is not None
    since = sup._snapshot().standby.since

    _set_enabled("dictation", True)
    sup._boot = lambda si: None
    assert sup.reload_config_if_changed() is True
    assert sup._snapshot().standby is None

    # …and coming back re-enters it with a FRESH timestamp, not the old one.
    _set_enabled("dictation", False)
    assert sup.reload_config_if_changed() is True
    again = sup._snapshot().standby
    assert again is not None and again.since >= since


# ----------------------------------------------- the runtime channel is NOT this one
def test_unloading_every_role_at_runtime_is_not_standby(tmp_home, monkeypatch, capsys):
    """Two different channels, and they must never be confused.

    `self.instances` is built from the config's `enabled` flags. run/control.json
    (the app's stop button, `mynah models unload`) does not touch that: the role
    stays configured, stays in `instances`, and is merely stopped. So a user who
    unloads everything to reclaim RAM has zero RUNNING engines and zero standby —
    the app must keep seeing its per-role "stopped" rows, and re-loading must
    keep going through `_tick`, not through a config reload.
    """
    from mynah import config
    from mynah.supervisor import control

    config.init()
    roles = [i.role for i in config.load().enabled_instances()]
    assert roles
    sup = Supervisor(config.load(), cfg_stamp=manager.config_stamp())
    sup._boot = lambda si: None
    for role in roles:
        control.set_disabled(role, True)

    raw = _run_capturing(sup, monkeypatch, n=2)[-1]   # after one full tick
    capsys.readouterr()

    assert sorted(i["role"] for i in raw["instances"]) == sorted(roles)   # still configured
    assert all(i["status"] == "stopped" for i in raw["instances"])        # just not running
    assert raw["standby"] is None                                        # NOT a config state
    assert raw["config_error"] is None
    assert sup.instances                          # and the supervisor still has them


def test_config_standby_and_a_runtime_unload_are_independent(tmp_home, monkeypatch):
    """The reverse direction: with the config enabling nothing, a stale
    control.json entry for a role that no longer exists changes nothing."""
    from mynah.supervisor import control

    sup = _standby_supervisor()
    control.set_disabled("dictation", True)
    raw = _run_capturing(sup, monkeypatch, n=2)[-1]
    assert raw["instances"] == []
    assert raw["standby"]["reason"] == "no_enabled_instances"


# ------------------------------------------------------------------- the CLI says it
def test_mynah_status_states_it_calmly(tmp_home, capsys):
    """Accurate and unalarming: exit 0, no `!`, no "error" — and NOT the
    "Point your apps here" header with nothing under it, which is what the
    endpoint section degenerates to when no instance is enabled."""
    from mynah import cli

    sup = _standby_supervisor()
    sup._persist()
    capsys.readouterr()          # drop the `instance disable` chatter from setup

    assert cli.cmd_status(Namespace()) == 0
    out = capsys.readouterr().out
    assert "standing by: no engines" in out
    assert "not a fault" in out
    assert "mynah instance enable" in out
    assert "Point your apps here" not in out
    assert "error" not in out.lower()


def test_mynah_status_explains_it_with_no_supervisor_running(tmp_home, capsys):
    """No state file to quote (service down, or never started): the config alone
    already answers the question, so answer it rather than printing a blank."""
    from mynah import cli

    _disable_everything()
    capsys.readouterr()
    assert sstate.read() is None
    assert cli.cmd_status(Namespace()) == 0
    out = capsys.readouterr().out
    # NOT "standing by" — there is no process standing by, and the line right
    # above this one already said "supervisor: not running".
    assert "no engines enabled" in out
    assert "not a fault" in out


def test_mynah_status_prefers_the_services_own_account(tmp_home, capsys):
    """A user who just re-enabled a role sees both truths: the service still
    reports standby (its next tick is up to 5s away) AND the endpoint row is
    back. Same rule the config-fault path follows."""
    from mynah import cli

    sup = _standby_supervisor()
    sup._persist()
    _set_enabled("dictation", True)

    assert cli.cmd_status(Namespace()) == 0
    out = capsys.readouterr().out
    assert "standing by: no engines" in out    # what the service believes
    assert "dictation" in out                  # what the config now says


def test_mynah_doctor_reports_it_as_pass(tmp_home, monkeypatch):
    """House rule at the top of doctor.py: amber means "this needs your
    attention", and a user who switched every engine off needs nothing. But it
    must still be SAID — with nothing enabled, the port and model checks emit no
    rows at all, so this is the only line that mentions it."""
    from mynah import doctor

    sup = _standby_supervisor()
    sup._persist()
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "python -m mynah.cli _supervise")

    rows = [c for c in doctor.run_checks() if c.name == "engines"]
    assert len(rows) == 1
    assert rows[0].level == doctor.PASS
    assert "not a fault" in rows[0].detail
    assert "mynah instance enable" in rows[0].detail
    assert f"pid {os.getpid()}" in rows[0].detail          # and the service IS up
    assert not any(c.name == "service" for c in doctor.run_checks())   # no fault row


def test_mynah_doctor_says_nothing_when_instances_are_enabled(tmp_home):
    """Scope guard: one row for one situation, and no row otherwise."""
    from mynah import config, doctor

    config.init()
    assert config.load().enabled_instances()
    assert [c for c in doctor.run_checks() if c.name == "engines"] == []


def test_doctor_json_survives_the_standby_row(tmp_home, monkeypatch, capsys):
    """The app decodes `doctor --json`; a new row must not break it, and a
    deliberate opt-out must not drag the overall verdict off PASS."""
    from mynah import cli

    sup = _standby_supervisor()
    sup._persist()
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "python -m mynah.cli _supervise")
    capsys.readouterr()          # drop the `instance disable` chatter from setup

    rc = cli.cmd_doctor(Namespace(json=True))
    report = json.loads(capsys.readouterr().out)
    row = next(c for c in report["checks"] if c["name"] == "engines")
    assert row["level"] == "PASS"
    assert "not a fault" in row["detail"]
    assert report["overall"] != "FAIL" and rc != 1


# ------------------------------------------------- the one place they DO coexist
def test_a_standing_by_service_can_still_report_a_broken_config_file(tmp_home, monkeypatch, capsys):
    """`standby` excludes `degraded`, NOT `config_error` — and that is exact.

    A supervisor standing by (config fine, nothing enabled) can watch its config
    file break under it. Both records are then true in their own terms: the file
    on disk does not load, AND the config we still hold enables nothing. It is
    not degraded — degraded means we never got a usable config at all — so it
    keeps its (empty) instance set and both records are published.

    This state only became reachable on 2026-08-20: before, a supervisor with
    zero instances had already exited.
    """
    from mynah import doctor, paths

    sup = _standby_supervisor()
    paths.config_path().write_text("", encoding="utf-8")   # user truncates it
    assert sup.reload_config_if_changed() is False
    sup._persist()
    capsys.readouterr()

    st = sstate.read()
    assert st.config_error is not None and st.config_error.degraded is False
    assert st.standby is not None                  # still an honest description
    assert sup._degraded is False

    # …and doctor does not tell a user with no engines that "engines are fine".
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "python -m mynah.cli _supervise")
    row = next(c for c in doctor._service_config_fault_checks() if c.name == "service")
    assert row.level == doctor.WARN
    assert "No engine is affected" in row.detail
