"""A supervisor that cannot read its config comes up EMPTY, it does not die.

Fifth and last layer of the 2026-08-18 outage, closed on 2026-08-20. Until now
`cmd_supervise` caught `ConfigError` and returned 1; launchd's
`KeepAlive={SuccessfulExit: False}` (no ThrottleInterval, so the 10s default)
respawned it, it died again, forever. The catch: it died BEFORE writing
`run/supervisor.json`, and that file is the only thing the macOS app reads to
learn what the backend is doing. So the one failure mode where the user most
needs a reason produced no reason at all — just a spinner. That contradicts the
whole point of the other four fixes, which is that failure must be LOUD.

The contract pinned here (DECISIONS §18):
  * an unusable config yields a live supervisor with ZERO engines, not an exit;
  * the reason — file, error class, remedy — is published in supervisor.json;
  * the existing mtime-reload machinery heals it: repair the file and every
    enabled instance boots on the next tick, with no restart of anything;
  * a permanently broken config neither busy-loops nor floods the log;
  * `mynah status` and `mynah doctor` both print the reason.

SAFETY NOTE for anyone extending this file: `_reap_orphan_engines` pgreps the
WHOLE machine and SIGKILLs anything engine-shaped, ignoring MYNAH_HOME. Any test
that reaches `run_foreground` MUST stub it out or it will kill the developer's
own running engines.
"""
from __future__ import annotations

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


def _write_config(text: str) -> None:
    from mynah import paths

    paths.ensure_dirs()
    paths.config_path().write_text(text, encoding="utf-8")


def _boot_supervise(monkeypatch) -> tuple[int, Supervisor]:
    """Run the real `_supervise` entrypoint with the monitor loop stubbed off."""
    seen: dict = {}
    monkeypatch.setattr(Supervisor, "run_foreground",
                        lambda self: seen.setdefault("sup", self) and 0)
    rc = manager.supervise()
    return rc, seen["sup"]


def _degraded_from_disk() -> Supervisor:
    """The same object `supervise()` would build, WITHOUT patching run_foreground.

    The two tests that exercise the real monitor loop need it left alone.
    """
    from mynah import config

    try:
        config.load()
    except Exception as exc:  # noqa: BLE001
        return Supervisor.degraded(exc)
    raise AssertionError("config loaded — this fixture wants a broken one")


# --------------------------------------------------------------- bootstrap degrades
def test_a_truncated_config_yields_a_live_supervisor_with_no_engines(tmp_home, monkeypatch):
    _write_config("")
    rc, sup = _boot_supervise(monkeypatch)
    assert rc == 0                      # NOT the old `return 1` crash-loop
    assert sup.instances == []
    assert sup._degraded is True
    assert sup._config_error.kind == "ConfigError"
    assert "empty or truncated" in sup._config_error.message


def test_a_missing_config_degrades_too(tmp_home, monkeypatch):
    """`mynah init` never run (or ~/.mynah wiped): FileNotFoundError, same rule."""
    from mynah import paths

    paths.ensure_dirs()
    assert not paths.config_path().exists()
    rc, sup = _boot_supervise(monkeypatch)
    assert rc == 0
    assert sup._degraded is True
    assert sup._config_error.kind == "FileNotFoundError"
    assert "mynah init" in sup._config_error.message


def test_unparseable_toml_degrades_too(tmp_home, monkeypatch):
    _write_config("this is not = = toml\n")
    rc, sup = _boot_supervise(monkeypatch)
    assert rc == 0
    assert sup._degraded is True
    assert sup._config_error.kind == "TOMLDecodeError"


def test_a_keyless_config_degrades_too(tmp_home, monkeypatch):
    _write_config('[server]\nhost = "127.0.0.1"\n')
    rc, sup = _boot_supervise(monkeypatch)
    assert rc == 0
    assert sup._degraded is True
    assert "api_key" in sup._config_error.message


def test_degraded_holds_no_config_stamp(tmp_home, monkeypatch):
    """The self-heal hinge: with no stamp to compare against, EVERY tick re-reads.

    Holding the broken file's stamp instead would mean a config repaired in the
    same second (same mtime_ns is unlikely, but a restore-from-backup that
    reinstates an older mtime is not) could be missed forever.
    """
    _write_config("")
    _, sup = _boot_supervise(monkeypatch)
    assert sup._cfg_stamp is None
    assert manager.config_stamp() is not None   # the file itself is stampable


def test_a_real_bug_in_load_still_crashes(tmp_home, monkeypatch):
    """Degraded mode is for "the config is unusable", not "swallow everything".

    A TypeError out of `load()` is a bug in us; filing it away as a user-fixable
    config fault would hide it behind a message telling the user to edit a file
    that is perfectly fine.
    """
    from mynah import config

    _write_config("")
    monkeypatch.setattr(config, "load", lambda: (_ for _ in ()).throw(TypeError("bug")))
    with pytest.raises(TypeError):
        manager.supervise()


# --------------------------------------------------------------- it says why, on disk
def test_the_reason_reaches_supervisor_json(tmp_home, monkeypatch):
    """The whole point: the app reads this file, so the file must carry the reason."""
    _write_config("")
    _, sup = _boot_supervise(monkeypatch)
    sup._persist()

    st = sstate.read()
    assert st is not None
    assert st.instances == []
    assert st.config_error is not None
    assert st.config_error.degraded is True
    assert st.config_error.kind == "ConfigError"
    assert "empty or truncated" in st.config_error.message
    assert st.config_error.path.endswith("config.toml")
    assert st.config_error.since > 0
    # A human must be able to act on this without reading any code.
    assert "mynah init --force" in st.config_error.message


def test_supervisor_json_stays_decodable_by_an_older_reader(tmp_home, monkeypatch):
    """Cross-repo contract (see state.py): we only ADD a top-level key.

    The Swift side decodes `pid`/`instances` non-optionally and ignores unknown
    keys; a reader that predates `config_error` must therefore still work. This
    stands in for that reader.
    """
    import json

    from mynah import paths

    _write_config("")
    _, sup = _boot_supervise(monkeypatch)
    sup._persist()

    raw = json.loads(paths.state_file().read_text(encoding="utf-8"))
    assert {"pid", "started_at", "instances"} <= set(raw)   # nothing removed
    assert isinstance(raw["pid"], int) and isinstance(raw["instances"], list)
    assert raw["config_error"]["degraded"] is True


def test_a_healthy_supervisor_reports_a_config_that_broke_under_it(tmp_home, capsys):
    """Not degraded — engines keep running on the last known-good config — but
    the file being broken is still news, and the next restart would come up
    empty. `degraded` is what tells the two situations apart."""
    from mynah import config, paths

    config.init()
    sup = Supervisor(config.load(), cfg_stamp=manager.config_stamp())
    sup._boot = lambda si: None
    assert sup.instances                      # a normal, working supervisor

    paths.config_path().write_text("", encoding="utf-8")
    assert sup.reload_config_if_changed() is False
    assert sup.instances                      # no child killed over a bad file
    capsys.readouterr()

    st = sstate.read()
    assert st.config_error is not None
    assert st.config_error.degraded is False   # engines are fine
    assert st.instances                        # and still listed
    assert "empty or truncated" in st.config_error.message


# ------------------------------------------------------------------------- self-heal
def test_a_repaired_config_boots_the_engines_with_no_restart(tmp_home, monkeypatch, capsys):
    """The payoff: fix the file, and ~5s later the engines are up. No `mynah
    restart`, no launchd kick, no new machinery — the same `_apply_config` path
    a config edit already went through."""
    from mynah import config

    _write_config("")
    _, sup = _boot_supervise(monkeypatch)
    sup._persist = lambda: None
    sup._model_missing = lambda si: None
    sup.booted = []
    sup._boot = lambda si: sup.booted.append(si.inst.role)
    capsys.readouterr()

    config.init(force=True)                    # the user repairs config.toml
    assert sup.reload_config_if_changed() is True
    assert sup._degraded is False
    assert sup._config_error is None

    expected = sorted(i.role for i in config.load().enabled_instances())
    assert sorted(si.inst.role for si in sup.instances) == expected
    # left "stopped" so the ORDINARY tick boots them — no second start machine
    assert all(si.state.status == "stopped" for si in sup.instances)
    for si in list(sup.instances):
        sup._tick(si, set())
    assert sorted(sup.booted) == expected
    assert "reloaded successfully" in capsys.readouterr().out


def test_a_config_that_only_appears_later_also_heals(tmp_home, monkeypatch):
    """`mynah init` run by hand, or ~/.mynah restored, while we are already up."""
    from mynah import config, paths

    paths.ensure_dirs()
    _, sup = _boot_supervise(monkeypatch)
    assert sup._degraded is True
    assert sup.reload_config_if_changed() is False   # still nothing to read

    config.init()
    assert sup.reload_config_if_changed() is True
    assert sup._degraded is False
    assert sup.instances


def test_recovered_state_file_no_longer_claims_a_config_error(tmp_home, monkeypatch):
    from mynah import config

    _write_config("")
    _, sup = _boot_supervise(monkeypatch)
    sup._model_missing = lambda si: None
    sup._boot = lambda si: None
    config.init(force=True)
    sup.reload_config_if_changed()
    sup._persist()

    st = sstate.read()
    assert st.config_error is None
    assert [i.role for i in st.instances]


# ------------------------------------------------------------------- no busy looping
def test_a_permanently_broken_config_is_logged_once(tmp_home, monkeypatch, capsys):
    _write_config("")
    _, sup = _boot_supervise(monkeypatch)
    sup._persist = lambda: None
    capsys.readouterr()
    for _ in range(10):
        assert sup.reload_config_if_changed() is False
    assert capsys.readouterr().out == ""      # the boot line said it; don't repeat


def test_a_still_absent_config_does_not_even_try_to_load(tmp_home, monkeypatch):
    """No file ⇒ nothing to parse. `config_stamp()` returning None is the cheap
    guard that keeps 'waiting for a config' from being a parse-and-fail loop."""
    from mynah import config, paths

    paths.ensure_dirs()
    _, sup = _boot_supervise(monkeypatch)
    calls = []
    monkeypatch.setattr(config, "load", lambda: calls.append(1))
    for _ in range(10):
        assert sup.reload_config_if_changed() is False
    assert calls == []


def test_the_tick_interval_is_unchanged(tmp_home, monkeypatch):
    """Degraded mode must not poll faster than the normal monitor cadence."""
    _write_config("")
    sup = _degraded_from_disk()
    slept: list[float] = []
    monkeypatch.setattr(manager, "_reap_orphan_engines", lambda cfg=None: 0)
    monkeypatch.setattr(manager.time, "sleep",
                        lambda s: (slept.append(s), setattr(sup, "_stop", True))[0])
    assert sup.run_foreground() == 0
    assert slept == [5.0]


def test_run_foreground_stays_alive_and_publishes_before_it_waits(tmp_home, monkeypatch, capsys):
    """The behaviour the app depends on: supervisor.json exists (with the
    reason) by the time we are merely waiting, not only after something changes."""
    from mynah import paths

    _write_config("")
    sup = _degraded_from_disk()
    seen: dict = {}
    monkeypatch.setattr(manager, "_reap_orphan_engines", lambda cfg=None: 0)

    def stop(_s):
        seen["json"] = paths.state_file().read_text(encoding="utf-8")
        sup._stop = True

    monkeypatch.setattr(manager.time, "sleep", stop)
    assert sup.run_foreground() == 0           # exit 0 = launchd will NOT respawn
    assert "empty or truncated" in seen["json"]
    out = capsys.readouterr().out
    assert "NO engines" in out and "Not exiting" in out


def test_a_valid_config_with_nothing_enabled_is_standby_not_degraded(tmp_home):
    """Scope guard — rewritten 2026-08-20, when that path stopped exiting too.

    It used to pin `return 1` for "I turned everything off". DECISIONS §19
    overturned the exit (same launchd respawn loop, same missing state file),
    but NOT the distinction this test exists for: degraded means "we could not
    read the config AT ALL" and is a fault; a config that reads fine and enables
    nothing is a setting. They must never be the same record — writing a
    deliberate opt-out into `config_error` would report the user's own choice
    back to them as a breakage. Full coverage: tests/test_supervisor_standby.py.
    """
    from mynah import config

    config.init()
    cfg = config.load()
    for inst in cfg.instances:
        inst.enabled = False
    sup = Supervisor(cfg)
    assert sup.instances == []          # zero engines, like a degraded boot…
    assert sup._degraded is False       # …but for the opposite reason
    st = sup._snapshot()
    assert st.config_error is None      # nothing is wrong with the config
    assert st.standby is not None and st.standby.reason == "no_enabled_instances"


# ------------------------------------------------------------------- the CLI says it
def _publish_degraded_state(*, degraded: bool = True, instances=()) -> None:
    from mynah.supervisor.state import ConfigErrorState, SupervisorState

    sstate.write(SupervisorState(
        pid=os.getpid(), started_at=1.0, instances=list(instances),
        config_error=ConfigErrorState(
            path="/Users/x/.mynah/config.toml", kind="ConfigError",
            message="config at /Users/x/.mynah/config.toml is empty or truncated — "
                    "run `mynah init --force` to recreate it.",
            since=1_755_000_000.0, degraded=degraded),
    ))


def test_mynah_status_prints_the_degraded_reason(tmp_home, capsys):
    """Without this, `status` dies on `_require_config` before printing a line —
    exactly when its only job is to explain that config."""
    from mynah import cli

    _write_config("")
    _publish_degraded_state()
    rc = cli.cmd_status(Namespace())
    out = capsys.readouterr().out
    assert rc == 2
    assert "NO engines" in out
    assert "empty or truncated" in out
    assert "mynah init --force" in out
    assert "no restart needed" in out
    assert f"running pid {os.getpid()}" in out   # and it IS running — say so


def test_mynah_status_still_works_when_the_config_is_already_repaired(tmp_home, capsys):
    """The supervisor may not have ticked yet; show both truths, not a crash."""
    from mynah import cli, config

    config.init()
    _publish_degraded_state()
    assert cli.cmd_status(Namespace()) == 0
    out = capsys.readouterr().out
    assert "empty or truncated" in out           # what the service still reports
    assert "api key:" in out                     # …and the normal report too


def test_mynah_doctor_prints_the_degraded_reason(tmp_home, monkeypatch):
    from mynah import doctor

    _write_config("")
    _publish_degraded_state()
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "python -m mynah.cli _supervise")
    rows = [c for c in doctor.run_checks() if c.name == "service"]
    assert len(rows) == 1
    assert rows[0].level == doctor.FAIL
    assert "NO engines" in rows[0].detail
    assert "empty or truncated" in rows[0].detail
    assert "nothing to restart" in rows[0].detail


def test_mynah_doctor_warns_when_only_the_file_on_disk_is_broken(tmp_home, monkeypatch):
    """Config loads here, engines are fine — but the NEXT restart would not be."""
    from mynah import config, doctor

    config.init()
    _publish_degraded_state(degraded=False)
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "python -m mynah.cli _supervise")
    rows = [c for c in doctor.run_checks() if c.name == "service"]
    assert len(rows) == 1
    assert rows[0].level == doctor.WARN
    assert "last known-good config" in rows[0].detail


def test_doctor_ignores_a_stale_state_file_from_a_dead_supervisor(tmp_home, monkeypatch):
    """supervisor.json outlives a crash and its pid gets recycled — reporting a
    dead supervisor's old complaint would send the user chasing a ghost."""
    from mynah import doctor

    _write_config("")
    _publish_degraded_state()
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "/usr/bin/some-other-app")
    assert [c for c in doctor.run_checks() if c.name == "service"] == []


def test_doctor_json_survives_the_degraded_row(tmp_home, monkeypatch, capsys):
    """The app decodes `doctor --json`; a new row must not break that."""
    import json

    from mynah import cli

    _write_config("")
    _publish_degraded_state()
    monkeypatch.setattr(manager, "_pid_command", lambda pid: "python -m mynah.cli _supervise")
    assert cli.cmd_doctor(Namespace(json=True)) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["overall"] == "FAIL"
    assert any(c["name"] == "service" and "NO engines" in c["detail"]
               for c in report["checks"])
