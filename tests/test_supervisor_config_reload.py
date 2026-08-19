"""The supervisor must re-read config.toml, not freeze a boot snapshot.

Third and longest-lived layer of the 2026-08-18 outage: `supervise()` called
`config.load()` exactly once and `Supervisor.__init__` froze the result. The
empty config it happened to read during a login-time write window was still
being handed to every engine respawn 39 hours later. Nothing short of restarting
the whole service could recover — and a user who fixed config.toml by hand saw
no effect at all.

Two properties are pinned here:
  * a changed config.toml is picked up on the next monitor tick, and any child
    whose spawn-time settings moved (api_key above all) is replaced;
  * a config that does NOT load leaves the last known-good one in place. That
    rule is the soul of the fix: a truncated file must never be promoted over a
    working configuration.
"""
from __future__ import annotations

from argparse import Namespace

import pytest

from mynah.supervisor import manager
from mynah.supervisor.manager import Supervisor


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    yield tmp_path


@pytest.fixture
def sup(tmp_home, monkeypatch):
    """A real Supervisor over a real config, with process spawning stubbed out."""
    from mynah import config

    config.init()
    stamp = manager.config_stamp()   # BEFORE the read, always
    s = Supervisor(config.load(), cfg_stamp=stamp)
    s._persist = lambda: None
    s._model_missing = lambda si: None
    s.booted = []
    s._boot = lambda si: s.booted.append(si.inst.role)
    monkeypatch.setattr(manager.time, "sleep", lambda *_a, **_k: None)
    return s


def _roles(s):
    return sorted(si.inst.role for si in s.instances)


# ------------------------------------------------------------------ change detection
def test_untouched_config_is_not_reloaded(sup):
    before = list(sup.instances)
    assert sup.reload_config_if_changed() is False
    assert sup.instances == before  # same objects; nothing was disturbed


def test_stamp_is_sampled_before_the_read(tmp_home, monkeypatch):
    """If config.toml is rewritten between the stamp and the read, we must hold
    the OLD stamp — so the first tick notices and reloads. Stamping AFTER the
    read would bless the stale snapshot forever; that ordering is the bug."""
    from mynah import config, paths

    config.init()
    captured = {}
    real_load = config.load

    def load_then_rewrite():
        cfg = real_load()
        # a concurrent writer lands right after our read
        paths.atomic_write_text(paths.config_path(),
                                paths.config_path().read_text(encoding="utf-8")
                                + '\n[models]\nsource = "official"\n')
        return cfg

    monkeypatch.setattr(config, "load", load_then_rewrite)
    monkeypatch.setattr(Supervisor, "run_foreground", lambda self: captured.setdefault("s", self) and 0)
    manager.supervise()
    s = captured["s"]
    # the recorded stamp belongs to the file we actually READ, not to the one on
    # disk now — so a reload is pending rather than silently skipped
    assert s._cfg_stamp != manager.config_stamp()


# ------------------------------------------------------- api_key drift self-heals
def test_api_key_change_replaces_the_running_child(sup, capsys):
    """The incident's own recovery path: an engine is spawned with `--api-key X`
    and cannot be told about Y — it has to be replaced."""
    from mynah import cli, config

    old_key = sup.cfg.server.api_key
    old_objs = {si.inst.role: si for si in sup.instances}

    assert cli.cmd_rotate_key(Namespace()) == 0
    capsys.readouterr()
    new_key = config.load().server.api_key
    assert new_key != old_key

    assert sup.reload_config_if_changed() is True
    assert sup.cfg.server.api_key == new_key
    for si in sup.instances:
        assert si is not old_objs[si.inst.role], "stale child kept running"
        assert si.cfg.server.api_key == new_key
        assert si.state.status == "stopped"  # handed to _tick to boot


def test_replaced_children_are_booted_by_the_existing_tick_machine(sup, capsys):
    """No second start/stop machine: a replaced instance is left "stopped" and
    the same `_tick` path that handles control.json load/unload boots it."""
    from mynah import cli

    cli.cmd_rotate_key(Namespace())
    capsys.readouterr()
    sup.reload_config_if_changed()
    for si in list(sup.instances):
        sup._tick(si, set())
    assert sorted(sup.booted) == _roles(sup)


def test_a_replaced_child_stays_down_if_the_user_unloaded_it(sup, capsys):
    """control.json still wins: a role the user unloaded must not be resurrected
    by a config reload."""
    from mynah import cli

    cli.cmd_rotate_key(Namespace())
    capsys.readouterr()
    sup.reload_config_if_changed()
    for si in list(sup.instances):
        sup._tick(si, {"enhance"})
    assert "enhance" not in sup.booted
    assert "dictation" in sup.booted


# ------------------------------------------------------- instance-set reconciliation
def test_newly_enabled_role_is_added_and_booted(sup, capsys):
    from mynah import cli

    assert "meeting" not in _roles(sup)
    assert cli.cmd_instance(Namespace(role="meeting", enable=True)) == 0
    capsys.readouterr()

    assert sup.reload_config_if_changed() is True
    assert "meeting" in _roles(sup)
    meeting = next(si for si in sup.instances if si.inst.role == "meeting")
    assert meeting.state.status == "stopped"
    sup._tick(meeting, set())
    assert sup.booted == ["meeting"]


def test_disabled_role_is_stopped_and_dropped(sup, capsys):
    from mynah import cli

    enhance = next(si for si in sup.instances if si.inst.role == "enhance")
    stopped = []
    enhance.stop = lambda timeout_s=0.0: stopped.append(True)

    assert cli.cmd_instance(Namespace(role="enhance", enable=False)) == 0
    capsys.readouterr()
    assert sup.reload_config_if_changed() is True
    assert "enhance" not in _roles(sup)
    assert stopped == [True]


def test_removed_role_leaves_no_bookkeeping_behind(sup, capsys):
    from mynah import cli

    sup._broken.add("enhance")
    sup._consec_fail["enhance"] = 4
    sup._auth_drift.add("enhance")
    cli.cmd_instance(Namespace(role="enhance", enable=False))
    capsys.readouterr()
    sup.reload_config_if_changed()
    assert "enhance" not in sup._broken
    assert "enhance" not in sup._consec_fail
    assert "enhance" not in sup._auth_drift


def test_cosmetic_edit_does_not_restart_anything(sup):
    """Only SPAWN-relevant settings justify killing a warm engine."""
    from mynah import paths

    before = {si.inst.role: si for si in sup.instances}
    text = paths.config_path().read_text(encoding="utf-8")
    paths.atomic_write_text(paths.config_path(), text + '\n# a trailing comment\n')

    assert sup.reload_config_if_changed() is True  # config object was refreshed
    for si in sup.instances:
        assert si is before[si.inst.role]          # …but no child was replaced
        assert si.cfg is sup.cfg                   # and each one sees the new config


# ------------------------------------------- a bad config never replaces a good one
def _break_config():
    from mynah import paths

    paths.config_path().write_text("", encoding="utf-8")


def test_truncated_config_keeps_the_previous_one(sup, capsys):
    good_cfg = sup.cfg
    good_key = good_cfg.server.api_key
    before = list(sup.instances)

    _break_config()
    assert sup.reload_config_if_changed() is False
    assert sup.cfg is good_cfg
    assert sup.cfg.server.api_key == good_key
    assert sup.instances == before        # no child killed over a bad file
    out = capsys.readouterr().out
    assert "keeping the previous config" in out


def test_broken_config_is_logged_once_not_every_tick(sup, capsys):
    _break_config()
    sup.reload_config_if_changed()
    capsys.readouterr()
    for _ in range(5):
        assert sup.reload_config_if_changed() is False
    assert capsys.readouterr().out == ""   # no log flood


def test_a_repaired_config_is_picked_up_after_a_bad_one(sup, capsys):
    """The stamp is NOT advanced on failure, so recovery needs no restart."""
    from mynah import cli, config

    _break_config()
    assert sup.reload_config_if_changed() is False
    capsys.readouterr()

    assert cli.cmd_init(Namespace(force=True)) == 0
    capsys.readouterr()
    assert sup.reload_config_if_changed() is True
    assert sup.cfg.server.api_key == config.load().server.api_key
    assert "reloaded successfully" in capsys.readouterr().out


def test_unparseable_config_also_keeps_the_previous_one(sup, capsys):
    from mynah import paths

    good_cfg = sup.cfg
    paths.config_path().write_text("this is not = = toml\n", encoding="utf-8")
    assert sup.reload_config_if_changed() is False
    assert sup.cfg is good_cfg
    assert "keeping the previous config" in capsys.readouterr().out


def test_deleted_config_keeps_the_previous_one(sup, capsys):
    from mynah import paths

    good_cfg = sup.cfg
    paths.config_path().unlink()
    assert sup.reload_config_if_changed() is False
    assert sup.cfg is good_cfg
