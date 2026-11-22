"""BE-R1-003 — launchd plist render invariants."""
from __future__ import annotations

import plistlib

import pytest


def test_render_includes_label_path_and_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah.launchd import plist

    data = plistlib.loads(plist.render())
    assert data["Label"].startswith("ai.")
    assert data["Label"].endswith(".supervisor")
    assert data["RunAtLoad"] is True
    env = data["EnvironmentVariables"]
    assert "PATH" in env
    assert "/opt/homebrew/bin" in env["PATH"]
    assert env.get("HF_HUB_OFFLINE") == "1"
    assert "MYNAH_HOME" in env or any(k.endswith("_HOME") for k in env)
    args = data["ProgramArguments"]
    assert any("_supervise" in a or a.endswith("cli") for a in args) or "-m" in args


def test_render_associates_agent_with_the_app(tmp_path, monkeypatch):
    """TASK-254: Login Items must list the supervisor under Mynah, not python3.

    The bundle id must match the app's CFBundleIdentifier exactly
    (mynah-app Resources/Info.plist), or macOS falls back to the executable
    name. Re-running install-launchd (the app does it after every backend
    update) rewrites the plist, which is how existing installs pick this up.
    """
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah.launchd import plist

    data = plistlib.loads(plist.render())
    assert data["AssociatedBundleIdentifiers"] == ["ai.mynah.app"]
    assert data["Label"] == "ai.mynah.supervisor"


# --- TASK-254: existing installs get re-filed under the app ------------------

@pytest.fixture
def agent(tmp_path, monkeypatch):
    """plist module with HOME/MYNAH_HOME in tmp, launchctl and the detached
    refile spawn recorded instead of run."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / ".mynah"))
    from mynah.launchd import plist

    calls = {"launchctl": [], "refile": 0}

    class _Done:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(args, **kw):
        calls["launchctl"].append(args[1])
        return _Done()

    monkeypatch.setattr(plist.subprocess, "run", fake_run)
    monkeypatch.setattr(plist, "start_btm_refile",
                        lambda: calls.__setitem__("refile", calls["refile"] + 1))
    plist.calls = calls
    return plist


def _write_old_plist(plist):
    """A plist as backends before TASK-254 wrote it: no association."""
    d = plistlib.loads(plist.render())
    del d["AssociatedBundleIdentifiers"]
    plist.plist_path().parent.mkdir(parents=True, exist_ok=True)
    plist.plist_path().write_bytes(plistlib.dumps(d))


def test_update_over_an_old_plist_starts_one_refile(agent):
    _write_old_plist(agent)
    assert agent.needs_btm_refile()
    agent.install()
    assert agent.calls["refile"] == 1
    data = plistlib.loads(agent.plist_path().read_bytes())
    assert data["AssociatedBundleIdentifiers"] == ["ai.mynah.app"]
    assert not agent.needs_btm_refile()


def test_fresh_install_and_reinstall_need_no_refile(agent):
    agent.install()      # fresh: BTM files it under the app on first sight
    agent.install()      # already associated
    assert agent.calls["refile"] == 0


def test_refile_parks_then_restores_without_touching_the_job(agent, monkeypatch):
    agent.install()
    before = agent.plist_path().read_bytes()
    seen = {}

    def during(_):
        seen["plist"] = agent.plist_path().exists()
        seen["stash"] = agent._stash_path().exists()
        seen["installed"] = agent.is_installed()

    monkeypatch.setattr(agent.time, "sleep", during)
    agent.calls["launchctl"].clear()
    assert agent.btm_refile() is True
    assert seen == {"plist": False, "stash": True, "installed": True}
    assert agent.plist_path().read_bytes() == before
    assert not agent._stash_path().exists()
    assert agent.calls["launchctl"] == []  # no bootout/bootstrap: supervisor untouched


def test_uninstall_during_a_refile_wins(agent, monkeypatch):
    agent.install()
    monkeypatch.setattr(agent.time, "sleep", lambda _: agent.uninstall())
    assert agent.btm_refile() is False
    assert not agent.plist_path().exists()
    assert not agent._stash_path().exists()
    assert not agent.is_installed()


def test_install_during_a_refile_wins_and_keeps_the_refile_pending(agent, monkeypatch):
    _write_old_plist(agent)
    # park the OLD plist as an interrupted refile would have
    agent._stash_path().parent.mkdir(parents=True, exist_ok=True)
    agent.plist_path().rename(agent._stash_path())
    assert agent.needs_btm_refile()  # read from the stash
    agent.install()
    assert agent.calls["refile"] == 1
    assert not agent._stash_path().exists()
    assert "AssociatedBundleIdentifiers" in plistlib.loads(agent.plist_path().read_bytes())


def test_bootstrap_restores_a_parked_plist(agent):
    agent.install()
    agent._stash_path().parent.mkdir(parents=True, exist_ok=True)
    agent.plist_path().rename(agent._stash_path())   # e.g. logout mid-refile
    agent.bootstrap()                                # `mynah up`
    assert agent.plist_path().exists()
    assert not agent._stash_path().exists()
