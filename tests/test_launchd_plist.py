"""BE-R1-003 — launchd plist render invariants."""
from __future__ import annotations

import plistlib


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
