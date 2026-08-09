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
