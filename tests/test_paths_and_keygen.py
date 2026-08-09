"""BE-R1-002 / BE-R1-005 — home isolation + keygen shape."""
from __future__ import annotations


def test_home_respects_mynah_home(tmp_path, monkeypatch):
    from mynah import paths

    home = tmp_path / "isolated"
    monkeypatch.setenv("MYNAH_HOME", str(home))
    assert paths.home() == home
    assert paths.config_path() == home / "config.toml"
    assert paths.run_dir() == home / "run"


def test_new_api_key_prefix_and_entropy():
    from mynah.keygen import new_api_key

    k = new_api_key()
    assert k.startswith("sk-mynah-")
    assert len(k) > 20
