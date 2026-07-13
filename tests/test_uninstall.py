"""D4 — `mynah uninstall` removes the runtime home and reports it as JSON.

Runs against a throwaway MYNAH_HOME with launchd stubbed OFF, so it never
touches the developer's real service / LaunchAgent / models.
"""
import json
from argparse import Namespace

import pytest


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    # Never touch the real launchd agent from a test.
    monkeypatch.setattr("mynah.launchd.is_installed", lambda: False)
    yield tmp_path


def test_uninstall_removes_home_and_reports_json(tmp_home, capsys):
    from mynah import cli, config, paths

    config.init()
    home = paths.home()
    assert home.exists()

    rc = cli.cmd_uninstall(Namespace(models=False, yes=True, json=True))
    assert rc == 0
    assert not home.exists(), "runtime home should be deleted"

    out = json.loads(capsys.readouterr().out)
    assert str(home) in out["removed"]
    assert out["errors"] == []
    assert out["venv_hint"]  # a path hint is always provided


def test_uninstall_keeps_models_without_flag(tmp_home, capsys, monkeypatch):
    """Without --models, the model-deletion branch must not run."""
    from mynah import cli, config

    config.init()
    called = {"rmtree": 0}
    import shutil
    real_rmtree = shutil.rmtree

    def counting_rmtree(path, *a, **k):
        called["rmtree"] += 1
        return real_rmtree(path, *a, **k)

    monkeypatch.setattr(shutil, "rmtree", counting_rmtree)
    cli.cmd_uninstall(Namespace(models=False, yes=True, json=True))
    # Exactly one rmtree — the runtime home. No model dirs touched.
    assert called["rmtree"] == 1
