"""`mynah instance enable|disable <role>` — the line-oriented config toggle.

The onboarding wizard uses this to make Enhance opt-in (and meetings v2-only),
so the edit must flip ONLY the `enabled` line inside the matching block and
keep every other byte (comments, api_key, multi-line prompts) intact.
"""
from argparse import Namespace

import pytest


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    yield tmp_path


def test_disable_then_enable_roundtrip(tmp_home, capsys):
    from mynah import cli, config, paths

    config.init()
    key = config.load().server.api_key

    rc = cli.cmd_instance(Namespace(role="enhance", enable=False))
    assert rc == 0
    assert "instance 'enhance': enabled = false" in capsys.readouterr().out
    assert config.load().instance_by_role("enhance").enabled is False

    # everything except that one value survived: comments, api key, prompts
    text = paths.config_path().read_text(encoding="utf-8")
    assert f'api_key = "{key}"' in text
    assert "# paste THIS into VoiceInk / MacWhisper" in text
    assert "# front with a TCP relay" in text
    assert "You are a transcript editor." in text

    rc = cli.cmd_instance(Namespace(role="enhance", enable=True))
    assert rc == 0
    assert config.load().instance_by_role("enhance").enabled is True


def test_toggle_changes_exactly_one_line(tmp_home):
    from mynah import cli, config, paths

    config.init()
    before = paths.config_path().read_text(encoding="utf-8")
    cli.cmd_instance(Namespace(role="enhance", enable=False))
    after = paths.config_path().read_text(encoding="utf-8")
    diff = [(a, b) for a, b in zip(before.splitlines(), after.splitlines()) if a != b]
    assert diff == [("enabled = true", "enabled = false")]


def test_inserts_enabled_line_when_absent(tmp_home):
    """No `enabled` line means enabled (dataclass default) — disabling inserts one."""
    from mynah import cli, config, paths

    paths.ensure_dirs()
    paths.config_path().write_text(
        '[server]\nhost = "127.0.0.1"\napi_key = "sk-mynah-test"\n\n'
        '[[instances]]\nrole = "dictation"\nport = 8765\n\n'
        '[cleanup]\nbackend = "none"\n',
        encoding="utf-8",
    )
    rc = cli.cmd_instance(Namespace(role="dictation", enable=False))
    assert rc == 0
    assert config.load().instance_by_role("dictation").enabled is False
    text = paths.config_path().read_text(encoding="utf-8")
    assert "enabled = false" in text
    assert "[cleanup]" in text  # the following table survived


def test_unknown_role_exits_2(tmp_home, capsys):
    from mynah import cli, config

    config.init()
    rc = cli.cmd_instance(Namespace(role="karaoke", enable=False))
    assert rc == 2
    err = capsys.readouterr().err
    assert "karaoke" in err and "dictation" in err  # lists the available roles


def test_missing_config_exits_3(tmp_home, capsys):
    from mynah import cli

    rc = cli.cmd_instance(Namespace(role="enhance", enable=False))
    assert rc == 3
    assert "mynah init" in capsys.readouterr().err


def test_cli_wiring(tmp_home, capsys):
    """The subcommand is reachable via the real argv parser."""
    from mynah import cli, config

    config.init()
    rc = cli.main(["instance", "enable", "meeting"])
    assert rc == 0
    assert "instance 'meeting': enabled = true" in capsys.readouterr().out
    assert config.load().instance_by_role("meeting").enabled is True
