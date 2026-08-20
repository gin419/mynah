"""`config.load()` must refuse a config that says nothing usable.

The 2026-08-18 outage's second layer: `load()` was tolerant all the way down. An
EMPTY config.toml parsed to `{}`, which became `ServerCfg()` → `api_key = ""`,
plus (because `instances` was empty) the `default_instances()` fallback — in
which `meeting` is disabled. Silently. The supervisor froze that snapshot,
spawned every engine with `--api-key ""`, and from then on the engine 403'd
everything, including the supervisor's own health probe (which then "helpfully"
restarted a perfectly healthy engine 5× into the crash-loop breaker).

Tolerance for a PARTIAL config stays — only "the document is empty" and "there
is no api key" are now hard errors, and every CLI surface must render them as a
sentence, never a traceback.
"""
from __future__ import annotations

from argparse import Namespace

import pytest


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    yield tmp_path


def _write(text: str) -> None:
    from mynah import paths

    paths.ensure_dirs()
    paths.config_path().write_text(text, encoding="utf-8")


# ------------------------------------------------------------------- load() refuses
@pytest.mark.parametrize("body", ["", "   \n\n", "# only a comment\n"])
def test_empty_document_raises(tmp_home, body):
    """The exact shape the supervisor read at 12:55:25 on 2026-08-18."""
    from mynah import config, paths

    _write(body)
    with pytest.raises(config.ConfigError) as ei:
        config.load()
    msg = str(ei.value)
    assert str(paths.config_path()) in msg          # names the file
    assert "empty or truncated" in msg
    assert "init --force" in msg                    # says how to fix it


@pytest.mark.parametrize("body", [
    '[server]\nhost = "127.0.0.1"\n',                 # api_key key absent
    '[server]\napi_key = ""\n',                       # present but blank
    '[server]\napi_key = "   "\n',                    # whitespace only
    '[cleanup]\nbackend = "none"\n',                  # no [server] section at all
])
def test_missing_api_key_raises(tmp_home, body):
    from mynah import config

    _write(body)
    with pytest.raises(config.ConfigError) as ei:
        config.load()
    assert "api_key" in str(ei.value)


def test_config_error_is_not_a_file_error(tmp_home):
    """Distinguishable from "no config at all" — different remedy, different code."""
    from mynah import config

    with pytest.raises(FileNotFoundError):
        config.load()
    _write("")
    with pytest.raises(config.ConfigError):
        config.load()


# ---------------------------------------------------------- tolerance is UNCHANGED
def test_server_only_config_still_falls_back_to_default_instances(tmp_home):
    """A legitimate config with no [[instances]] keeps the existing fallback —
    only the *empty document* hole is plugged."""
    from mynah import config

    _write('[server]\nhost = "127.0.0.1"\napi_key = "sk-mynah-abc"\n')
    cfg = config.load()
    assert cfg.server.api_key == "sk-mynah-abc"
    assert [i.role for i in cfg.instances] == [i.role for i in config.default_instances()]


def test_partial_config_still_defaults_unknown_sections(tmp_home):
    from mynah import config

    _write('[server]\napi_key = "sk-mynah-abc"\n\n[[instances]]\nrole = "dictation"\n')
    cfg = config.load()
    assert cfg.cleanup.backend == "lmstudio"     # dataclass default, no error
    assert cfg.instance_by_role("dictation").port == 8765


def test_init_then_load_still_works(tmp_home):
    """`init()` writes and immediately re-reads — that path must stay green."""
    from mynah import config

    cfg = config.init()
    assert cfg.server.api_key.startswith("sk-mynah-")
    assert config.load().server.api_key == cfg.server.api_key


# ------------------------------------------------------------ CLI: no tracebacks
def test_cli_status_prints_clean_error_and_exits_nonzero(tmp_home, capsys):
    from mynah import cli

    _write("")
    with pytest.raises(SystemExit) as ei:
        cli.main(["status"])
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "empty or truncated" in err
    assert "Traceback" not in err


def test_cli_init_on_truncated_config_explains_force(tmp_home, capsys):
    from mynah import cli

    _write("")
    rc = cli.cmd_init(Namespace(force=False))
    assert rc == 2
    assert "init --force" in capsys.readouterr().err


def test_cli_init_force_repairs_a_truncated_config(tmp_home, capsys):
    from mynah import cli, config

    _write("")
    assert cli.cmd_init(Namespace(force=True)) == 0
    capsys.readouterr()
    assert config.load().server.api_key.startswith("sk-mynah-")


def test_rotate_key_repairs_a_blank_api_key(tmp_home, capsys):
    """rotate-key must NOT require a loadable config — a blank key is exactly the
    state it repairs, and load() now refuses to return such a config."""
    from mynah import cli, config

    _write('[server]\nhost = "127.0.0.1"\napi_key = ""\n\n'
           '[[instances]]\nrole = "dictation"\nport = 8765\n')
    assert cli.cmd_rotate_key(Namespace()) == 0
    capsys.readouterr()
    cfg = config.load()
    assert cfg.server.api_key.startswith("sk-mynah-")
    assert cfg.instance_by_role("dictation").port == 8765  # rest of the file survived


def test_doctor_reports_a_readable_config_failure(tmp_home):
    from mynah import doctor

    _write("")
    checks = doctor.run_checks()
    config_checks = [c for c in checks if c.name == "config"]
    assert config_checks, "doctor must still emit a config row"
    assert config_checks[-1].level == doctor.FAIL
    assert "empty or truncated" in config_checks[-1].detail
    assert doctor.summarize(checks) == doctor.FAIL


def test_doctor_json_survives_a_truncated_config(tmp_home, capsys):
    """The app decodes this stdout; it must stay valid JSON with a real reason."""
    import json

    from mynah import cli

    _write("")
    rc = cli.cmd_doctor(Namespace(json=True))
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["overall"] == "FAIL"
    assert any("empty or truncated" in c["detail"] for c in report["checks"])


def test_models_report_survives_a_truncated_config(tmp_home):
    """The first-run wizard greys out its Download button when this JSON fails."""
    from mynah import appapi

    _write("")
    report = appapi.models_report()
    assert report["models"]
    assert all(m["required"] is False for m in report["models"])  # no cfg → nothing required


def test_supervise_does_not_die_on_a_truncated_config(tmp_home, monkeypatch):
    """SUPERSEDES `test_supervise_exits_nonzero_without_a_traceback` (2026-08-20).

    That test pinned `rc == 1`, i.e. exit and let launchd respawn us every ~10s.
    It self-healed a login-time race, but at the cost of dying BEFORE writing
    run/supervisor.json — so a permanently bad config gave the app nothing to
    read and the user an eternal spinner with no reason. The supervisor now
    stays up with zero engines and publishes the reason instead; see
    DECISIONS §18 and tests/test_supervisor_degraded_boot.py for the full
    contract. All that is asserted here is what this file is about: the failure
    reaches the entrypoint as a sentence, never a traceback.
    """
    from mynah.supervisor import manager
    from mynah.supervisor.manager import Supervisor

    _write("")
    seen = {}
    monkeypatch.setattr(Supervisor, "run_foreground",
                        lambda self: seen.setdefault("sup", self) and 0)
    assert manager.supervise() == 0          # did NOT exit non-zero
    sup = seen["sup"]
    assert sup.instances == []               # …and brought up nothing
    assert "empty or truncated" in sup._config_error.message
