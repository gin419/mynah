"""`mynah config repair` rebuilds an unusable config.toml and keeps the key (TASK-204).

The app's Health "Make a new settings file" used to run `mynah init`, which only
re-reads an existing file — so an unparseable config.toml was never rebuilt.
Gin's call (2026-11-11): rebuild it, but keep the api key every client already
uses. These tests pin the key's sources (running supervisor → broken file's text
→ freshly minted), the aside file, and that the JSON never carries the key.

Only fake keys and temp homes here; the "supervisor" is this test process and
its "engines" are sleeping Python children with an engine-shaped argv.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time

import pytest

SUP_KEY = "sk-mynah-test-supervisor-key"
FILE_KEY = "sk-mynah-test-file-key"
BROKEN_TAIL = '\n[[instances]\nrole = "dictation\n'  # unterminated header + string


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("MYNAH_HOME", str(home))
    yield home


def _write_config(text: str) -> None:
    from mynah import paths

    paths.ensure_dirs()
    paths.config_path().write_text(text, encoding="utf-8")
    os.chmod(paths.config_path(), 0o600)


def _broken(key_line: str = f'api_key = "{FILE_KEY}"') -> str:
    return f'[server]\nhost = "127.0.0.1"\n{key_line}\n{BROKEN_TAIL}'


def _write_supervisor(child_pids: list[int], sup_pid: int | None = None) -> None:
    from mynah.supervisor import state as sstate

    sstate.write(sstate.SupervisorState(
        pid=sup_pid if sup_pid is not None else os.getpid(),
        instances=[sstate.InstanceState(role=f"r{i}", port=8765 + i, model="m", child_pid=pid)
                   for i, pid in enumerate(child_pids)],
    ))


@pytest.fixture
def spawn_engine(tmp_home):
    """Start a sleeping child whose argv looks like an engine the supervisor spawned."""
    procs: list[subprocess.Popen] = []

    def _spawn(module: str = "mynah._engine_serve", key: str | None = SUP_KEY,
               home: str | None = None) -> int:
        argv = [sys.executable, "-c", "import time; time.sleep(60)", "-m", module,
                "--host", "127.0.0.1", "--port", "8765"]
        if key is not None:
            argv += ["--api-key", key]
        env = {**os.environ, "MYNAH_HOME": home or str(tmp_home)}
        p = subprocess.Popen(argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)
        return p.pid

    yield _spawn
    for p in procs:
        p.kill()
        p.wait()


def _wait_argv(pid: int) -> None:
    """A just-forked child can briefly still show the parent's argv."""
    from mynah import config_repair

    for _ in range(50):
        got = config_repair.proc_args(pid)
        if got and "--port" in got[0]:
            return
        time.sleep(0.05)


def _asides():
    from mynah import paths

    return sorted(paths.home().glob("config.toml.broken-*"))


def _run_json(capsys) -> tuple[int, dict, str]:
    from mynah import cli

    rc = cli.main(["config", "repair", "--json"])
    out = capsys.readouterr().out
    return rc, json.loads(out), out


# ------------------------------------------------------------------- the AC cases
def test_unparseable_with_running_supervisor_keeps_the_supervisors_key(tmp_home, spawn_engine, capsys):
    from mynah import config, paths

    original = _broken()  # carries a DIFFERENT, readable key: the live one must win
    _write_config(original)
    engine = spawn_engine()
    enhance = spawn_engine(module="mynah._llm_serve", key=None)  # keyless child is skipped
    _wait_argv(engine)
    _write_supervisor([enhance, engine])

    rc, res, out = _run_json(capsys)

    assert rc == 0 and res["ok"] is True
    assert res["action"] == "repaired"
    assert res["key_kept"] is True and res["source"] == "supervisor"
    assert config.load().server.api_key == SUP_KEY
    asides = _asides()
    assert [str(a) for a in asides] == [res["moved_to"]]
    assert asides[0].read_text(encoding="utf-8") == original
    assert stat.S_IMODE(asides[0].stat().st_mode) == 0o600
    assert stat.S_IMODE(paths.config_path().stat().st_mode) == 0o600
    assert SUP_KEY not in out and FILE_KEY not in out


def test_no_supervisor_but_intact_key_line_keeps_that_key(tmp_home, capsys):
    from mynah import config

    _write_config(_broken())
    rc, res, out = _run_json(capsys)

    assert rc == 0 and res["action"] == "repaired"
    assert res["key_kept"] is True and res["source"] == "broken_file"
    assert config.load().server.api_key == FILE_KEY
    assert FILE_KEY not in out
    assert len(_asides()) == 1


def test_nothing_recoverable_mints_a_new_key_and_says_so(tmp_home, capsys):
    from mynah import config

    _write_config(_broken('api_key = "sk-mynah-cut-off'))  # the key line itself is damaged
    rc, res, out = _run_json(capsys)

    assert rc == 0 and res["ok"] is True and res["action"] == "repaired"
    assert res["key_kept"] is False and res["source"] == "generated"
    new = config.load().server.api_key
    assert new.startswith("sk-mynah-") and new not in out
    assert "cut-off" not in new


def test_healthy_config_is_left_untouched(tmp_home, capsys):
    from mynah import config, paths

    config.init()
    before = paths.config_path().read_bytes()
    mtime = paths.config_path().stat().st_mtime_ns
    key = config.load().server.api_key

    rc, res, out = _run_json(capsys)

    assert rc == 0 and res == {
        "ok": True, "action": "none", "config_path": str(paths.config_path()),
        "moved_to": None, "key_kept": True, "source": None, "reason": None, "error": None,
    }
    assert paths.config_path().read_bytes() == before
    assert paths.config_path().stat().st_mtime_ns == mtime
    assert _asides() == []
    assert key not in out


def test_an_existing_aside_file_is_never_overwritten(tmp_home):
    from mynah import config_repair, paths

    now = 1_762_831_647.0  # fixed clock → a predictable aside name
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
    taken = paths.home() / f"config.toml.broken-{stamp}"
    _write_config(_broken())
    taken.write_text("an earlier repair's file\n", encoding="utf-8")

    res = config_repair.repair(supervisor_key=lambda: None, now=now)
    res2_original = paths.config_path().read_text(encoding="utf-8")
    _write_config(_broken())  # broken again, same second
    res2 = config_repair.repair(supervisor_key=lambda: None, now=now)

    assert taken.read_text(encoding="utf-8") == "an earlier repair's file\n"
    assert res["moved_to"] == f"{taken}-1"
    assert res2["moved_to"] == f"{taken}-2"
    assert "[server]" in res2_original


def test_json_never_contains_the_key_for_any_outcome(tmp_home, spawn_engine, capsys):
    """One sweep over every source, CLI json and human output alike."""
    from mynah import cli, config

    # supervisor
    _write_config(_broken())
    engine = spawn_engine()
    _wait_argv(engine)
    _write_supervisor([engine])
    for argv in (["config", "repair", "--json"], ["config", "--json", "repair"]):
        _write_config(_broken())
        assert cli.main(argv) == 0
        out = capsys.readouterr().out
        assert json.loads(out)["source"] == "supervisor"
        assert SUP_KEY not in out and FILE_KEY not in out
    # human output
    _write_config(_broken())
    assert cli.main(["config", "repair"]) == 0
    out = capsys.readouterr()
    assert SUP_KEY not in out.out + out.err and FILE_KEY not in out.out + out.err
    # generated
    from mynah.supervisor import state as sstate
    sstate.clear()
    _write_config(_broken('api_key = "'))
    assert cli.main(["config", "repair", "--json"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["source"] == "generated"
    assert config.load().server.api_key not in out


# ------------------------------------------------------------------- key rules (TASK-189/192)
def test_recovered_key_is_trimmed_like_load_does(tmp_home):
    from mynah import config, config_repair

    _write_config(_broken('api_key = "  sk-mynah-padded \\t"'))
    res = config_repair.repair(supervisor_key=lambda: None)
    assert res["source"] == "broken_file"
    assert config.load().server.api_key == "sk-mynah-padded"


@pytest.mark.parametrize("line", ['api_key = ""', 'api_key = "   "', 'api_key = 12345',
                                  'api_key = "sk　wide"'])
def test_an_unusable_key_in_the_broken_file_is_not_kept(tmp_home, line):
    from mynah import config, config_repair

    _write_config(_broken(line))
    res = config_repair.repair(supervisor_key=lambda: None)
    assert res["source"] == "generated" and res["key_kept"] is False
    assert config.load().server.api_key.startswith("sk-mynah-")


def test_a_key_with_quote_and_backslash_round_trips(tmp_home):
    from mynah import config, config_repair

    _write_config(_broken(r'api_key = "sk-q\"uote\\back"'))
    res = config_repair.repair(supervisor_key=lambda: None)
    assert res["source"] == "broken_file"
    assert config.load().server.api_key == 'sk-q"uote\\back'


def test_a_key_outside_server_is_not_taken(tmp_home):
    from mynah import config_repair

    text = f'[cleanup]\napi_key = "{FILE_KEY}"\n{BROKEN_TAIL}'
    assert config_repair.key_from_text(text) is None
    assert config_repair.key_from_text(_broken()) == FILE_KEY


def test_a_parseable_config_without_a_key_is_repaired_too(tmp_home):
    """ConfigError (blank key) is just as unusable as a syntax error."""
    from mynah import config, config_repair

    _write_config('[server]\napi_key = ""\n')
    res = config_repair.repair(supervisor_key=lambda: SUP_KEY)
    assert res["action"] == "repaired" and res["source"] == "supervisor"
    assert "ConfigError" in res["reason"]
    assert config.load().server.api_key == SUP_KEY


def test_missing_config_with_running_supervisor_is_created_with_its_key(tmp_home):
    from mynah import config, config_repair

    res = config_repair.repair(supervisor_key=lambda: SUP_KEY)
    assert res["action"] == "created" and res["moved_to"] is None
    assert res["key_kept"] is True and res["source"] == "supervisor"
    assert config.load().server.api_key == SUP_KEY


def test_a_failed_repair_reports_ok_false_and_exit_1(tmp_home, monkeypatch, capsys):
    from mynah import config_repair, paths

    _write_config(_broken())
    original = paths.config_path().read_bytes()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(paths, "atomic_write_text", boom)
    rc, res, out = _run_json(capsys)
    assert rc == 1 and res["ok"] is False and res["action"] == "failed"
    assert res["key_kept"] is None and "disk full" in res["error"]
    assert paths.config_path().read_bytes() == original  # nothing replaced
    assert FILE_KEY not in out


# ------------------------------------------------------------------- supervisor source guards
def _args(key: str, home: str | None, module: str = "mynah._engine_serve"):
    def args_of(pid):
        env = {} if home is None else {"MYNAH_HOME": home}
        return (["python", "-m", module, "--api-key", key], env)
    return args_of


def test_no_supervisor_state_means_no_supervisor_key(tmp_home):
    from mynah import config_repair

    assert config_repair.key_from_supervisor(args_of=_args(SUP_KEY, None)) is None


def test_dead_supervisor_is_ignored(tmp_home):
    from mynah import config_repair

    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    _write_supervisor([os.getpid()], sup_pid=dead.pid)
    assert config_repair.key_from_supervisor(
        args_of=_args(SUP_KEY, str(tmp_home)), ppid_of=lambda pid: dead.pid) is None


def test_engine_of_another_mynah_home_is_ignored(tmp_home):
    from mynah import config_repair

    _write_supervisor([os.getpid()])
    me = os.getpid()
    assert config_repair.key_from_supervisor(
        args_of=_args(SUP_KEY, "/somewhere/else"), ppid_of=lambda pid: me) is None
    # no stamp at all = an engine from before the stamp existed: still ours
    assert config_repair.key_from_supervisor(
        args_of=_args(SUP_KEY, None), ppid_of=lambda pid: me) == SUP_KEY


def test_child_of_a_different_parent_is_ignored(tmp_home):
    from mynah import config_repair

    _write_supervisor([os.getpid()])
    assert config_repair.key_from_supervisor(
        args_of=_args(SUP_KEY, str(tmp_home)), ppid_of=lambda pid: 1) is None


def test_non_engine_process_is_ignored(tmp_home):
    from mynah import config_repair

    _write_supervisor([os.getpid()])
    me = os.getpid()
    assert config_repair.key_from_supervisor(
        args_of=_args(SUP_KEY, str(tmp_home), module="something.else"),
        ppid_of=lambda pid: me) is None


def test_engines_that_disagree_yield_no_supervisor_key(tmp_home, spawn_engine):
    from mynah import config_repair

    a = spawn_engine(key=SUP_KEY)
    b = spawn_engine(key="sk-mynah-test-other")
    _wait_argv(a)
    _wait_argv(b)
    _write_supervisor([a, b])
    assert config_repair.key_from_supervisor() is None


def test_real_child_argv_is_read_exactly(tmp_home, spawn_engine):
    """The in-process reader keeps a key with a space intact (ps would split it)."""
    from mynah import config_repair

    pid = spawn_engine(key="sk spaced key")
    _wait_argv(pid)
    _write_supervisor([pid])
    assert config_repair.key_from_supervisor() == "sk spaced key"


def test_config_repair_is_published_for_feature_detection():
    from mynah import appapi

    assert "config repair" in appapi.version_info()["commands"]
