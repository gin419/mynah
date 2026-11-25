"""`mynah config repair` rebuilds an unusable config.toml and keeps the key (TASK-204).

The app's Health "Make a new settings file" used to run `mynah init`, which only
re-reads an existing file — so an unparseable config.toml was never rebuilt.
Gin's call (2026-11-11): rebuild it, but keep the api key every client already
uses. These tests pin the key's sources (running supervisor → broken file's text
→ freshly minted), the aside file, and that the JSON never carries the key.

Only fake keys and temp homes here; the "supervisor" is this test process and
its "engines" are sleeping Python children with an engine-shaped argv. Since
TASK-256 the supervisor hands each engine the key in $MYNAH_API_KEY, never in
argv, so the children carry it there by default; `via="argv"` spawns one the
way a supervisor before 0.4.3 did (`--api-key`), which a repair still reads.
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
               home: str | None = None, via: str = "env") -> int:
        argv = [sys.executable, "-c", "import time; time.sleep(60)", "-m", module,
                "--host", "127.0.0.1", "--port", "8765"]
        env = {**os.environ, "MYNAH_HOME": home or str(tmp_home)}
        env.pop("MYNAH_API_KEY", None)
        if key is not None and via == "argv":
            argv += ["--api-key", key]
        elif key is not None:
            env["MYNAH_API_KEY"] = key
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
        "moved_to": None, "key_kept": True, "source": None, "settings_reset": False,
        "reason": None, "error": None,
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
    # Nothing was replaced, so the aside copy is taken back: no key-bearing
    # litter, and retries don't pile up -1, -2, ... copies.
    assert res["moved_to"] is None and res["settings_reset"] is False
    assert _asides() == []
    for _ in range(2):
        assert config_repair.repair(supervisor_key=lambda: None)["moved_to"] is None
    assert _asides() == []


def test_a_replace_that_does_not_read_back_keeps_and_reports_the_aside(tmp_home, monkeypatch):
    """Once config.toml WAS replaced, the aside holds the only copy of the old bytes."""
    from mynah import config, config_repair

    original = _broken()
    _write_config(original)
    real_load = config.load

    def tampered_load(*a, **k):
        cfg = real_load(*a, **k)  # raises on the broken file, as the health checks expect
        cfg.server.api_key = "sk-mynah-test-not-what-was-written"
        return cfg

    # Only the read-back after the replace gets far enough to see a "different" key.
    monkeypatch.setattr(config, "load", tampered_load)
    res = config_repair.repair(supervisor_key=lambda: None)
    assert res["action"] == "failed" and res["ok"] is False
    assert res["settings_reset"] is True
    assert res["moved_to"] and [str(a) for a in _asides()] == [res["moved_to"]]
    assert _asides()[0].read_text(encoding="utf-8") == original


# ------------------------------------------------------------------- supervisor source guards
def _args(key: str, home: str | None, module: str = "mynah._engine_serve", via: str = "env"):
    def args_of(pid):
        env = {} if home is None else {"MYNAH_HOME": home}
        argv = ["python", "-m", module]
        if via == "argv":
            argv += ["--api-key", key]
        else:
            env["MYNAH_API_KEY"] = key
        return (argv, env)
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


def test_child_whose_parent_cannot_be_read_is_ignored(tmp_home):
    """An unknown parent proves nothing: the pid may have been reused."""
    from mynah import config_repair

    _write_supervisor([os.getpid()])
    assert config_repair.key_from_supervisor(
        args_of=_args(SUP_KEY, str(tmp_home)), ppid_of=lambda pid: None) is None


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

    pid = spawn_engine(key="sk spaced key", via="argv")
    _wait_argv(pid)
    _write_supervisor([pid])
    assert config_repair.key_from_supervisor() == "sk spaced key"


# ------------------------------------------------------------------- TASK-256 transport
def test_real_child_env_key_is_read_exactly(tmp_home, spawn_engine):
    """AC#3: the key now lives in the engine's environment; read it back intact."""
    from mynah import config_repair

    pid = spawn_engine(key="sk spaced env key")
    _wait_argv(pid)
    assert "sk spaced env key" not in " ".join(config_repair.proc_args(pid)[0])
    _write_supervisor([pid])
    assert config_repair.key_from_supervisor() == "sk spaced env key"


def test_repair_recovers_the_key_of_an_engine_from_an_older_supervisor(
        tmp_home, spawn_engine, capsys):
    """Across an update the running engines may still be the old generation's,
    started with `--api-key`: a repair in that window still keeps the key."""
    from mynah import config

    _write_config(_broken())
    engine = spawn_engine(via="argv")
    _wait_argv(engine)
    _write_supervisor([engine])

    rc, res, out = _run_json(capsys)
    assert rc == 0 and res["source"] == "supervisor" and res["key_kept"] is True
    assert config.load().server.api_key == SUP_KEY
    assert SUP_KEY not in out


def test_old_and_new_generation_engines_with_the_same_key_agree(tmp_home, spawn_engine):
    from mynah import config_repair

    old = spawn_engine(via="argv")
    new = spawn_engine()
    _wait_argv(old)
    _wait_argv(new)
    _write_supervisor([old, new])
    assert config_repair.key_from_supervisor() == SUP_KEY


def test_argv_key_wins_over_env_key_as_it_does_in_the_engine(tmp_home):
    """mynah.engine_key.resolve: an explicit --api-key beats $MYNAH_API_KEY."""
    from mynah import config_repair

    _write_supervisor([os.getpid()])
    me = os.getpid()

    def both(pid):
        return (["python", "-m", "mynah._engine_serve", "--api-key", "sk-mynah-test-flag"],
                {"MYNAH_HOME": str(tmp_home), "MYNAH_API_KEY": "sk-mynah-test-env"})

    assert config_repair.key_from_supervisor(args_of=both, ppid_of=lambda pid: me) \
        == "sk-mynah-test-flag"


@pytest.mark.parametrize("via", ["env", "argv"])
def test_fake_reader_finds_the_key_by_either_transport(tmp_home, via):
    from mynah import config_repair

    _write_supervisor([os.getpid()])
    me = os.getpid()
    assert config_repair.key_from_supervisor(
        args_of=_args(SUP_KEY, str(tmp_home), via=via), ppid_of=lambda pid: me) == SUP_KEY


def test_an_env_key_on_a_non_engine_process_is_ignored(tmp_home):
    from mynah import config_repair

    _write_supervisor([os.getpid()])
    me = os.getpid()
    assert config_repair.key_from_supervisor(
        args_of=_args(SUP_KEY, str(tmp_home), module="mynah._llm_serve"),
        ppid_of=lambda pid: me) is None


def test_config_repair_is_published_for_feature_detection():
    from mynah import appapi

    assert "config repair" in appapi.version_info()["commands"]


# ------------------------------------------------------------------- review follow-ups
def test_repair_says_settings_reset_live_and_never_asks_for_a_restart(tmp_home, capsys):
    """The supervisor reloads config.toml by itself: the defaults apply at once."""
    from mynah import cli

    _write_config(_broken())
    rc, res, _ = _run_json(capsys)
    assert rc == 0 and res["action"] == "repaired" and res["settings_reset"] is True

    _write_config(_broken())
    assert cli.main(["config", "repair"]) == 0
    human = capsys.readouterr().out
    assert "restart" not in human
    assert "defaults" in human and "config.toml.broken-" in human


@pytest.mark.parametrize("key", ["paired", "mynah", "home", "config", "toml", "broken"])
def test_a_short_key_never_mangles_the_fixed_fields(tmp_home, key, capsys):
    """Only free text is scrubbed; action/source/paths are ours, never the key's."""
    from mynah import config, paths

    _write_config(f'[server]\napi_key = "{key}"\n{BROKEN_TAIL}')
    rc, res, _ = _run_json(capsys)
    assert rc == 0
    assert res["action"] == "repaired" and res["source"] == "broken_file"
    assert res["config_path"] == str(paths.config_path())
    assert res["moved_to"].startswith(str(paths.home()) + "/config.toml.broken-")
    fixed = {k: v for k, v in res.items() if k not in ("reason", "error")}
    assert "<redacted>" not in json.dumps(fixed)
    assert config.load().server.api_key == key


def test_free_text_fields_are_still_scrubbed():
    from mynah import config_repair

    res = config_repair._redact(
        {"action": "repaired", "reason": f"bad {FILE_KEY} here", "error": f"x{SUP_KEY}"},
        {FILE_KEY, SUP_KEY})
    assert res == {"action": "repaired", "reason": "bad <redacted> here", "error": "x<redacted>"}


def test_server_lookalikes_inside_a_prompt_are_not_a_key():
    from mynah import config_repair

    fake = 'api_key = "sk-mynah-from-prompt"'
    basic = f'[cleanup]\nsystem_prompt = """\n[server]\n{fake}\n"""\n'
    assert config_repair.key_from_text(basic + BROKEN_TAIL) is None
    literal = f"[cleanup]\nsystem_prompt = '''\n[server]\n{fake}\n'''\n"
    assert config_repair.key_from_text(literal + BROKEN_TAIL) is None
    # A real key plus a look-alike in a prompt is NOT ambiguous: the real one wins.
    real = f'[server]\napi_key = "{FILE_KEY}"\n'
    assert config_repair.key_from_text(real + basic + BROKEN_TAIL) == FILE_KEY
    # An escaped quote does not close the prompt early.
    tricky = '[cleanup]\np = """ say \\""" ok\n[server]\n' + fake + '\n"""\n'
    assert config_repair.key_from_text(tricky) is None
    # A multi-line string that opens and closes on one line carries nothing over.
    oneliner = f'[cleanup]\np = """x"""\n[server]\napi_key = "{FILE_KEY}"\n'
    assert config_repair.key_from_text(oneliner + BROKEN_TAIL) == FILE_KEY
    # A quote run inside a single-line string or comment opens nothing.
    quoted = f'[cleanup]\np = "a \'\'\' b" # """\n[server]\napi_key = "{FILE_KEY}"\n'
    assert config_repair.key_from_text(quoted + BROKEN_TAIL) == FILE_KEY


def test_a_damaged_header_makes_its_lines_untrusted():
    from mynah import config_repair

    cut = '[cleanup\napi_key = "sk-mynah-cleanup-key"\n'
    assert config_repair.key_from_text('[server]\nhost = "127.0.0.1"\n' + cut) is None
    assert config_repair.key_from_text(f'[server]\napi_key = "{FILE_KEY}"\n' + cut) == FILE_KEY
    assert config_repair.key_from_text(f'[server] # note\napi_key = "{FILE_KEY}"\n') == FILE_KEY
    assert config_repair.key_from_text(f'[server.sub]\napi_key = "{FILE_KEY}"\n') is None


def test_a_concurrent_repair_waits_and_then_finds_nothing_to_do(tmp_home):
    """The second click re-checks under the lock and keeps the first one's key."""
    import threading

    from mynah import config, config_repair

    _write_config(_broken('api_key = "'))  # nothing recoverable: each run would mint a key
    out: dict = {}
    with config_repair._RepairLock():
        t = threading.Thread(
            target=lambda: out.update(config_repair.repair(supervisor_key=lambda: None)))
        t.start()
        time.sleep(0.2)
        assert t.is_alive()  # blocked on the lock
        config.init(force=True)  # the first repair finishing while the second waits
        first = config.load().server.api_key
    t.join(5)
    assert out["action"] == "none" and out["ok"] is True
    assert config.load().server.api_key == first
    assert _asides() == []


def test_a_held_lock_times_out_into_a_clean_failure(tmp_home):
    from mynah import config_repair, paths

    _write_config(_broken())
    original = paths.config_path().read_bytes()
    with config_repair._RepairLock():
        res = config_repair.repair(supervisor_key=lambda: None, lock_timeout_s=0.1)
    assert res["action"] == "failed" and "another config repair" in res["error"]
    assert paths.config_path().read_bytes() == original and _asides() == []


def test_a_file_changed_mid_repair_is_never_replaced(tmp_home):
    from mynah import config_repair, paths

    _write_config(_broken())
    edited = '[server]\napi_key = "sk-mynah-test-edited"\n'

    def editor_writes_meanwhile():
        paths.config_path().write_text(edited, encoding="utf-8")
        return None

    res = config_repair.repair(supervisor_key=editor_writes_meanwhile)
    assert res["action"] == "failed" and "changed while" in res["error"]
    assert paths.config_path().read_text(encoding="utf-8") == edited
    assert res["moved_to"] is None and _asides() == []
