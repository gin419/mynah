"""Atomic config.toml writes — the 2026-08-18 empty-config root cause.

Every writer of ~/.mynah/config.toml used to `Path.write_text`, i.e. truncate the
file to zero bytes and only then write. At login the app and the launchd
supervisor start simultaneously; the supervisor's one-shot `config.load()` landed
inside that window, read an EMPTY document, and froze `api_key = ""` into every
engine it spawned for the next 39 hours (dictation answered 403 to everything and
the supervisor's own probe then force-restarted a perfectly healthy engine into
the crash-loop breaker).

These tests pin the invariant that closes it: a reader of config.toml must never
observe anything but the complete old or the complete new content.
"""
from __future__ import annotations

import os
import stat
from argparse import Namespace

import pytest


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    yield tmp_path


# --------------------------------------------------------------- the helper itself
def test_atomic_write_content_and_mode(tmp_path):
    from mynah import paths

    target = tmp_path / "sub" / "config.toml"
    paths.atomic_write_text(target, "hello = 1\n")
    assert target.read_text(encoding="utf-8") == "hello = 1\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    # …and again over an existing file
    paths.atomic_write_text(target, "hello = 2\n")
    assert target.read_text(encoding="utf-8") == "hello = 2\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_atomic_write_leaves_no_tmp_files(tmp_path):
    from mynah import paths

    target = tmp_path / "config.toml"
    for i in range(5):
        paths.atomic_write_text(target, f"n = {i}\n")
    assert [p.name for p in tmp_path.iterdir()] == ["config.toml"]


def test_atomic_write_cleans_up_tmp_on_failure(tmp_path, monkeypatch):
    from mynah import paths

    target = tmp_path / "config.toml"
    paths.atomic_write_text(target, "good = 1\n")

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(paths.os, "replace", boom)
    with pytest.raises(OSError):
        paths.atomic_write_text(target, "bad = 1\n")
    # the old content survived and nothing was littered
    assert target.read_text(encoding="utf-8") == "good = 1\n"
    assert [p.name for p in tmp_path.iterdir()] == ["config.toml"]


def test_atomic_write_target_is_never_empty_midway(tmp_path, monkeypatch):
    """The core guarantee: at the instant of the swap the target still holds the
    OLD bytes — there is no moment where a reader sees a zero-length config."""
    from mynah import paths

    target = tmp_path / "config.toml"
    paths.atomic_write_text(target, "old = 1\n")

    seen: list[str] = []
    real_replace = os.replace

    def spy(src, dst, *a, **k):
        # what a concurrent reader would see right before the swap
        seen.append(target.read_text(encoding="utf-8"))
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(paths.os, "replace", spy)
    paths.atomic_write_text(target, "new = 1\n")
    assert seen == ["old = 1\n"]  # never "" — no truncate window
    assert target.read_text(encoding="utf-8") == "new = 1\n"


def test_atomic_write_never_widens_permissions(tmp_path, monkeypatch):
    """The api key must not be readable by others for even one instant: the file
    is chmod'd BEFORE it is moved into place, never after."""
    from mynah import paths

    target = tmp_path / "config.toml"
    modes: list[int] = []
    real_replace = os.replace

    def spy(src, dst, *a, **k):
        modes.append(stat.S_IMODE(os.stat(src).st_mode))
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(paths.os, "replace", spy)
    paths.atomic_write_text(target, "k = 1\n", mode=0o600)
    assert modes == [0o600]


# ------------------------------------------------- every config.toml writer uses it
def _replace_spy(monkeypatch):
    """Record (target-content-before-swap) for every os.replace onto config.toml."""
    from mynah import paths

    calls: list[str | None] = []
    real_replace = os.replace

    def spy(src, dst, *a, **k):
        dstp = str(dst)
        if dstp.endswith("config.toml"):
            try:
                calls.append(open(dstp, encoding="utf-8").read())
            except OSError:
                calls.append(None)  # first write — no previous file
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(paths.os, "replace", spy)
    return calls


def test_init_writes_config_atomically(tmp_home, monkeypatch):
    from mynah import config, paths

    calls = _replace_spy(monkeypatch)
    cfg = config.init()
    assert calls == [None]  # went through os.replace, not truncate+write
    assert stat.S_IMODE(paths.config_path().stat().st_mode) == 0o600
    assert cfg.server.api_key


def test_instance_toggle_writes_config_atomically(tmp_home, monkeypatch):
    from mynah import cli, config, paths

    config.init()
    before = paths.config_path().read_text(encoding="utf-8")
    calls = _replace_spy(monkeypatch)
    assert cli.cmd_instance(Namespace(role="enhance", enable=False)) == 0
    assert calls == [before]  # the old config was intact right up to the swap
    assert stat.S_IMODE(paths.config_path().stat().st_mode) == 0o600
    assert config.load().instance_by_role("enhance").enabled is False


def test_rotate_key_writes_config_atomically(tmp_home, monkeypatch, capsys):
    from mynah import cli, config, paths

    old_key = config.init().server.api_key
    before = paths.config_path().read_text(encoding="utf-8")
    calls = _replace_spy(monkeypatch)
    assert cli.cmd_rotate_key(Namespace()) == 0
    capsys.readouterr()
    assert calls == [before]
    assert stat.S_IMODE(paths.config_path().stat().st_mode) == 0o600
    new_key = config.load().server.api_key
    assert new_key and new_key != old_key


def test_failed_toggle_does_not_rewrite_the_file(tmp_home, monkeypatch, capsys):
    """A rejected edit must not touch the file at all — the old code "restored the
    original" with another truncate+write, adding an empty-read window for free."""
    import tomllib

    from mynah import cli, config, paths

    config.init()
    before = paths.config_path().read_text(encoding="utf-8")
    mtime = paths.config_path().stat().st_mtime_ns
    calls = _replace_spy(monkeypatch)
    # force the POST-edit validation to fail (the first loads() call parses the
    # original file and must still succeed)
    real_loads = tomllib.loads
    state = {"n": 0}

    def flaky(text):
        state["n"] += 1
        if state["n"] >= 2:
            raise ValueError("nope")
        return real_loads(text)

    monkeypatch.setattr(tomllib, "loads", flaky)
    rc = cli.cmd_instance(Namespace(role="enhance", enable=False))
    assert rc == 1
    assert "nothing was written" in capsys.readouterr().err
    assert calls == []  # not written at all
    assert paths.config_path().read_text(encoding="utf-8") == before
    assert paths.config_path().stat().st_mtime_ns == mtime
