"""One `mynah models download` of a model at a time (TASK-210 review).

A download keeps running after the app quits (Sparkle's relaunch after an
update is the usual way), and the next launch's background upgrade would start
a second run of the same model: both append to one staging tarball and unpack
into one cache dir. Each run therefore holds an exclusive flock for the model;
a second run is refused at once (exit 75), the sweep never deletes under a
running download, and the models report says `download_running`.

Also here: a try that kept the earlier build because Mynah's build is not on
the mirror at all prints an outcome line, so the app does not count it as a
real failure.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
import types

import pytest

from mynah import config as config_mod
from mynah.models import registry
from mynah.models.download import (COMPLETE_MARKER, DownloadBusyError, _repo_cache_dir,
                                   download_lock, download_running,
                                   _download_lock_path)

DEFAULT = config_mod.DEFAULT_MIRROR_BASE_URL
ACC = registry.get("qwen3-asr-1.7b")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("MYNAH_MODEL_SOURCE", raising=False)
    monkeypatch.delenv("MYNAH_MODEL_MIRROR", raising=False)
    return tmp_path


class OtherProcess:
    """A real second process holding `model_id`'s download lock (flock is per
    open file, so the test process itself must not be the holder)."""

    def __init__(self, home, model_id):
        code = textwrap.dedent(f"""
            import os, sys, time
            os.environ["MYNAH_HOME"] = {str(home / "home")!r}
            from mynah.models.download import download_lock
            with download_lock({model_id!r}):
                print("held", flush=True)
                sys.stdin.read()
        """)
        self.proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True)
        assert self.proc.stdout.readline().strip() == "held"

    def release(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=20)

    def kill(self):
        self.proc.kill()
        self.proc.wait(timeout=20)


def test_second_holder_is_refused_and_lock_frees_on_exit(home):
    other = OtherProcess(home, ACC.id)
    try:
        assert download_running(ACC.id)
        with pytest.raises(DownloadBusyError, match="already running"):
            with download_lock(ACC.id):
                pytest.fail("must not get the lock")
    finally:
        other.release()
    assert not download_running(ACC.id)
    with download_lock(ACC.id):
        pass


def test_a_killed_holder_leaves_no_stale_lock(home):
    other = OtherProcess(home, ACC.id)
    other.kill()  # SIGKILL: no cleanup code runs
    assert _download_lock_path(ACC.id).exists()
    assert not download_running(ACC.id)
    with download_lock(ACC.id):
        pass


def test_locks_are_per_model(home):
    other = OtherProcess(home, ACC.id)
    try:
        with download_lock("qwen3-asr-0.6b"):  # not refused
            pass
    finally:
        other.release()


def test_no_lock_file_reads_as_not_running(home):
    assert not download_running("never-downloaded")


def _run(monkeypatch, model_id=ACC.id) -> int:
    from mynah import cli
    return cli.cmd_models(types.SimpleNamespace(
        models_cmd="download", id=model_id, role=None, all=False,
        no_fallback=False, legacy_build=False))


def test_download_while_another_run_holds_it_exits_75_and_fetches_nothing(home, monkeypatch,
                                                                          capsys):
    from mynah import cli, models

    calls = []
    monkeypatch.setattr(models, "download_from_mirror",
                        lambda *a, **k: calls.append("mirror") or "x")
    monkeypatch.setattr(models, "download", lambda *a, **k: calls.append("hf") or "x")
    other = OtherProcess(home, ACC.id)
    try:
        assert _run(monkeypatch) == cli.DOWNLOAD_BUSY_EXIT == 75
    finally:
        other.release()
    assert calls == []
    assert "already running" in capsys.readouterr().err


def test_download_holds_the_lock_while_it_works(home, monkeypatch):
    from mynah import models

    seen = []

    def mirror(spec, base, hf, **_kw):
        seen.append(download_running(spec.id))
        cdir = _repo_cache_dir(hf, spec.hf_repo)
        (cdir / "snapshots" / "rev1").mkdir(parents=True)
        with open(cdir / "snapshots" / "rev1" / "model.safetensors", "wb") as f:
            f.truncate(spec.approx_bytes)
        (cdir / "refs").mkdir()
        (cdir / "refs" / "main").write_text("rev1")
        (cdir / COMPLETE_MARKER).write_text("")
        return str(cdir)

    monkeypatch.setattr(models, "download_from_mirror", mirror)
    # download_running opens its own fd: from the same process a held flock on
    # another fd still reads as held (BSD flock is per open file).
    assert _run(monkeypatch) == 0
    assert seen == [True]
    assert not download_running(ACC.id)


def test_report_carries_download_running(home):
    from mynah import appapi

    def acc():
        return next(m for m in appapi.models_report()["models"] if m["id"] == ACC.id)

    assert acc()["download_running"] is False
    other = OtherProcess(home, ACC.id)
    try:
        assert acc()["download_running"] is True
    finally:
        other.release()


def test_sweep_leaves_a_model_another_run_is_downloading(home, monkeypatch):
    from mynah import cli

    dropped = []
    monkeypatch.setattr(cli, "_drop_earlier_build",
                        lambda spec, hf, *, log: dropped.append(spec.id) or 0)

    class St:
        serving_repo = ACC.hf_repo
        legacy_on_disk_bytes = 1

    from mynah import models
    monkeypatch.setattr(models, "status", lambda spec, hf: St())
    other = OtherProcess(home, ACC.id)
    try:
        cli._sweep_earlier_builds(home / "hf", log=lambda m: None)
    finally:
        other.release()
    assert ACC.id not in dropped
    cli._sweep_earlier_builds(home / "hf", log=lambda m: None)
    assert ACC.id in dropped
