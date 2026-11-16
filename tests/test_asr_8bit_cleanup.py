"""The fp16 Accurate build goes once the 8-bit one is whole (TASK-210).

Gin's decision (2026-11-15): once the 8-bit build is downloaded AND verified
whole, the old 4.7 GB fp16 cache is deleted automatically; until then the fp16
build keeps serving. Every branch of that rule, plus `models remove --partial`:
a cancelled upgrade gives back only the half-done 8-bit files, never the fp16
build Accurate still runs on.

Sparse files in tmp dirs; fakes stand in for the mirror and Hugging Face.
"""
from __future__ import annotations

import hashlib
import json
import re
import types
from argparse import Namespace
from pathlib import Path

import pytest

from mynah import config as config_mod
from mynah.models import mark_proven, registry, remove_legacy, remove_partial, status
from mynah.models.download import (COMPLETE_MARKER, DOWNLOADING_MARKER, MirrorError,
                                   _repo_cache_dir, _staging_for)

DEFAULT = config_mod.DEFAULT_MIRROR_BASE_URL
ACC = registry.get("qwen3-asr-1.7b")
Q8_REPO, FP16_REPO = ACC.hf_repo, ACC.legacy_repos[0].hf_repo
Q8_BYTES, FP16_BYTES = ACC.approx_bytes, ACC.legacy_repos[0].approx_bytes


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "mirror")
    monkeypatch.setenv("MYNAH_MODEL_MIRROR", DEFAULT)
    return tmp_path / "hf"


def _cache(hf: Path, repo: str, size: int, *, marker: str | None = COMPLETE_MARKER) -> Path:
    """A cache dir holding one sparse `size`-byte weights file."""
    cdir = _repo_cache_dir(hf, repo)
    blob = cdir / "blobs" / hashlib.sha256(repo.encode()).hexdigest()
    blob.parent.mkdir(parents=True, exist_ok=True)
    with open(blob, "wb") as f:
        f.truncate(size)
    snap = cdir / "snapshots" / "rev1"
    snap.mkdir(parents=True, exist_ok=True)
    link = snap / "model.safetensors"
    if not link.is_symlink():
        link.symlink_to(Path("..", "..", "blobs", blob.name))
    (cdir / "refs").mkdir(exist_ok=True)
    (cdir / "refs" / "main").write_text("rev1")
    if marker:
        (cdir / marker).write_text("")
    return cdir


def _staging(hf: Path, repo: str, size: int) -> Path:
    p = _staging_for(_repo_cache_dir(hf, repo))
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.truncate(size)
    return p


class Mirror:
    """Mynah's mirror as `_download_model` sees it. `q8` says what fetching
    the 8-bit build does: "whole" lands a finished cache, "unfinished" returns
    a path while the cache is still flagged as downloading (a check that must
    not be trusted), "fail" raises."""

    def __init__(self, monkeypatch, hf: Path, *, q8: str = "whole"):
        from mynah import models

        self.hf, self.q8 = hf, q8
        self.calls: list[str] = []
        monkeypatch.setattr(models, "download_from_mirror", self.mirror)
        monkeypatch.setattr(models, "download", self.hub)

    def mirror(self, spec, base, hf, **_kw):
        self.calls.append(spec.hf_repo)
        if spec.hf_repo == Q8_REPO:
            if self.q8 == "fail":
                raise MirrorError("'qwen3-asr-1.7b' ('qwen3-asr-1.7b-8bit') not found in mirror manifest")
            marker = COMPLETE_MARKER if self.q8 == "whole" else DOWNLOADING_MARKER
            return str(_cache(hf, Q8_REPO, Q8_BYTES, marker=marker))
        return str(_cache(hf, spec.hf_repo, FP16_BYTES))

    def hub(self, spec, hf, token=None):
        self.calls.append("hf:" + spec.hf_repo)
        return str(_cache(hf, spec.hf_repo, FP16_BYTES))


def _download(**kw) -> int:
    from mynah import cli

    return cli.cmd_models(types.SimpleNamespace(
        models_cmd="download", id="qwen3-asr-1.7b", role=None, all=False,
        no_fallback=kw.get("no_fallback", False), legacy_build=kw.get("legacy_build", False)))


def _download_log(hf: Path) -> str:
    p = hf.parent / "home" / "logs" / "models-download.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _report_row() -> dict:
    from mynah import appapi

    return next(m for m in appapi.models_report()["models"] if m["id"] == "qwen3-asr-1.7b")


# ----------------------------------------------- the 8-bit build arrived whole
def test_whole_8bit_download_deletes_the_fp16_cache_and_its_tarball(home, monkeypatch, capsys):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    tarball = _staging(home, FP16_REPO, 1_000_000)
    assert _report_row()["upgrade_available"] is True
    Mirror(monkeypatch, home)

    assert _download() == 0
    assert not fp16.exists() and not tarball.exists()
    out = capsys.readouterr().out
    assert "deleted the earlier build" in out and "next start" in out
    freed = re.search(r"deleted earlier build of qwen3-asr-1\.7b: .* freed (\d+) bytes",
                      _download_log(home))
    assert freed, "the freed bytes are logged"
    # the weights and the tarball, plus the few bytes of refs/main
    assert FP16_BYTES + 1_000_000 <= int(freed.group(1)) < FP16_BYTES + 1_001_024

    st = status(ACC, home)
    assert st.present and st.serving_repo == Q8_REPO and st.legacy_on_disk_bytes == 0
    row = _report_row()
    assert row["present"] is True
    assert row["upgrade_available"] is False
    assert row["legacy_on_disk_bytes"] == 0


def test_a_fresh_install_has_nothing_to_delete(home, monkeypatch, capsys):
    Mirror(monkeypatch, home)
    assert _download() == 0
    assert "deleted the earlier build" not in capsys.readouterr().out
    assert status(ACC, home).serving_repo == Q8_REPO


def test_a_lone_fp16_tarball_goes_too(home, monkeypatch):
    # A fallback that was cancelled long ago left only its staging tarball.
    tarball = _staging(home, FP16_REPO, 3_000_000)
    Mirror(monkeypatch, home)
    assert _download() == 0
    assert not tarball.exists()
    assert _report_row()["legacy_on_disk_bytes"] == 0


# ----------------------------------------------- never delete the fp16 build
def test_unfinished_8bit_keeps_the_fp16_build(home, monkeypatch, capsys):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    Mirror(monkeypatch, home, q8="unfinished")
    assert _download() == 0
    assert fp16.exists(), "the 8-bit build is not whole: the fp16 build keeps serving"
    assert status(ACC, home).serving_repo == FP16_REPO
    assert "deleted the earlier build" not in capsys.readouterr().out


def test_8bit_too_small_on_disk_keeps_the_fp16_build(home, monkeypatch):
    # Marked complete, but most of the weights are gone: not whole.
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    from mynah import models

    def shrunk(spec, base, hf, **_kw):
        return str(_cache(hf, spec.hf_repo, 1_000_000))

    monkeypatch.setattr(models, "download_from_mirror", shrunk)
    assert _download() == 0
    assert fp16.exists()


def test_fallback_to_fp16_never_deletes_it(home, monkeypatch):
    # Mynah's build cannot be had: fp16 is fetched and IS the model.
    m = Mirror(monkeypatch, home, q8="fail")
    assert _download() == 0
    assert m.calls == [Q8_REPO, FP16_REPO]
    fp16 = _repo_cache_dir(home, FP16_REPO)
    assert fp16.exists()
    assert status(ACC, home).serving_repo == FP16_REPO


def test_fallback_that_keeps_the_fp16_already_here_never_deletes_it(home, monkeypatch):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    Mirror(monkeypatch, home, q8="fail")
    assert _download() == 0
    assert fp16.exists()


def test_legacy_build_download_never_deletes_the_fp16(home, monkeypatch):
    m = Mirror(monkeypatch, home)
    assert _download(legacy_build=True) == 0
    assert Q8_REPO not in m.calls
    assert _repo_cache_dir(home, FP16_REPO).exists()


def test_a_failed_cleanup_still_reports_the_download_done(home, monkeypatch, capsys):
    from mynah import models

    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    Mirror(monkeypatch, home)

    def boom(spec, hf):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(models, "remove_legacy", boom)
    assert _download() == 0, "the download succeeded; a leftover only costs disk"
    assert fp16.exists()
    assert "could not delete the earlier build" in capsys.readouterr().err
    assert status(ACC, home).serving_repo == Q8_REPO


def test_other_models_are_untouched(home, monkeypatch):
    from mynah import cli, models

    called = []
    monkeypatch.setattr(models, "remove_legacy", lambda *a: called.append(a))
    monkeypatch.setattr(models, "download", lambda spec, hf, token=None: "x")
    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "official")
    rc = cli.cmd_models(types.SimpleNamespace(
        models_cmd="download", id="qwen3-asr-0.6b", role=None, all=False,
        no_fallback=False, legacy_build=False))
    assert rc == 0 and called == []


# ------------------------------------- the 8-bit build already whole (round 2)
def _whole_q8(hf: Path, *, proven: bool = True) -> Path:
    """The 8-bit build whole on disk; `proven`: it passed its smoke test on
    this Mac (TASK-210 F1), as every working one has."""
    cdir = _cache(hf, Q8_REPO, Q8_BYTES)
    if proven:
        mark_proven(ACC, hf)
    return cdir


def test_failed_redownload_of_a_whole_8bit_fetches_no_fp16(home, monkeypatch, capsys):
    # "Download again" (or `models download` of every needed model) with the
    # mirror down: the 8-bit build works, so the fp16 build is not fetched.
    q8 = _whole_q8(home)
    m = Mirror(monkeypatch, home, q8="fail")
    assert _download() == 0
    assert m.calls == [Q8_REPO], "nothing but the 8-bit attempt"
    assert not _repo_cache_dir(home, FP16_REPO).exists()
    assert q8.exists() and status(ACC, home).serving_repo == Q8_REPO
    assert "keeping Mynah's build already on this Mac" in capsys.readouterr().err
    assert _report_row()["legacy_on_disk_bytes"] == 0


def test_failed_redownload_of_a_whole_8bit_finishes_the_fp16_cleanup(home, monkeypatch):
    _whole_q8(home)
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    from mynah import cli
    # Skip the start-of-run sweep, so the fallback branch itself is tested.
    monkeypatch.setattr(cli, "_sweep_earlier_builds", lambda hf, log: 0)
    m = Mirror(monkeypatch, home, q8="fail")
    assert _download() == 0
    assert m.calls == [Q8_REPO]
    assert not fp16.exists()
    assert status(ACC, home).serving_repo == Q8_REPO


def test_legacy_build_with_a_whole_8bit_fetches_nothing(home, monkeypatch):
    # The app's HuggingFace offer accepted while the 8-bit build is whole.
    _whole_q8(home)
    m = Mirror(monkeypatch, home)
    assert _download(legacy_build=True) == 0
    assert m.calls == []
    assert not _repo_cache_dir(home, FP16_REPO).exists()
    assert status(ACC, home).serving_repo == Q8_REPO


def test_legacy_build_with_a_whole_8bit_drops_a_leftover_fp16(home, monkeypatch):
    _whole_q8(home)
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    from mynah import cli
    monkeypatch.setattr(cli, "_sweep_earlier_builds", lambda hf, log: 0)
    m = Mirror(monkeypatch, home)
    assert _download(legacy_build=True) == 0
    assert m.calls == [] and not fp16.exists()


def test_legacy_build_still_fetches_fp16_when_the_8bit_is_unfinished(home, monkeypatch):
    _cache(home, Q8_REPO, Q8_BYTES, marker=DOWNLOADING_MARKER)
    m = Mirror(monkeypatch, home)
    assert _download(legacy_build=True) == 0
    assert m.calls == [FP16_REPO]
    assert status(ACC, home).serving_repo == FP16_REPO


def _download_other(monkeypatch) -> int:
    from mynah import cli, models

    monkeypatch.setattr(models, "download", lambda spec, hf, token=None: "x")
    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "official")
    return cli.cmd_models(types.SimpleNamespace(
        models_cmd="download", id="qwen3-asr-0.6b", role=None, all=False,
        no_fallback=False, legacy_build=False))


def test_an_interrupted_cleanup_is_finished_by_the_next_download_of_anything(
        home, monkeypatch, capsys):
    # The 8-bit build landed, then Cancel / a crash / a failed delete left the
    # fp16 build behind; the model reads as up to date, so nothing would
    # download Accurate again. The next `models download` of any model sweeps.
    _whole_q8(home)
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    tarball = _staging(home, FP16_REPO, 1_000_000)
    assert _report_row()["upgrade_available"] is False
    assert _report_row()["legacy_on_disk_bytes"] > FP16_BYTES
    assert _download_other(monkeypatch) == 0
    assert not fp16.exists() and not tarball.exists()
    assert "deleted the earlier build" in capsys.readouterr().out
    assert re.search(r"deleted earlier build of qwen3-asr-1\.7b: .* freed \d+ bytes",
                     _download_log(home))
    assert _report_row()["legacy_on_disk_bytes"] == 0


def test_the_sweep_never_touches_a_working_fp16(home, monkeypatch):
    # fp16 serving, the 8-bit build half done: the sweep keeps both.
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    q8 = _cache(home, Q8_REPO, Q8_BYTES // 3, marker=DOWNLOADING_MARKER)
    assert _download_other(monkeypatch) == 0
    assert fp16.exists() and q8.exists()
    assert status(ACC, home).serving_repo == FP16_REPO


def test_the_sweep_survives_a_failed_delete(home, monkeypatch, capsys):
    from mynah import models

    _whole_q8(home)
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)

    def boom(spec, hf):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(models, "remove_legacy", boom)
    assert _download_other(monkeypatch) == 0
    assert fp16.exists()
    assert "could not delete the earlier build" in capsys.readouterr().err


# ----------------------------------------------- remove_legacy / remove_partial
def test_remove_legacy_needs_a_whole_current_build(home):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    _cache(home, Q8_REPO, Q8_BYTES, marker=DOWNLOADING_MARKER)
    assert remove_legacy(ACC, home).removed is False
    assert fp16.exists()


def test_remove_partial_drops_only_the_half_done_8bit(home):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    q8 = _cache(home, Q8_REPO, 900_000_000, marker=DOWNLOADING_MARKER)
    q8_tar = _staging(home, Q8_REPO, 50_000_000)
    assert status(ACC, home).on_disk_bytes >= 900_000_000

    res = remove_partial(ACC, home)
    assert res.removed and 950_000_000 <= res.freed_bytes < 950_001_024
    assert not q8.exists() and not q8_tar.exists()
    assert fp16.exists()
    st = status(ACC, home)
    assert st.present and st.serving_repo == FP16_REPO and st.on_disk_bytes == 0
    assert st.legacy_on_disk_bytes >= FP16_BYTES


def test_partial_bytes_counts_the_tarball_and_the_extracted_files(home):
    # Cancelled during in-place extraction: the whole tarball and part of the
    # extracted cache are both on disk. on_disk_bytes (progress) takes the
    # larger; partial_bytes is what Delete frees, both together.
    _cache(home, FP16_REPO, FP16_BYTES)
    _cache(home, Q8_REPO, 700_000_000, marker=DOWNLOADING_MARKER)
    _staging(home, Q8_REPO, 2_000_000_000)
    st = status(ACC, home)
    assert 2_000_000_000 <= st.on_disk_bytes < 2_000_001_024
    assert 2_700_000_000 <= st.partial_bytes < 2_700_001_024
    row = _report_row()
    assert row["upgrade_available"] is True and row["partial_bytes"] == st.partial_bytes
    assert remove_partial(ACC, home).freed_bytes == st.partial_bytes


def test_partial_bytes_is_zero_unless_an_upgrade_is_pending(home):
    _whole_q8(home)
    _staging(home, Q8_REPO, 1_000_000)  # a leftover beside whole weights
    assert status(ACC, home).partial_bytes == 0
    assert _report_row()["partial_bytes"] == 0


def test_remove_partial_never_touches_whole_weights(home):
    q8 = _cache(home, Q8_REPO, Q8_BYTES)
    res = remove_partial(ACC, home)
    assert res.removed is False and res.freed_bytes == 0
    assert q8.exists()


# ----------------------------------------------- `models remove --partial`
def _remove(capsys, **kw):
    from mynah import cli

    capsys.readouterr()
    rc = cli.cmd_models(Namespace(models_cmd="remove", id="qwen3-asr-1.7b", json=True,
                                  force=False, **kw))
    return rc, json.loads(capsys.readouterr().out)


def test_cli_partial_remove_skips_the_in_use_refusal_and_keeps_fp16(home, capsys):
    from mynah import cli

    config_mod.init()
    cli.cmd_instance(Namespace(role="meeting", enable=True))  # Accurate required
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    q8 = _cache(home, Q8_REPO, 700_000_000, marker=DOWNLOADING_MARKER)
    assert _report_row()["required"] is True

    rc, out = _remove(capsys)
    assert rc == 3 and out["error"] == "required", "a whole delete is still refused"
    assert q8.exists() and fp16.exists()

    rc, out = _remove(capsys, partial=True)
    assert rc == 0 and out["removed"] == "qwen3-asr-1.7b" and out["partial"] is True
    assert out["freed_bytes"] >= 700_000_000
    assert not q8.exists() and fp16.exists()
    row = _report_row()
    assert row["present"] is True and row["upgrade_available"] is True
    assert row["on_disk_bytes"] == 0


def test_cli_partial_remove_of_whole_weights_is_a_no_op(home, capsys):
    q8 = _cache(home, Q8_REPO, Q8_BYTES)
    rc, out = _remove(capsys, partial=True)
    assert rc == 0 and out["removed"] is None and out["note"] == "no unfinished download"
    assert q8.exists()


def test_partial_flag_parses():
    from mynah import cli

    ns = cli.build_parser().parse_args(["models", "remove", "qwen3-asr-1.7b", "--partial",
                                        "--json"])
    assert ns.partial and ns.json
