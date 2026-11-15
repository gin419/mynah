"""qwen3-asr-1.7b runs on Mynah's own 8-bit build (TASK-210).

The id stays; its weights move to a mirror-only, Mynah-quantized repo. An
install that only has the fp16 weights an older Mynah downloaded keeps working
on them (present, engine loads them) until the 8-bit download lands; nothing
ever asks Hugging Face for the mirror-only repo; the notices say Mynah modified
the weights. Everything runs in tmp dirs with sparse files: no network.
"""
from __future__ import annotations

import hashlib
import json
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import pytest

from mynah.models import (MirrorOnlyError, download, registry, remove, remove_legacy,
                          serving_repo, status)
from mynah.models.download import (COMPLETE_MARKER, DOWNLOADING_MARKER, MirrorError,
                                   _repo_cache_dir)
from mynah.models.registry import LegacyRepo

dl = sys.modules["mynah.models.download"]

REAL = registry.get("qwen3-asr-1.7b")
# The same shape at test size: 8 MB current weights, 20 MB legacy ones.
SPEC = replace(REAL, approx_bytes=8_000_000,
               legacy_repos=(LegacyRepo(REAL.legacy_repos[0].hf_repo, 20_000_000),))
CUR, OLD = SPEC.hf_repo, SPEC.legacy_repos[0].hf_repo


def _cache(hf: Path, repo: str, size: int, *, marker: str | None = COMPLETE_MARKER) -> Path:
    cdir = _repo_cache_dir(hf, repo)
    blob = cdir / "blobs" / hashlib.sha256(repo.encode()).hexdigest()
    blob.parent.mkdir(parents=True, exist_ok=True)
    with open(blob, "wb") as f:
        f.truncate(size)
    snap = cdir / "snapshots" / "rev1"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "model.safetensors").symlink_to(Path("..", "..", "blobs", blob.name))
    (cdir / "refs").mkdir(exist_ok=True)
    (cdir / "refs" / "main").write_text("rev1")
    if marker:
        (cdir / marker).write_text("")
    return cdir


def _about(got: int, want: int) -> bool:
    """`want` bytes of weights plus the few bytes of refs/main."""
    return want <= got < want + 1024


# ------------------------------------------------------------------ registry
def test_1_7b_is_mynahs_8bit_build_with_the_fp16_weights_as_legacy():
    assert REAL.quant == "8bit"
    assert REAL.mirror_only is True
    assert REAL.source_repo == "Qwen/Qwen3-ASR-1.7B"
    assert REAL.hf_repo != REAL.source_repo
    assert REAL.manifest_key == "qwen3-asr-1.7b-8bit" != REAL.id
    assert "Mynah" in REAL.attribution and "Qwen" in REAL.attribution
    assert "8-bit" in REAL.modification and "group size 64" in REAL.modification
    assert [lg.hf_repo for lg in REAL.legacy_repos] == ["Qwen/Qwen3-ASR-1.7B"]


def test_1_7b_estimate_is_at_least_the_real_8bit_download():
    # Measured 2026-11-15: snapshot 2,174,384,569 bytes; mirror tarball
    # 2,064,288,599 bytes. approx_bytes must never be below either.
    assert REAL.approx_bytes >= 2_174_384_569
    # ...and within the 0.9 legacy floor of the real size (status() accepts an
    # unmarked cache only above 0.9 x approx_bytes).
    assert 0.9 * REAL.approx_bytes <= 2_174_384_569


def test_config_default_mirror_is_the_template_one(tmp_path, monkeypatch):
    from mynah import config
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    config.init()
    assert config.load().models.mirror_base_url == config.DEFAULT_MIRROR_BASE_URL
    assert config.DEFAULT_MIRROR_BASE_URL == "https://dl.mynah.ginslife.uk"


# ------------------------------------------------------------------ presence
def test_legacy_only_install_is_present_and_serves_the_fp16_weights(tmp_path):
    _cache(tmp_path, OLD, 20_000_000)
    st = status(SPEC, tmp_path)
    assert st.present is True
    assert st.serving_repo == OLD
    assert st.legacy_repo == OLD, "an upgrade is available"
    assert st.on_disk_bytes == 0, "progress measures the 8-bit weights only"
    assert _about(st.legacy_on_disk_bytes, 20_000_000)
    assert serving_repo(SPEC, tmp_path) == OLD


def test_8bit_weights_win_once_whole(tmp_path):
    _cache(tmp_path, OLD, 20_000_000)
    _cache(tmp_path, CUR, 8_000_000)
    st = status(SPEC, tmp_path)
    assert (st.present, st.serving_repo, st.legacy_repo) == (True, CUR, None)
    assert _about(st.on_disk_bytes, 8_000_000)
    assert _about(st.legacy_on_disk_bytes, 20_000_000), "left-behind fp16 copy is reported"


def test_half_downloaded_8bit_does_not_hide_the_working_fp16(tmp_path):
    _cache(tmp_path, OLD, 20_000_000)
    _cache(tmp_path, CUR, 3_000_000, marker=DOWNLOADING_MARKER)
    st = status(SPEC, tmp_path)
    assert (st.present, st.serving_repo) == (True, OLD)
    assert _about(st.on_disk_bytes, 3_000_000), "the download's progress, not the legacy size"


def test_nothing_on_disk_is_missing(tmp_path):
    st = status(SPEC, tmp_path)
    assert (st.present, st.serving_repo, st.legacy_repo) == (False, None, None)
    assert serving_repo(SPEC, tmp_path) == CUR, "errors name the weights to fetch"


def test_engine_loads_mirror_only_weights_with_the_hub_offline(tmp_path):
    from mynah.supervisor.instance import engine_model_repo

    _cache(tmp_path, OLD, 20_000_000)
    assert engine_model_repo(SPEC, tmp_path) == (OLD, False)
    _cache(tmp_path, CUR, 8_000_000)
    assert engine_model_repo(SPEC, tmp_path) == (CUR, True)
    plain = registry.get("qwen3-asr-0.6b")
    assert engine_model_repo(plain, tmp_path) == (plain.hf_repo, False)


# ------------------------------------------------------------------ fetching
def test_huggingface_is_never_asked_for_the_mirror_only_repo(tmp_path, monkeypatch):
    import huggingface_hub

    def boom(**kw):
        raise AssertionError("snapshot_download must not run for a mirror-only model")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    with pytest.raises(MirrorOnlyError):
        download(SPEC, tmp_path)


def test_mirror_looks_the_8bit_tarball_up_under_its_own_key(tmp_path, monkeypatch):
    # A manifest that only knows the old key (today's mirror) must not hand
    # the fp16 tarball to the 8-bit id.
    monkeypatch.setattr(dl, "_fetch_manifest", lambda base, **kw: {
        "models": {"qwen3-asr-1.7b": {"file": "qwen3-asr-1.7b.tar.gz", "sha256": "0"}}})
    with pytest.raises(MirrorError, match="qwen3-asr-1.7b-8bit"):
        dl.download_from_mirror(SPEC, "https://mirror.invalid", tmp_path)


def test_cli_fetches_mirror_only_from_the_mirror_without_hf_fallback(
        tmp_path, monkeypatch, capsys):
    from mynah import cli, config

    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "official")
    monkeypatch.delenv("MYNAH_MODEL_MIRROR", raising=False)
    config.init()
    seen = {}

    def fake_mirror(spec, base, hf, **kw):
        seen["base"] = base
        raise MirrorError("unreachable")

    def no_hf(*a, **kw):
        raise AssertionError("no HuggingFace fallback for a mirror-only model")

    monkeypatch.setattr(cli, "download_from_mirror", fake_mirror, raising=False)
    monkeypatch.setattr(cli, "download", no_hf, raising=False)
    import mynah.models as models_pkg
    monkeypatch.setattr(models_pkg, "download_from_mirror", fake_mirror)
    monkeypatch.setattr(models_pkg, "download", no_hf)
    # The base the config template ships, even with source = official.
    cfg = config.load()
    cfg.models.mirror_base_url = ""
    monkeypatch.setattr(config, "load", lambda *a, **k: cfg)
    rc = cli.cmd_models(Namespace(models_cmd="download", id="qwen3-asr-1.7b", all=False,
                                  role=None, no_fallback=False, json=False))
    assert rc == 1
    assert seen["base"] == config.DEFAULT_MIRROR_BASE_URL


# ------------------------------------------------------------------ removing
def test_remove_deletes_the_8bit_and_the_legacy_copy(tmp_path):
    old = _cache(tmp_path, OLD, 20_000_000)
    cur = _cache(tmp_path, CUR, 8_000_000)
    res = remove(SPEC, tmp_path)
    assert res.removed and _about(res.freed_bytes, 28_000_000)
    assert not old.exists() and not cur.exists()


def test_remove_legacy_never_leaves_the_model_missing(tmp_path):
    old = _cache(tmp_path, OLD, 20_000_000)
    assert remove_legacy(SPEC, tmp_path).removed is False
    assert old.exists(), "the fp16 copy is the only usable one: kept"
    _cache(tmp_path, CUR, 8_000_000)
    res = remove_legacy(SPEC, tmp_path)
    assert res.removed and _about(res.freed_bytes, 20_000_000) and not old.exists()
    assert status(SPEC, tmp_path).serving_repo == CUR


# ------------------------------------------------------------------ notices + report
def test_notices_say_mynah_modified_the_weights():
    from mynah.models import notices

    text = notices.render_notices()
    block = text.split("qwen3-asr-1.7b  (meeting)")[1].split("-" * 74)[0]
    assert "Source:        https://huggingface.co/Qwen/Qwen3-ASR-1.7B" in block
    assert "MODIFIED BY MYNAH" in block and "8-bit" in block
    assert REAL.hf_repo in block and "Mynah's model mirror" in block
    assert "Earlier build: https://huggingface.co/Qwen/Qwen3-ASR-1.7B" in block
    assert "No modification" in block.split("Earlier build:")[1]
    # every other model is still described as unmodified
    other = text.split("qwen3-asr-0.6b  (dictation)")[1].split("-" * 74)[0]
    assert "MODIFIED BY MYNAH" not in other


def test_models_report_carries_the_additive_keys(tmp_path, monkeypatch):
    from mynah import appapi, config

    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    config.init()
    rep = appapi.models_report()
    m = next(x for x in rep["models"] if x["id"] == "qwen3-asr-1.7b")
    assert m["source_repo"] == "Qwen/Qwen3-ASR-1.7B"
    assert m["mirror_only"] is True
    assert m["upgrade_available"] in (True, False)
    assert isinstance(m["legacy_on_disk_bytes"], int)
    json.dumps(rep)
