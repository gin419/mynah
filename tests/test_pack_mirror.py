"""scripts/pack_mirror.py never drops a key backends ask the mirror for
(TASK-210 M2): a model's legacy build is packed under its old key, a base
manifest's entries are kept (and a published legacy tarball is not re-made),
and without a base the script refuses a manifest that leaves a served key out.
Small test-size models in a tmp HF cache; no network.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest

from mynah.models import registry
from mynah.models.download import COMPLETE_MARKER, _repo_cache_dir
from mynah.models.registry import LegacyRepo

ROOT = Path(__file__).resolve().parent.parent
REAL = registry.get("qwen3-asr-1.7b")
ACC = replace(REAL, approx_bytes=1_200_000,
              legacy_repos=(LegacyRepo(REAL.legacy_repos[0].hf_repo, 1_300_000),))
FAST = replace(registry.get("qwen3-asr-0.6b"), approx_bytes=1_100_000)


@pytest.fixture
def pm(monkeypatch):
    spec = importlib.util.spec_from_file_location("pack_mirror_under_test",
                                                  ROOT / "scripts" / "pack_mirror.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.registry, "all_models", lambda: [FAST, ACC])
    monkeypatch.setattr(mod.notices, "write_bundle", lambda out: [])
    return mod


def _cache(hf: Path, repo: str, size: int) -> None:
    cdir = _repo_cache_dir(hf, repo)
    blob = cdir / "blobs" / hashlib.sha256(repo.encode()).hexdigest()
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"\0" * size)
    snap = cdir / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").symlink_to(Path("..", "..", "blobs", blob.name))
    (cdir / "refs").mkdir()
    (cdir / "refs" / "main").write_text("rev1")
    (cdir / COMPLETE_MARKER).write_text("")


def test_served_keys_include_the_legacy_key(pm):
    assert pm.served_keys() == ["qwen3-asr-0.6b", "qwen3-asr-1.7b-8bit", "qwen3-asr-1.7b"]


def test_full_pack_ships_the_8bit_and_the_fp16_under_its_old_key(pm, tmp_path):
    hf, out = tmp_path / "hf", tmp_path / "out"
    _cache(hf, FAST.hf_repo, 1_100_000)
    _cache(hf, ACC.hf_repo, 1_200_000)
    _cache(hf, ACC.legacy_repos[0].hf_repo, 1_300_000)
    assert pm.main(["--out", str(out), "--hf-home", str(hf)]) == 0
    models = json.loads((out / "manifest.json").read_text())["models"]
    assert set(models) == {"qwen3-asr-0.6b", "qwen3-asr-1.7b-8bit", "qwen3-asr-1.7b"}
    assert models["qwen3-asr-1.7b"]["hf_repo"] == "Qwen/Qwen3-ASR-1.7B"
    assert models["qwen3-asr-1.7b"]["file"] == "qwen3-asr-1.7b.tar.gz"
    assert "modification" not in models["qwen3-asr-1.7b"]
    assert models["qwen3-asr-1.7b-8bit"]["hf_repo"] == ACC.hf_repo
    assert models["qwen3-asr-1.7b-8bit"]["source_repo"] == "Qwen/Qwen3-ASR-1.7B"
    for e in models.values():
        assert (out / e["file"]).stat().st_size == e["bytes"]


def test_without_a_base_a_manifest_missing_a_served_key_is_refused(pm, tmp_path, capsys):
    hf, out = tmp_path / "hf", tmp_path / "out"
    _cache(hf, ACC.hf_repo, 1_200_000)  # only the 8-bit build is here
    assert pm.main(["--out", str(out), "--hf-home", str(hf), "--ids", "qwen3-asr-1.7b"]) == 1
    assert not (out / "manifest.json").exists()
    err = capsys.readouterr().err
    assert "qwen3-asr-1.7b," in err or "qwen3-asr-1.7b " in err or "qwen3-asr-1.7b\n" in err
    assert "--manifest-base" in err
    # ...unless that is what the mirror is meant to hold.
    assert pm.main(["--out", str(out), "--hf-home", str(hf), "--ids", "qwen3-asr-1.7b",
                    "--partial"]) == 0
    assert set(json.loads((out / "manifest.json").read_text())["models"]) == {
        "qwen3-asr-1.7b-8bit"}


def test_base_manifest_keeps_published_keys_and_their_tarballs(pm, tmp_path):
    hf, out = tmp_path / "hf", tmp_path / "out"
    _cache(hf, ACC.hf_repo, 1_200_000)
    _cache(hf, ACC.legacy_repos[0].hf_repo, 1_300_000)  # cached, but already published
    published = {"models": {
        "qwen3-asr-1.7b": {"file": "qwen3-asr-1.7b.tar.gz", "sha256": "e138", "bytes": 3733947810},
        "qwen3-asr-0.6b": {"file": "qwen3-asr-0.6b.tar.gz", "sha256": "8ca7", "bytes": 1492818446},
        "fireredasr2-aed": {"file": "fireredasr2-aed.tar.gz", "sha256": "5f57", "bytes": 1},
    }}
    base = tmp_path / "live.json"
    base.write_text(json.dumps(published))
    assert pm.main(["--out", str(out), "--hf-home", str(hf), "--ids", "qwen3-asr-1.7b",
                    "--manifest-base", str(base)]) == 0
    models = json.loads((out / "manifest.json").read_text())["models"]
    assert set(models) == set(published["models"]) | {"qwen3-asr-1.7b-8bit"}
    for k, v in published["models"].items():
        assert models[k] == v, f"{k} must stay exactly as published"
    assert not (out / "qwen3-asr-1.7b.tar.gz").exists(), "published fp16 tarball not re-made"
    assert (out / "qwen3-asr-1.7b-8bit.tar.gz").exists()


def test_base_manifest_from_a_url(pm, tmp_path, monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"models": {"x": {"file": "x.tar.gz"}}}'

    def fake_urlopen(req, timeout=0):
        seen["url"] = req.full_url
        return Resp()

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert pm._load_base("https://mirror.test/manifest.json") == {
        "models": {"x": {"file": "x.tar.gz"}}}
    assert seen["url"] == "https://mirror.test/manifest.json"
