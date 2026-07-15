"""Self-hosted mirror download (tarball + manifest → HF cache extraction)."""
import functools
import hashlib
import http.server
import json
import socketserver
import tarfile
import threading
from pathlib import Path

import pytest

from mynah.models import (MirrorError, ModelSpec, download_from_mirror,
                          resolve_source, status)

# A tiny synthetic spec keeps the tarball ~2 MB (fast) while still clearing
# status()'s max(1 MB, 0.5×approx) presence floor.
SPEC = ModelSpec(id="test-tiny", engine="x", hf_repo="acme/tiny-model",
                 role="test", approx_bytes=2_000_000)


def _serve(directory: Path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                                directory=str(directory))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _fake_model_cache(hf_hub: Path, spec) -> Path:
    """Create a minimal, realistic HF cache dir for `spec` (blobs + snapshot)."""
    cache = hf_hub / ("models--" + spec.hf_repo.replace("/", "--"))
    snap = cache / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    # A file big enough to clear status()'s 0.5×approx presence floor.
    payload = b"x" * (spec.approx_bytes)
    (snap / "model.safetensors").write_bytes(payload)
    (snap / "config.json").write_text("{}")
    return cache


def _pack(src_cache: Path, dest_tar: Path):
    with tarfile.open(dest_tar, "w:gz") as tf:
        tf.add(src_cache, arcname=src_cache.name)


def test_resolve_source_env_overrides_default(monkeypatch):
    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "mirror")
    monkeypatch.setenv("MYNAH_MODEL_MIRROR", "https://x.test/")
    assert resolve_source(None) == ("mirror", "https://x.test")  # trailing / stripped
    monkeypatch.delenv("MYNAH_MODEL_SOURCE")
    monkeypatch.delenv("MYNAH_MODEL_MIRROR")
    assert resolve_source(None) == ("official", "")


def test_mirror_happy_path(tmp_path):
    spec = SPEC
    # source cache (stands in for a previously-downloaded model on the packer's box)
    src_hub = tmp_path / "src" / "hub"
    src_hub.mkdir(parents=True)
    src_cache = _fake_model_cache(src_hub, spec)

    mirror = tmp_path / "mirror"
    mirror.mkdir()
    tarball = mirror / "m.tar.gz"
    _pack(src_cache, tarball)
    sha = hashlib.sha256(tarball.read_bytes()).hexdigest()
    (mirror / "manifest.json").write_text(json.dumps(
        {"models": {SPEC.id: {"file": "m.tar.gz", "sha256": sha}}}))

    httpd, base = _serve(mirror)
    try:
        dest_hf = tmp_path / "dest"
        (dest_hf / "hub").mkdir(parents=True)
        path = download_from_mirror(spec, base, dest_hf)
        assert Path(path).exists()
        assert status(spec, dest_hf).present
    finally:
        httpd.shutdown()


def test_mirror_checksum_mismatch_cleans_up(tmp_path):
    spec = SPEC
    src_hub = tmp_path / "src" / "hub"
    src_hub.mkdir(parents=True)
    src_cache = _fake_model_cache(src_hub, spec)

    mirror = tmp_path / "mirror"
    mirror.mkdir()
    _pack(src_cache, mirror / "m.tar.gz")
    (mirror / "manifest.json").write_text(json.dumps(
        {"models": {SPEC.id: {"file": "m.tar.gz", "sha256": "dead" * 16}}}))

    httpd, base = _serve(mirror)
    try:
        dest_hf = tmp_path / "dest"
        (dest_hf / "hub").mkdir(parents=True)
        with pytest.raises(MirrorError):
            download_from_mirror(spec, base, dest_hf)
        # partial extraction must be removed, not left masquerading as present
        cache = dest_hf / "hub" / ("models--" + spec.hf_repo.replace("/", "--"))
        assert not cache.exists()
    finally:
        httpd.shutdown()


def test_mirror_missing_entry_raises(tmp_path):
    spec = SPEC
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "manifest.json").write_text(json.dumps({"models": {}}))
    httpd, base = _serve(mirror)
    try:
        with pytest.raises(MirrorError):
            download_from_mirror(spec, base, tmp_path / "dest")
    finally:
        httpd.shutdown()


def test_mirror_unreachable_raises(tmp_path):
    spec = SPEC
    with pytest.raises(MirrorError):
        download_from_mirror(spec, "http://127.0.0.1:1", tmp_path / "dest")
