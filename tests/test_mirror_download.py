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

from mynah.models import (MirrorError, ModelSpec, cleanup_staging,
                          download_from_mirror, resolve_source, status)
from mynah.models.download import _staging_path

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


# --------------------------------------------------------------------------- #
# Resume / retry: a controllable server that supports Range and can truncate a
# response (simulate a mid-stream drop / early close), per request.
# --------------------------------------------------------------------------- #

def _serve_resumable(directory: Path, caps: list, *, ignore_range: bool = False,
                     overstate: bool = False):
    """Serve `directory` with Range support. `caps` is consumed one entry per
    NON-manifest request: an int truncates that response's body to N bytes,
    None serves it whole. `ignore_range=True` always answers 200 with the whole
    body from offset 0 (a Range-blind CDN). `overstate=True` makes a capped
    response advertise the FULL Content-Length but write only the capped bytes
    (a clean half-close → the client raises http.client.IncompleteRead). A Range
    request whose start is at/past EOF gets a 416."""
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            fpath = directory / self.path.lstrip("/")
            data = fpath.read_bytes()
            total = len(data)
            is_manifest = self.path.endswith("manifest.json")
            rng = self.headers.get("Range")
            start, use_206 = 0, False
            if rng and rng.startswith("bytes=") and not ignore_range:
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                if start >= total:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                use_206 = True
            full_body = data[start:]
            body = full_body
            if not is_manifest and caps:
                cap = caps.pop(0)
                if cap is not None:
                    body = full_body[:cap]
            self.send_response(206 if use_206 else 200)
            if use_206:
                self.send_header("Content-Range", f"bytes {start}-{total - 1}/{total}")
            self.send_header("Accept-Ranges", "bytes")
            # overstate: claim the full length but send the truncated body → the
            # client reads short of Content-Length → IncompleteRead.
            self.send_header("Content-Length", str(len(full_body) if overstate else len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _mirror_with_bytes(tmp_path):
    """Build a mirror dir whose manifest carries sha256 AND bytes (bytes is what
    lets the resume path detect a short read)."""
    src_hub = tmp_path / "src" / "hub"
    src_hub.mkdir(parents=True)
    src_cache = _fake_model_cache(src_hub, SPEC)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    tarball = mirror / "m.tar.gz"
    _pack(src_cache, tarball)
    raw = tarball.read_bytes()
    (mirror / "manifest.json").write_text(json.dumps(
        {"models": {SPEC.id: {"file": "m.tar.gz",
                              "sha256": hashlib.sha256(raw).hexdigest(),
                              "bytes": len(raw)}}}))
    return mirror, len(raw)


def test_mirror_resumes_after_early_close(tmp_path):
    mirror, size = _mirror_with_bytes(tmp_path)
    # First tarball response truncated to half → short read → resume the rest.
    httpd, base = _serve_resumable(mirror, caps=[size // 2])
    try:
        dest_hf = tmp_path / "dest"
        (dest_hf / "hub").mkdir(parents=True)
        path = download_from_mirror(SPEC, base, dest_hf, base_delay=0)
        assert Path(path).exists()
        assert status(SPEC, dest_hf).present
        # Staging file cleaned up on success.
        assert not _staging_path(dest_hf, SPEC).exists()
    finally:
        httpd.shutdown()


def test_mirror_restarts_when_range_ignored(tmp_path):
    mirror, size = _mirror_with_bytes(tmp_path)
    # Server ignores Range (Cloudflare-style 200+whole-body) and truncates the
    # first response — the client must restart clean, not append after partials.
    httpd, base = _serve_resumable(mirror, caps=[size // 2], ignore_range=True)
    try:
        dest_hf = tmp_path / "dest"
        (dest_hf / "hub").mkdir(parents=True)
        path = download_from_mirror(SPEC, base, dest_hf, base_delay=0)
        assert Path(path).exists()
        assert status(SPEC, dest_hf).present
    finally:
        httpd.shutdown()


def test_mirror_retry_exhaustion_keeps_partial(tmp_path):
    mirror, size = _mirror_with_bytes(tmp_path)
    # Every response truncated to 10 bytes → never completes → MirrorError after
    # max_retries, with the partial staging file KEPT for a later resume.
    httpd, base = _serve_resumable(mirror, caps=[10] * 10)
    try:
        dest_hf = tmp_path / "dest"
        (dest_hf / "hub").mkdir(parents=True)
        with pytest.raises(MirrorError):
            download_from_mirror(SPEC, base, dest_hf, max_retries=3, base_delay=0)
        staging = _staging_path(dest_hf, SPEC)
        assert staging.exists()
        assert 0 < staging.stat().st_size < size
        # The extracted cache dir must NOT exist (nothing masquerades as present).
        assert not status(SPEC, dest_hf).present
    finally:
        httpd.shutdown()


def test_status_counts_staging_for_progress(tmp_path):
    dest_hf = tmp_path / "dest"
    staging = _staging_path(dest_hf, SPEC)
    staging.parent.mkdir(parents=True)
    staging.write_bytes(b"x" * (SPEC.approx_bytes // 2))
    st = status(SPEC, dest_hf)
    # On-disk bytes reflect the in-progress staging file (so the app's progress
    # bar moves) but the model is NOT present until it's extracted.
    assert st.on_disk_bytes == SPEC.approx_bytes // 2
    assert not st.present


def test_mirror_resumes_after_incomplete_read(tmp_path):
    mirror, size = _mirror_with_bytes(tmp_path)
    # First response claims the full length but half-closes → the client raises
    # http.client.IncompleteRead (NOT OSError/URLError). Must still resume.
    httpd, base = _serve_resumable(mirror, caps=[size // 2], overstate=True)
    try:
        dest_hf = tmp_path / "dest"
        (dest_hf / "hub").mkdir(parents=True)
        path = download_from_mirror(SPEC, base, dest_hf, base_delay=0)
        assert Path(path).exists()
        assert status(SPEC, dest_hf).present
    finally:
        httpd.shutdown()


def test_mirror_416_on_complete_staging_succeeds(tmp_path):
    # Manifest WITHOUT "bytes" + a pre-existing COMPLETE staging tarball: the
    # resume request lands past EOF → 416, which must be read as "complete" and
    # proceed to verify+extract, NOT loop until retry-exhaustion.
    src_hub = tmp_path / "src" / "hub"
    src_hub.mkdir(parents=True)
    src_cache = _fake_model_cache(src_hub, SPEC)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    tarball = mirror / "m.tar.gz"
    _pack(src_cache, tarball)
    raw = tarball.read_bytes()
    (mirror / "manifest.json").write_text(json.dumps(
        {"models": {SPEC.id: {"file": "m.tar.gz",
                              "sha256": hashlib.sha256(raw).hexdigest()}}}))  # no "bytes"

    dest_hf = tmp_path / "dest"
    (dest_hf / "hub").mkdir(parents=True)
    staging = _staging_path(dest_hf, SPEC)
    staging.write_bytes(raw)  # a complete, valid staged tarball from a prior run

    httpd, base = _serve_resumable(mirror, caps=[])
    try:
        path = download_from_mirror(SPEC, base, dest_hf, max_retries=3, base_delay=0)
        assert Path(path).exists()
        assert status(SPEC, dest_hf).present
        assert not staging.exists()
    finally:
        httpd.shutdown()


def test_mirror_redownload_present_model_survives(tmp_path):
    # Re-downloading an already-present model exercises the extract-to-temp +
    # atomic-swap branch; the model must remain present afterward.
    mirror, size = _mirror_with_bytes(tmp_path)
    httpd, base = _serve_resumable(mirror, caps=[])
    try:
        dest_hf = tmp_path / "dest"
        (dest_hf / "hub").mkdir(parents=True)
        download_from_mirror(SPEC, base, dest_hf, base_delay=0)
        assert status(SPEC, dest_hf).present
        # Second download over the present model — swap path, no data loss.
        path = download_from_mirror(SPEC, base, dest_hf, base_delay=0)
        assert status(SPEC, dest_hf).present
        assert not (dest_hf / "hub" / (Path(path).name + ".new")).exists()  # temp cleaned
    finally:
        httpd.shutdown()


def test_cleanup_staging_removes_partial(tmp_path):
    dest_hf = tmp_path / "dest"
    staging = _staging_path(dest_hf, SPEC)
    staging.parent.mkdir(parents=True)
    staging.write_bytes(b"partial")
    assert staging.exists()
    cleanup_staging(SPEC, dest_hf)
    assert not staging.exists()
    # Idempotent — a second call on an absent file is a no-op, not an error.
    cleanup_staging(SPEC, dest_hf)
