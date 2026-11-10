"""`present` means a complete model, also for multi-file models (TASK-172).

`models list --json`, doctor, the supervisor's start gate and the recording
aligner gate all trust `status().present`. It used to flip once snapshots/ had
a file and half the estimated bytes were down, so a multi-file model (FireRed:
736 MB of ~1.3 GB) read as installed mid-download and after a cancel.

Everything here runs in tmp dirs with sparse files: no real cache, no network.
"""
from __future__ import annotations

import hashlib
import sys
import tarfile
from pathlib import Path

import pytest

from mynah.models import ModelSpec, download, download_from_mirror, remove, status
from mynah.models.download import (COMPLETE_MARKER, DOWNLOADING_MARKER, MirrorError,
                                   _repo_cache_dir)

# The module, not the re-exported download() function of the same name.
dl = sys.modules["mynah.models.download"]

# Two weight files, like FireRed ONNX (encoder + decoder) — sized so that the
# encoder alone is past the old 0.5x floor while the decoder is still missing.
SPEC = ModelSpec(id="test-multi", engine="x", hf_repo="acme/multi-file",
                 role="test", approx_bytes=20_000_000)
ENCODER = ("encoder.int8.onnx", 13_000_000)
DECODER = ("decoder.int8.onnx", 6_500_000)
TOKENS = ("tokens.txt", 4_096)
ALL_FILES = [ENCODER, DECODER, TOKENS]


def _cdir(hf: Path) -> Path:
    return _repo_cache_dir(hf, SPEC.hf_repo)


def _sparse(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)


def _hf_file(hf: Path, name: str, size: int, *, rev: str = "rev1",
             link: bool = True) -> None:
    """One file the way huggingface_hub lays it out: blobs/<sha> plus a
    relative snapshots/<rev>/<name> symlink to it."""
    cdir = _cdir(hf)
    blob_id = hashlib.sha256(name.encode()).hexdigest()
    _sparse(cdir / "blobs" / blob_id, size)
    if link:
        snap = cdir / "snapshots" / rev
        snap.mkdir(parents=True, exist_ok=True)
        (snap / name).symlink_to(Path("..") / ".." / "blobs" / blob_id)


def _hf_incomplete(hf: Path, name: str, size: int) -> None:
    """A file still streaming: blobs/<sha>.incomplete, no snapshot link yet."""
    blob_id = hashlib.sha256(name.encode()).hexdigest()
    _sparse(_cdir(hf) / "blobs" / (blob_id + ".incomplete"), size)


def _complete_cache(hf: Path) -> None:
    for name, size in ALL_FILES:
        _hf_file(hf, name, size)


@pytest.fixture
def hf(tmp_path):
    h = tmp_path / "hf"
    (h / "hub").mkdir(parents=True)
    return h


# ------------------------------------------------------------ HF downloads
def _fake_snapshot_download(monkeypatch, hf, *, files, fail=None, probe=None):
    """Stand-in for huggingface_hub.snapshot_download: lays down `files` one at
    a time (calling `probe()` between them, as the app's byte poll would), then
    raises `fail` if given — a cancel or a dropped connection."""
    import huggingface_hub

    def fake(**kwargs):
        assert kwargs["repo_id"] == SPEC.hf_repo
        for name, size in files:
            _hf_incomplete(hf, name, size)
            if probe:
                probe()
            blob_id = hashlib.sha256(name.encode()).hexdigest()
            (_cdir(hf) / "blobs" / (blob_id + ".incomplete")).unlink()
            _hf_file(hf, name, size)
            if probe:
                probe()
        if fail is not None:
            raise fail
        return str(_cdir(hf) / "snapshots" / "rev1")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)


def test_in_progress_download_is_not_present(hf, monkeypatch):
    seen = []
    _fake_snapshot_download(monkeypatch, hf, files=ALL_FILES,
                            probe=lambda: seen.append(status(SPEC, hf)))
    download(SPEC, hf)
    assert seen, "the probe ran during the download"
    assert not any(st.present for st in seen), \
        "no point of a running download may read as present"
    # …even the last probe before snapshot_download returned, when every byte
    # was already on disk: only the end of the download makes it complete.
    assert seen[-1].on_disk_bytes >= SPEC.approx_bytes * 0.9
    assert status(SPEC, hf).present, "and once it has returned, it is"


def test_cancelled_download_is_not_present_and_reports_its_bytes(hf, monkeypatch):
    # Encoder + tokens down (well past the old 0.5x floor), decoder never came.
    _fake_snapshot_download(monkeypatch, hf, files=[ENCODER, TOKENS],
                            fail=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        download(SPEC, hf)
    st = status(SPEC, hf)
    assert st.present is False
    assert st.local_path is None
    assert st.on_disk_bytes == ENCODER[1] + TOKENS[1]
    assert (_cdir(hf) / DOWNLOADING_MARKER).exists()
    assert not (_cdir(hf) / COMPLETE_MARKER).exists()


def test_cancel_with_nearly_all_bytes_down_is_still_not_present(hf, monkeypatch):
    # Only the tiny tokens file is missing: the size heuristic alone would pass
    # this, the downloading marker does not.
    _fake_snapshot_download(monkeypatch, hf, files=[ENCODER, DECODER],
                            fail=OSError("connection reset"))
    with pytest.raises(OSError):
        download(SPEC, hf)
    st = status(SPEC, hf)
    assert st.on_disk_bytes >= 0.9 * SPEC.approx_bytes
    assert st.present is False


def test_completed_download_is_present(hf, monkeypatch):
    _fake_snapshot_download(monkeypatch, hf, files=ALL_FILES)
    path = download(SPEC, hf)
    assert Path(path).is_dir()
    st = status(SPEC, hf)
    assert st.present and st.local_path == str(_cdir(hf))
    assert (_cdir(hf) / COMPLETE_MARKER).exists()
    assert not (_cdir(hf) / DOWNLOADING_MARKER).exists()


def test_resumed_download_after_a_cancel_becomes_present(hf, monkeypatch):
    _fake_snapshot_download(monkeypatch, hf, files=[ENCODER], fail=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        download(SPEC, hf)
    assert not status(SPEC, hf).present
    _fake_snapshot_download(monkeypatch, hf, files=[DECODER, TOKENS])
    download(SPEC, hf)
    assert status(SPEC, hf).present


def test_failed_refetch_of_a_complete_model_keeps_it_present(hf, monkeypatch):
    _complete_cache(hf)
    (_cdir(hf) / COMPLETE_MARKER).write_text("")
    _fake_snapshot_download(monkeypatch, hf, files=[], fail=OSError("offline"))
    with pytest.raises(OSError):
        download(SPEC, hf)
    assert status(SPEC, hf).present
    assert not (_cdir(hf) / DOWNLOADING_MARKER).exists()


# ------------------------------------------------- caches without a marker
def test_legacy_complete_cache_is_present_and_gets_the_marker(hf):
    _complete_cache(hf)
    assert not (_cdir(hf) / COMPLETE_MARKER).exists()
    assert status(SPEC, hf).present
    assert (_cdir(hf) / COMPLETE_MARKER).exists(), "marker backfilled"
    assert status(SPEC, hf).present


def test_legacy_partial_cache_is_not_present(hf):
    # The TASK-172 FireRed shape: a past-half encoder, decoder missing.
    _hf_file(hf, *ENCODER)
    _hf_file(hf, *TOKENS)
    st = status(SPEC, hf)
    assert st.on_disk_bytes > 0.5 * SPEC.approx_bytes  # the old rule said present
    assert not st.present
    assert not (_cdir(hf) / COMPLETE_MARKER).exists(), "nothing backfilled"


def test_legacy_cache_with_an_incomplete_blob_is_not_present(hf):
    _complete_cache(hf)
    _hf_incomplete(hf, "extra.bin", 10)
    assert not status(SPEC, hf).present
    assert not (_cdir(hf) / COMPLETE_MARKER).exists()


def test_legacy_cache_with_a_dangling_snapshot_link_is_not_present(hf):
    _complete_cache(hf)
    snap = _cdir(hf) / "snapshots" / "rev1"
    (snap / "missing.bin").symlink_to(Path("..") / ".." / "blobs" / "gone")
    assert not status(SPEC, hf).present


def test_marker_does_not_override_an_incomplete_blob(hf):
    _complete_cache(hf)
    (_cdir(hf) / COMPLETE_MARKER).write_text("")
    _hf_incomplete(hf, "extra.bin", 10)
    assert not status(SPEC, hf).present


def test_downloading_marker_wins_over_complete_files(hf):
    _complete_cache(hf)
    (_cdir(hf) / DOWNLOADING_MARKER).write_text("")
    assert not status(SPEC, hf).present
    assert not (_cdir(hf) / COMPLETE_MARKER).exists()


def test_nothing_on_disk_is_not_present(hf):
    st = status(SPEC, hf)
    assert not st.present and st.on_disk_bytes == 0


# ------------------------------------------------------------- the mirror
def _tarball(tmp_path: Path, *, with_markers: bool = False) -> Path:
    """A mirror tarball packed the documented way (top dir models--…)."""
    src = tmp_path / "src"
    (src / "hub").mkdir(parents=True)
    _complete_cache(src)
    if with_markers:
        # Packed from a cache Mynah had marked; the markers sort FIRST so a
        # careless extract would drop `.mynah-complete` before the weights.
        (_cdir(src) / COMPLETE_MARKER).write_text("")
    out = tmp_path / "m.tar.gz"
    with tarfile.open(out, "w:gz") as tf:
        tf.add(_cdir(src), arcname=_cdir(src).name)
    return out


def _fake_mirror(monkeypatch, tarball: Path):
    monkeypatch.setattr(dl, "_fetch_manifest", lambda base, **kw: {
        "models": {SPEC.id: {"file": "m.tar.gz",
                             "sha256": hashlib.sha256(tarball.read_bytes()).hexdigest()}}})

    def fetch(spec, url, staging, expected, **kw):
        staging.parent.mkdir(parents=True, exist_ok=True)
        staging.write_bytes(tarball.read_bytes())

    monkeypatch.setattr(dl, "_fetch_to_staging", fetch)


def _watch_extraction(monkeypatch, hf):
    """Record status() + markers at the moment each extraction finishes, i.e.
    after every member is on disk but before download_from_mirror returns."""
    seen = []
    real = tarfile.TarFile.extractall

    def extractall(self, path=None, *a, **kw):
        real(self, path, *a, **kw)
        seen.append((status(SPEC, hf).present,
                     (_cdir(hf) / COMPLETE_MARKER).exists()))

    monkeypatch.setattr(tarfile.TarFile, "extractall", extractall)
    return seen


@pytest.mark.parametrize("with_markers", [False, True])
def test_mirror_fresh_install_marks_complete_only_at_the_end(hf, tmp_path, monkeypatch,
                                                              with_markers):
    _fake_mirror(monkeypatch, _tarball(tmp_path, with_markers=with_markers))
    seen = _watch_extraction(monkeypatch, hf)
    download_from_mirror(SPEC, "https://mirror.test", hf)
    assert seen == [(False, False)], \
        "fully extracted but not yet finished: not present, no marker"
    assert (_cdir(hf) / COMPLETE_MARKER).exists()
    assert not (_cdir(hf) / DOWNLOADING_MARKER).exists()
    assert status(SPEC, hf).present


def test_mirror_redownload_marks_complete_only_after_the_swap(hf, tmp_path, monkeypatch):
    tarball = _tarball(tmp_path, with_markers=True)
    _fake_mirror(monkeypatch, tarball)
    download_from_mirror(SPEC, "https://mirror.test", hf)
    assert status(SPEC, hf).present

    renames = []
    real_rename = Path.rename

    def rename(self, target):
        # The dir being swapped in already carries the marker…
        renames.append((Path(target) == _cdir(hf), (self / COMPLETE_MARKER).exists()))
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    seen = _watch_extraction(monkeypatch, hf)
    download_from_mirror(SPEC, "https://mirror.test", hf)
    # …the temp extraction did not bring one in from the tarball; the old copy
    # was still the complete one while it ran…
    assert seen == [(True, True)]
    assert renames == [(True, True)]
    assert status(SPEC, hf).present


def test_mirror_extract_failure_leaves_no_complete_marker(hf, tmp_path, monkeypatch):
    _fake_mirror(monkeypatch, _tarball(tmp_path))

    def boom(self, *a, **kw):
        raise tarfile.ReadError("truncated")

    monkeypatch.setattr(tarfile.TarFile, "extractall", boom)
    with pytest.raises(MirrorError):
        download_from_mirror(SPEC, "https://mirror.test", hf)
    assert not status(SPEC, hf).present
    assert not (_cdir(hf) / COMPLETE_MARKER).exists()


def test_mirror_killed_mid_extraction_is_not_present(hf, tmp_path, monkeypatch):
    """A process killed part way through extracting leaves the downloading
    marker, so even the bytes that made it out never read as installed."""
    _fake_mirror(monkeypatch, _tarball(tmp_path))
    real = tarfile.TarFile.extractall

    def die_after(self, path=None, *a, **kw):
        real(self, path, *a, **kw)   # every byte is out…
        raise KeyboardInterrupt      # …then the process is stopped

    monkeypatch.setattr(tarfile.TarFile, "extractall", die_after)
    with pytest.raises(KeyboardInterrupt):
        download_from_mirror(SPEC, "https://mirror.test", hf)
    assert (_cdir(hf) / DOWNLOADING_MARKER).exists()
    assert not status(SPEC, hf).present


# ------------------------------------------------------------- remove
def test_remove_clears_the_marker(hf):
    _complete_cache(hf)
    assert status(SPEC, hf).present  # backfills the marker
    assert (_cdir(hf) / COMPLETE_MARKER).exists()
    res = remove(SPEC, hf)
    assert res.removed
    assert not (_cdir(hf) / COMPLETE_MARKER).exists()
    assert not _cdir(hf).exists()
    # A later partial download in the same place starts from no marker at all.
    _hf_file(hf, *ENCODER)
    assert not status(SPEC, hf).present


def test_remove_clears_a_cancelled_download(hf, monkeypatch):
    _fake_snapshot_download(monkeypatch, hf, files=[ENCODER], fail=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        download(SPEC, hf)
    res = remove(SPEC, hf)
    assert res.removed and res.freed_bytes >= ENCODER[1]
    assert not _cdir(hf).exists()
