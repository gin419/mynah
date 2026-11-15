"""`present` means a complete model, also for multi-file models (TASK-172).

`models list --json`, doctor, the supervisor's start gate and the recording
aligner gate all trust `status().present`. It used to flip once snapshots/ had
a file and half the estimated bytes were down, so a multi-file model (FireRed:
736 MB of ~1.3 GB) read as installed mid-download and after a cancel.

Everything here runs in tmp dirs with sparse files: no real cache, no network.
"""
from __future__ import annotations

import hashlib
import re
import sys
import uuid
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


def _blob_id(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _hf_file(hf: Path, name: str, size: int, *, rev: str = "rev1",
             link: bool = True) -> None:
    """One file the way huggingface_hub lays it out: blobs/<sha> plus a
    relative snapshots/<rev>/<name> symlink to it, and refs/main -> <rev>."""
    cdir = _cdir(hf)
    blob = cdir / "blobs" / _blob_id(name)
    if not blob.exists():
        _sparse(blob, size)
    if link:
        snap = cdir / "snapshots" / rev
        snap.mkdir(parents=True, exist_ok=True)
        if not (snap / name).is_symlink():
            (snap / name).symlink_to(Path("..") / ".." / "blobs" / _blob_id(name))
        (cdir / "refs").mkdir(exist_ok=True)
        (cdir / "refs" / "main").write_text(rev)


def _hf_incomplete(hf: Path, name: str, size: int) -> Path:
    """A file still streaming, named the way huggingface_hub 1.23 names it:
    blobs/<sha>.<8 hex>.incomplete (unique per process), no snapshot link yet.
    HF deletes it only in a `finally:`, so a SIGTERM leaves it behind."""
    path = _cdir(hf) / "blobs" / f"{_blob_id(name)}.{uuid.uuid4().hex[:8]}.incomplete"
    _sparse(path, size)
    return path


def _orphans(hf: Path) -> list[Path]:
    return sorted((_cdir(hf) / "blobs").glob("*.incomplete"))


def _complete_cache(hf: Path) -> None:
    for name, size in ALL_FILES:
        _hf_file(hf, name, size)


@pytest.fixture
def hf(tmp_path):
    h = tmp_path / "hf"
    (h / "hub").mkdir(parents=True)
    return h


# ------------------------------------------------------------ HF downloads
def _fake_snapshot_download(monkeypatch, hf, *, files, fail=None, probe=None,
                            in_flight=None):
    """Stand-in for huggingface_hub.snapshot_download that behaves like 1.23:
    skips files whose blob is already there, streams each other one into a
    unique blobs/<sha>.<hex>.incomplete and renames it into place (calling
    `probe()` around that, as the app's byte poll would). `in_flight` is a file
    half-streamed when `fail` hits: its temp file is left behind, as a SIGTERM
    from the app's Cancel leaves it. Then raises `fail` if given."""
    import huggingface_hub

    def fake(**kwargs):
        assert kwargs["repo_id"] == SPEC.hf_repo
        for name, size in files:
            if (_cdir(hf) / "blobs" / _blob_id(name)).exists():
                _hf_file(hf, name, size)   # HF only (re)links a blob it has
                continue
            tmp = _hf_incomplete(hf, name, size)
            if probe:
                probe()
            tmp.rename(tmp.parent / _blob_id(name))
            _hf_file(hf, name, size)
            if probe:
                probe()
        if in_flight is not None:
            _hf_incomplete(hf, in_flight[0], in_flight[1] // 2)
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
    assert st.on_disk_bytes == ENCODER[1] + TOKENS[1] + len("rev1")  # + refs/main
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
    # Cancelled (SIGTERM) while the decoder streamed: its temp file is orphaned.
    _fake_snapshot_download(monkeypatch, hf, files=[ENCODER], in_flight=DECODER,
                            fail=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        download(SPEC, hf)
    assert not status(SPEC, hf).present
    orphan = _orphans(hf)
    assert len(orphan) == 1
    # The resume streams the decoder into a NEW temp name; the old one stays.
    _fake_snapshot_download(monkeypatch, hf, files=ALL_FILES)
    download(SPEC, hf)
    assert orphan[0].exists(), "HF never cleans the orphan up"
    assert status(SPEC, hf).present


def test_cancelled_refetch_of_a_complete_model_stays_present(hf, monkeypatch):
    _complete_cache(hf)
    (_cdir(hf) / COMPLETE_MARKER).write_text("")
    _fake_snapshot_download(monkeypatch, hf, files=ALL_FILES,
                            in_flight=("changed.bin", 4_000_000),
                            fail=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        download(SPEC, hf)
    assert _orphans(hf), "a live temp file for a blob that never arrived"
    assert status(SPEC, hf).present


def test_refetch_of_a_complete_model_stays_present_while_it_streams(hf, monkeypatch):
    # Upstream changed one file: HF streams just that one, next to the old copy.
    _complete_cache(hf)
    (_cdir(hf) / COMPLETE_MARKER).write_text("")
    seen = []
    _fake_snapshot_download(monkeypatch, hf, files=ALL_FILES + [("changed.bin", 10)],
                            probe=lambda: seen.append(status(SPEC, hf).present))
    download(SPEC, hf)
    assert seen and all(seen), "an installed model never blinks to missing"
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
    _hf_incomplete(hf, "extra.bin", 10)   # blobs/<sha of extra.bin> never arrived
    assert not status(SPEC, hf).present
    assert not (_cdir(hf) / COMPLETE_MARKER).exists()


def test_legacy_cache_with_an_orphaned_incomplete_is_present(hf):
    """The shape on real Macs (aligner, pyannote): a finished cache plus a dead
    temp file beside the blob it was for. Stale — the model is whole."""
    _complete_cache(hf)
    _hf_incomplete(hf, ENCODER[0], 134_000)
    assert status(SPEC, hf).present
    assert (_cdir(hf) / COMPLETE_MARKER).exists(), "marker backfilled"


def test_orphan_detection_matches_real_huggingface_hub(hf, monkeypatch):
    """Drive huggingface_hub's own temp-file-and-move step, so the naming the
    status check relies on is the installed library's, not this file's guess."""
    from huggingface_hub import file_download as fd

    blobs = _cdir(hf) / "blobs"
    blobs.mkdir(parents=True)
    sha = _blob_id("weights.bin")
    tmp_names, live_during = [], []

    def http_get(url, temp_file, **kw):
        tmp_names.append(Path(temp_file.name).name)
        live_during.append(dl._has_live_incomplete_blobs(_cdir(hf)))
        temp_file.write(b"x" * 10)

    monkeypatch.setattr(fd, "http_get", http_get)
    fd._download_to_tmp_and_move(
        incomplete_path=blobs / f"{sha}.incomplete", destination_path=blobs / sha,
        url_to_download="https://hf.test/x", headers={}, expected_size=None,
        filename="weights.bin", force_download=False, etag=sha, xet_file_data=None)
    assert live_during == [True], "a file still streaming counts as unfinished"
    assert re.fullmatch(re.escape(sha) + r"\.[0-9a-f]{8}\.incomplete", tmp_names[0])
    # What a SIGTERM mid-stream would have left behind, now beside the blob:
    (blobs / tmp_names[0]).write_bytes(b"x")
    assert not dl._has_live_incomplete_blobs(_cdir(hf))
    (blobs / sha).unlink()
    assert dl._has_live_incomplete_blobs(_cdir(hf))


def test_legacy_cache_with_a_dangling_snapshot_link_is_not_present(hf):
    _complete_cache(hf)
    snap = _cdir(hf) / "snapshots" / "rev1"
    (snap / "missing.bin").symlink_to(Path("..") / ".." / "blobs" / "gone")
    assert not status(SPEC, hf).present


def test_marker_outranks_a_live_incomplete_blob(hf):
    # Marker + live temp file = a re-fetch of a whole model (download() only
    # clears the marker when it starts from an incomplete cache).
    _complete_cache(hf)
    (_cdir(hf) / COMPLETE_MARKER).write_text("")
    _hf_incomplete(hf, "extra.bin", 10)
    assert status(SPEC, hf).present


def test_only_the_refs_main_snapshot_is_checked(hf):
    """An LM Studio import can leave an extra snapshot of absolute links into
    ~/.lmstudio; once those dangle, the refs/main snapshot is still whole."""
    _complete_cache(hf)
    extra = _cdir(hf) / "snapshots" / ("0" * 39 + "1")
    extra.mkdir()
    (extra / "model.safetensors").symlink_to("/nonexistent/.lmstudio/model.safetensors")
    assert status(SPEC, hf).present
    # …but a dangling link in the refs/main snapshot itself is not whole.
    (_cdir(hf) / "refs" / "main").write_text(extra.name)
    assert not status(SPEC, hf).present


def test_without_refs_main_every_snapshot_is_checked(hf):
    _complete_cache(hf)
    (_cdir(hf) / "refs" / "main").unlink()
    assert status(SPEC, hf).present
    snap = _cdir(hf) / "snapshots" / "rev1"
    (snap / "missing.bin").symlink_to(Path("..") / ".." / "blobs" / "gone")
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
def _tarball(tmp_path: Path, *, with_markers: bool = False,
             with_orphan: bool = False) -> Path:
    """A mirror tarball packed the documented way (top dir models--…)."""
    src = tmp_path / "src"
    (src / "hub").mkdir(parents=True)
    _complete_cache(src)
    if with_orphan:
        # Like the shipped qwen3-aligner / pyannote tarballs: a dead temp file
        # beside the finished blob it was for.
        _hf_incomplete(src, ENCODER[0], 1_000)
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


@pytest.mark.parametrize("already_installed", [False, True])
def test_mirror_tarball_with_an_orphaned_incomplete_installs_present(
        hf, tmp_path, monkeypatch, already_installed):
    _fake_mirror(monkeypatch, _tarball(tmp_path, with_orphan=True))
    download_from_mirror(SPEC, "https://mirror.test", hf)
    if already_installed:
        download_from_mirror(SPEC, "https://mirror.test", hf)
    assert _orphans(hf) == [], "the dead temp file is not extracted"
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
