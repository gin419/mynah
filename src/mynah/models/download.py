"""Model download + cache status via huggingface_hub.

Reuses the user's existing ~/.cache/huggingface so nothing is duplicated. Gated
repos (pyannote) get a clear, actionable message instead of a raw traceback.
"""
from __future__ import annotations

import contextlib
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

from .. import paths
from .registry import ModelSpec, get


@dataclass
class CacheStatus:
    spec: ModelSpec
    present: bool
    local_path: str | None
    # Bytes of the CURRENT weights (plus a staging tarball): what a download
    # progress bar measures. Legacy weights are counted separately below.
    on_disk_bytes: int
    # The repo an engine should load: spec.hf_repo when its weights are whole,
    # else a whole legacy repo (TASK-210), else None (nothing usable).
    serving_repo: str | None = None
    # Set when the model is present ONLY through legacy weights: an upgrade
    # (the current weights) is available to download.
    legacy_repo: str | None = None
    # Bytes held by legacy weights on disk, whether or not they are still in
    # use — what deleting them would free once the current ones are whole.
    legacy_on_disk_bytes: int = 0
    # Set only beside legacy_repo: everything the unfinished current weights
    # hold (cache dir PLUS staging tarball; on_disk_bytes counts the larger of
    # the two, for progress). What `remove --partial` frees.
    partial_bytes: int = 0


def legacy_variants(spec: ModelSpec) -> list[ModelSpec]:
    """`spec` as it was under each legacy repo, for the cache helpers below."""
    return [replace(spec, hf_repo=lg.hf_repo, approx_bytes=lg.approx_bytes,
                    quant=lg.quant, legacy_repos=(), mirror_only=False,
                    source_repo="", modification="", mirror_key="")
            for lg in spec.legacy_repos]


def _repo_cache_dir(hf_home: Path, repo_id: str) -> Path:
    # huggingface_hub layout: <hf_home>/hub/models--<org>--<name>
    return hf_home / "hub" / ("models--" + repo_id.replace("/", "--"))


def _staging_for(cache_dir: Path) -> Path:
    # The in-progress mirror tarball, staged next to (not inside) the cache dir.
    # NB string concat, not with_suffix: repo names contain dots ("0.6B") that
    # with_suffix would mistake for an extension and clobber.
    return cache_dir.parent / (cache_dir.name + ".incomplete.tar.gz")


def _staging_path(hf_home: Path, spec: ModelSpec) -> Path:
    return _staging_for(_repo_cache_dir(hf_home, spec.hf_repo))


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


# Completion bookkeeping (TASK-172). Both files live INSIDE the repo cache dir,
# so `remove()` (an rmtree of that dir) clears them with the weights.
#
#   .mynah-downloading  written before a download that starts from an incomplete
#                       cache; it stays behind if the download is cancelled,
#                       killed or fails, so that cache can never read as present.
#   .mynah-complete     written only after a download has fully finished:
#                       snapshot_download() returned, or the mirror tarball was
#                       verified, extracted and swapped in.
#
# A multi-file model used to read as present once snapshots/ had a file and half
# the estimated bytes were down — FireRed did that mid-download (736 MB of
# ~1.3 GB), so a cancelled download looked installed to every client that
# trusts `present` (doctor, supervisor start, the recording aligner gate).
COMPLETE_MARKER = ".mynah-complete"
DOWNLOADING_MARKER = ".mynah-downloading"
# Mynah's own build passed its smoke test on this Mac (TASK-210 F1; see
# mark_proven below). Never carried in by a tarball, like the other two.
PROVEN_MARKER = ".mynah-proven"
_MARKERS = frozenset({COMPLETE_MARKER, DOWNLOADING_MARKER, PROVEN_MARKER})

# A cache without either marker was written by an older Mynah or by another
# huggingface_hub client (Mynah reuses the user's own cache). It is accepted
# only when nothing about it looks unfinished and it holds at least this share
# of the estimate: every registry estimate sits at 0.95–1.09 of the real repo
# size (measured 2026-11-11), while a half-done multi-file download does not.
LEGACY_MIN_FRACTION = 0.9


def _has_live_incomplete_blobs(cdir: Path) -> bool:
    """A blobs/*.incomplete whose finished blob is NOT there: a transfer that is
    running, or that died before that file arrived.

    huggingface_hub streams each file into blobs/<sha>.incomplete (1.23+:
    blobs/<sha>.<8 hex>.incomplete, unique per process) and renames it to
    blobs/<sha> when done. It deletes its temp file only in a `finally:`, which
    a SIGTERM (how the app cancels a download) skips — so a cancelled-then-
    resumed download leaves an orphan beside the finished blob for good, and
    the shipped mirror tarballs for the aligner and pyannote carry one. An
    orphan whose blobs/<sha> exists is stale and must not hide a whole model.
    """
    blobs = cdir / "blobs"
    try:
        if not blobs.is_dir():
            return False
        for p in blobs.glob("*.incomplete"):
            if not (blobs / p.name.split(".", 1)[0]).exists():
                return True
    except OSError:
        return True
    return False


def _snapshot_is_whole(cdir: Path) -> bool:
    """The snapshot refs/main points at holds at least one file and no dangling
    symlink (a snapshot link whose blob is missing is a file that never finished
    arriving). Other snapshots are not looked at: snapshot_download only ever
    rebuilds the refs/main one, and an LM Studio import can leave an extra
    snapshot linking into ~/.lmstudio that may dangle later. Without refs/main
    (or when it names a snapshot that is not there) every snapshot is checked."""
    snaps = cdir / "snapshots"
    root = snaps
    try:
        ref = (cdir / "refs" / "main").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        ref = ""
    if ref not in ("", ".", "..") and "/" not in ref and (snaps / ref).is_dir():
        root = snaps / ref
    seen = False
    try:
        for p in root.rglob("*"):
            if p.is_symlink():
                if not p.exists():
                    return False
                seen = True
            elif p.is_file():
                seen = True
    except OSError:
        return False
    return seen


def _begin_download(cdir: Path) -> None:
    """Flag `cdir` as being downloaded: not present until _mark_complete()."""
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / COMPLETE_MARKER).unlink(missing_ok=True)
    (cdir / DOWNLOADING_MARKER).write_text("", encoding="utf-8")


def _mark_complete(cdir: Path) -> None:
    """Record that `cdir` holds a finished download. Call only once it does."""
    (cdir / COMPLETE_MARKER).write_text("", encoding="utf-8")
    (cdir / DOWNLOADING_MARKER).unlink(missing_ok=True)


# --- proof that Mynah's own build works on this Mac (TASK-210 F1) ------------
#
# A Mynah-built model (registry `mirror_only`) replaces earlier weights only
# once it has been PROVEN on this Mac: loaded the way the engine loads it, in a
# fresh process, and made to transcribe a test clip (models/smoke.py). Until
# then the earlier build keeps serving and is never deleted, so a build that
# will not load here can never leave the model with nothing to run. The proof
# is a small JSON file in the build's own cache dir naming the build it proved
# (refs/main revision plus the bytes of its blobs): a re-download replaces the
# cache dir, and with it the proof.

def build_fingerprint(spec: ModelSpec, hf_home: Path) -> str | None:
    """What identifies the weights now in `spec`'s cache dir, or None."""
    cdir = _repo_cache_dir(hf_home, spec.hf_repo)
    try:
        ref = (cdir / "refs" / "main").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not ref:
        return None
    return f"{ref}:{_dir_size(cdir / 'blobs')}"


def is_proven(spec: ModelSpec, hf_home: Path) -> bool:
    """`spec`'s current weights passed the smoke test on this Mac, and are
    still the weights that passed it."""
    import json

    cdir = _repo_cache_dir(hf_home, spec.hf_repo)
    try:
        data = json.loads((cdir / PROVEN_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    fp = build_fingerprint(spec, hf_home)
    return isinstance(data, dict) and fp is not None and data.get("build") == fp


def mark_proven(spec: ModelSpec, hf_home: Path, *, detail: dict | None = None) -> None:
    """Record that `spec`'s current weights passed the smoke test. Raises
    OSError when the record cannot be written (the build then stays unproven)."""
    import json
    import time

    cdir = _repo_cache_dir(hf_home, spec.hf_repo)
    fp = build_fingerprint(spec, hf_home)
    if fp is None:
        raise OSError(f"no refs/main in {cdir}: nothing to record a proof for")
    record = {"build": fp, "repo": spec.hf_repo, "proved_at": time.time(),
              "test": detail or {}}
    tmp = cdir / (PROVEN_MARKER + ".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, cdir / PROVEN_MARKER)


def current_whole(spec: ModelSpec, hf_home: Path) -> bool:
    """`spec`'s OWN weights (spec.hf_repo) are whole on disk, proven or not,
    whatever legacy weights stand beside them (the mirror packer and the
    download flow ask this; engines ask `status`)."""
    return _status_current(spec, hf_home).present


def _current_serves(spec: ModelSpec, hf_home: Path, cur: CacheStatus | None = None) -> bool:
    """Whether `spec`'s current weights are what the engine should load:
    whole, and (for a Mynah build with earlier weights to fall back on)
    proven on this Mac or with no whole earlier build left to serve instead."""
    cur = cur if cur is not None else _status_current(spec, hf_home)
    if not cur.present:
        return False
    if not (spec.mirror_only and spec.legacy_repos) or is_proven(spec, hf_home):
        return True
    return not any(_status_current(v, hf_home).present for v in legacy_variants(spec))


def status(spec: ModelSpec, hf_home: Path) -> CacheStatus:
    """Is `spec` usable on this Mac? The current weights when they are whole
    (and, for Mynah's own build, proven on this Mac: `_current_serves`);
    otherwise whole legacy weights (TASK-210: an install that updated its
    backend keeps working on what it has until the current weights arrive and
    pass their smoke test).

    ``on_disk_bytes`` always describes the CURRENT weights, so a download's
    progress poll is never fooled by a legacy copy beside it.
    """
    cur = _status_current(spec, hf_home)
    legacy = legacy_variants(spec)
    cur.legacy_on_disk_bytes = sum(_bytes_held(hf_home, v) for v in legacy)
    if _current_serves(spec, hf_home, cur):
        cur.serving_repo = spec.hf_repo
        return cur
    for v in legacy:
        old = _status_current(v, hf_home)
        if old.present:
            cur.present = True
            cur.local_path = old.local_path
            cur.serving_repo = cur.legacy_repo = v.hf_repo
            cur.partial_bytes = _bytes_held(hf_home, spec)
            return cur
    if cur.present:  # whole but unproven, and no earlier build after all
        cur.serving_repo = spec.hf_repo
    return cur


def _bytes_held(hf_home: Path, spec: ModelSpec) -> int:
    """Everything `spec`'s weights hold on disk: the cache dir plus a mirror
    staging tarball beside it (a half-downloaded earlier build is otherwise
    invisible, TASK-210 L1). What removing them would free."""
    held = _dir_size(_repo_cache_dir(hf_home, spec.hf_repo))
    try:
        staging = _staging_path(hf_home, spec)
        if staging.exists():
            held += staging.stat().st_size
    except OSError:
        pass
    return held


def serving_repo(spec: ModelSpec, hf_home: Path) -> str:
    """The repo id an engine should load for `spec` on this Mac: the current
    weights when whole, else whole legacy weights, else spec.hf_repo (so the
    error, if any, names the weights that are missing)."""
    return status(spec, hf_home).serving_repo or spec.hf_repo


def _status_current(spec: ModelSpec, hf_home: Path) -> CacheStatus:
    """Are `spec`'s own weights (spec.hf_repo) fully downloaded? Plus the bytes
    on disk (for progress bars).

    ``present`` is true only for a complete model:
      * the refs/main snapshot holds files and every symlink in it resolves;
      * no ``.mynah-downloading`` marker (a download is running, or was
        cancelled/failed partway); and
      * either the ``.mynah-complete`` marker (written when a download finished;
        it outranks a live blobs/*.incomplete, which then is a re-fetch of a
        whole model) or — for a cache without markers (older Mynah, or another
        HF client) — no live blobs/*.incomplete and at least
        LEGACY_MIN_FRACTION of the estimated size. A legacy cache that passes
        gets the marker backfilled (best effort; never creates dirs).
        Orphaned .incomplete files beside their finished blob never count.

    ``on_disk_bytes`` is reported whatever ``present`` says, so a cancelled
    download shows the bytes it left behind.
    """
    cdir = _repo_cache_dir(hf_home, spec.hf_repo)
    snap = cdir / "snapshots"
    cache_bytes = _dir_size(cdir)
    size = cache_bytes
    # An in-progress mirror download stages the compressed tarball beside the
    # cache dir (which doesn't exist until extraction). Count the larger of the
    # two so the app's byte-poll progress bar advances during the download and
    # a resume restarts from its true offset instead of 0. The staging file
    # never flips `present` — that hinges on the extracted snapshots/ dir.
    staging = _staging_path(hf_home, spec)
    try:
        if staging.exists():
            size = max(size, staging.stat().st_size)
    except OSError:
        pass

    complete = (cdir / COMPLETE_MARKER).exists()
    # A live .incomplete next to a finished marker is a re-fetch of a model
    # that is already whole (download() does not flag those), so the marker
    # outranks it; without the marker it means the cache is still filling.
    present = (snap.is_dir()
               and not (cdir / DOWNLOADING_MARKER).exists()
               and (complete or not _has_live_incomplete_blobs(cdir))
               and _snapshot_is_whole(cdir))
    if present:
        if complete:
            # Finished download. Keep the old floor as a guard against weights
            # deleted by hand afterwards (real sizes are >= 0.95 of estimate).
            present = cache_bytes >= max(1_000_000, int(0.5 * spec.approx_bytes))
        else:
            present = cache_bytes >= max(1_000_000,
                                         int(LEGACY_MIN_FRACTION * spec.approx_bytes))
            if present:
                try:
                    (cdir / COMPLETE_MARKER).write_text("", encoding="utf-8")
                except OSError:
                    pass  # read-only cache: still present, just not recorded
    return CacheStatus(spec=spec, present=present, local_path=str(cdir) if present else None,
                       on_disk_bytes=size, serving_repo=spec.hf_repo if present else None)


class UnsafeCachePath(RuntimeError):
    """A delete target escaped the one directory `remove` is allowed to touch."""


@dataclass
class RemoveResult:
    removed: bool          # False = nothing was on disk (idempotent no-op)
    path: str | None       # what was deleted (the cache dir, or the staging tarball)
    freed_bytes: int


def _validated_cache_dir(hf_home: Path, spec: ModelSpec) -> Path:
    """The ONE directory `remove()` may ever delete — or raise.

    The boundary is deliberately narrow: exactly `<hf_home>/hub/models--<…>`, a
    DIRECT child of the hub dir, named the way huggingface_hub names repo dirs,
    and not a symlink. Everything one level up is shared property — the user's
    other models, models we never downloaded, and `~/.cache/huggingface/token`
    (their HF login). An `rmtree` that slipped a level would take all of it, and
    "the app deleted my HuggingFace cache" is not a recoverable first impression.

    The current formula cannot escape on its own (`/` is replaced by `--`, so no
    repo id can produce a traversal), which is exactly why this is written down
    and pinned by a test: the hazard is a future edit to `_repo_cache_dir`, not
    today's registry.
    """
    hub = hf_home / "hub"
    target = _repo_cache_dir(hf_home, spec.hf_repo)
    name = target.name
    if not name.startswith("models--") or len(name) <= len("models--"):
        raise UnsafeCachePath(
            f"refusing to delete '{target}': not a huggingface_hub repo dir "
            f"(expected a 'models--…' directory under {hub})")
    if target.parent != hub:
        raise UnsafeCachePath(
            f"refusing to delete '{target}': not a direct child of {hub}")
    if target.is_symlink():
        raise UnsafeCachePath(
            f"refusing to delete '{target}': it is a symlink, and deleting "
            f"through it would destroy whatever it points at")
    return target


def remove(spec: ModelSpec, hf_home: Path) -> RemoveResult:
    """Delete ONE model's weights from the HF cache. Idempotent.

    Also drops any leftover mirror staging tarball — a cancelled download leaves
    multi-GB of `.incomplete.tar.gz` beside the cache dir, and a user reclaiming
    disk means *that* too, not just the extracted copy.

    A model that is not on disk is not an error: reports removed=False and 0
    bytes, so re-running (or racing two clients) is safe.

    Legacy weights of the same model (TASK-210) go too: deleting a model means
    every copy of it Mynah put on disk.
    """
    res = _remove_one(spec, hf_home)
    for v in legacy_variants(spec):
        old = _remove_one(v, hf_home)
        res = RemoveResult(removed=res.removed or old.removed,
                           path=res.path or old.path,
                           freed_bytes=res.freed_bytes + old.freed_bytes)
    return res


def remove_legacy(spec: ModelSpec, hf_home: Path) -> RemoveResult:
    """Delete only `spec`'s legacy weights (cache dir and any staging tarball),
    and only once its current weights are whole AND serve (for Mynah's own
    build: proven on this Mac by its smoke test, TASK-210 F1) — never leaves
    the model missing, and never trades a working earlier build for one that
    has not run here. `mynah models download` calls it after the current
    weights have arrived, verified and passed the smoke test (Gin 2026-11-15:
    the old 4.7 GB fp16 cache then goes automatically)."""
    if not spec.legacy_repos or not _current_serves(spec, hf_home):
        return RemoveResult(removed=False, path=None, freed_bytes=0)
    res = RemoveResult(removed=False, path=None, freed_bytes=0)
    for v in legacy_variants(spec):
        old = _remove_one(v, hf_home)
        res = RemoveResult(removed=res.removed or old.removed,
                           path=res.path or old.path,
                           freed_bytes=res.freed_bytes + old.freed_bytes)
    return res


def remove_partial(spec: ModelSpec, hf_home: Path) -> RemoveResult:
    """Delete only an UNFINISHED download of `spec`'s current weights (its
    cache dir and staging tarball); legacy weights are never touched.

    For a model that works through legacy weights while its upgrade is half
    downloaded (TASK-210: Accurate on the fp16 build, the 8-bit download
    cancelled), this gives back the half-done upgrade and leaves the working
    build serving. Current weights that serve (whole, and proven on this Mac
    when an earlier build stands beside them) are not a partial download:
    nothing is deleted (removed=False), so this can never take a working model
    away. Whole but unproven weights beside a working earlier build are an
    unfinished upgrade too (TASK-210 F1) and go."""
    if _current_serves(spec, hf_home):
        return RemoveResult(removed=False, path=None, freed_bytes=0)
    return _remove_one(spec, hf_home)


def remove_current(spec: ModelSpec, hf_home: Path) -> RemoveResult:
    """Delete `spec`'s current weights (cache dir and staging tarball),
    whatever state they are in; legacy weights are never touched. For a
    Mynah build that failed its smoke test on this Mac (TASK-210 F1): it must
    not stand in the way of the earlier build, which then serves (or is
    fetched)."""
    return _remove_one(spec, hf_home)


def _remove_one(spec: ModelSpec, hf_home: Path) -> RemoveResult:
    cache_dir = _validated_cache_dir(hf_home, spec)
    # Derive staging from the VALIDATED dir, so it inherits the same boundary.
    staging = _staging_for(cache_dir)

    freed = 0
    path: str | None = None
    if cache_dir.exists():
        freed += _dir_size(cache_dir)
        path = str(cache_dir)
        shutil.rmtree(cache_dir)
    if staging.exists():
        try:
            freed += staging.stat().st_size
        except OSError:
            pass
        if path is None:
            path = str(staging)
        staging.unlink(missing_ok=True)
    return RemoveResult(removed=path is not None, path=path, freed_bytes=freed)


class GatedModelError(RuntimeError):
    """Raised when a gated repo cannot be accessed — carries user guidance."""


class MirrorOnlyError(RuntimeError):
    """A mirror-only model was asked of Hugging Face, which does not have it."""


def download(spec: ModelSpec, hf_home: Path, token: str | None = None) -> str:
    """Download `spec` into the HF cache; return the local snapshot path.

    For gated repos, raise GatedModelError with instructions on 401/gated.
    """
    if spec.mirror_only:
        # Never ask HF for a name it does not hold for us: at best a 404, at
        # worst somebody else's repo of that name.
        raise MirrorOnlyError(
            f"'{spec.id}' ({spec.hf_repo}) is only on Mynah's model mirror, not "
            f"on Hugging Face. `mynah models download {spec.id}` fetches it from "
            f"the mirror, or its earlier build when the mirror cannot serve it.")
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

    kwargs: dict = {
        "repo_id": spec.hf_repo,
        "cache_dir": str(hf_home / "hub"),
    }
    if token:
        kwargs["token"] = token

    cdir = _repo_cache_dir(hf_home, spec.hf_repo)
    # A complete model being re-fetched (verify / upstream update) stays present
    # if that fetch fails; anything else is flagged so a cancel or crash part
    # way through can never read as installed. Judged on the current weights:
    # legacy ones beside them do not make this download a re-fetch.
    if not _status_current(spec, hf_home).present:
        _begin_download(cdir)
    try:
        path = snapshot_download(**kwargs)
        _mark_complete(cdir)
        return path
    except GatedRepoError as exc:
        raise _gated_error(spec) from exc
    except HfHubHTTPError as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code in (401, 403) and spec.gated:
            raise _gated_error(spec) from exc
        raise


def _gated_error(spec: ModelSpec) -> GatedModelError:
    return GatedModelError(
        f"'{spec.hf_repo}' is a gated model.\n"
        f"  1. Visit https://hf.co/{spec.hf_repo} and click 'Agree and access'.\n"
        f"  2. Ensure your HF token (~/.cache/huggingface/token) has read scope,\n"
        f"     or set [diarization].token in config.toml.\n"
        f"  (You appear logged in already, so step 1 is usually a single click.)"
    )


def resolve_token(explicit: str | None) -> str | None:
    """Prefer an explicit token; else fall back to the on-disk HF login token."""
    if explicit:
        return explicit
    tok = Path.home() / ".cache" / "huggingface" / "token"
    if tok.exists():
        val = tok.read_text(encoding="utf-8").strip()
        return val or None
    return None


class MirrorError(RuntimeError):
    """A self-hosted mirror download failed — the caller should fall back to HF."""


class MirrorManifestError(MirrorError):
    """The mirror's manifest.json could not be read at all (mirror unreachable),
    so asking the same mirror for another tarball a moment later is pointless."""


class MirrorUnlistedError(MirrorError):
    """The mirror's manifest does not list the model (e.g. a backend released
    before its tarball was uploaded). Nothing was fetched."""


# --- one download of a model at a time ----------------------------------------
#
# Two `mynah models download` runs of one model would write the same staging
# tarball (opened for append) and unpack into the same cache dir. That happens
# for real: a download keeps running after the app quits (Sparkle's relaunch
# after an update), and the next launch starts it again (TASK-210 review).
# Each run therefore holds an exclusive flock for the model for as long as it
# works on it; a second run fails at once with DownloadBusyError. The kernel
# drops the lock when the holder exits, however it exits, so a crash never
# leaves a stale lock behind. The lock file lives in Mynah's run dir, never
# under the HF cache that remove()/rmtree touch.

class DownloadBusyError(RuntimeError):
    """Another `mynah models download` of this model is running right now."""


def _download_lock_path(model_id: str) -> Path:
    return paths.run_dir() / f"download-{model_id}.lock"


@contextlib.contextmanager
def download_lock(model_id: str):
    """Hold the exclusive download lock for `model_id`, or raise
    DownloadBusyError at once if another process holds it."""
    import fcntl

    p = _download_lock_path(model_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Python fds are close-on-exec, so no child the download spawns inherits it.
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DownloadBusyError(
                f"another `mynah models download` of '{model_id}' is already running; "
                f"it carries on, try again when it has finished") from None
        try:
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
        except OSError:
            pass  # the pid is only a note for a human; the lock is what counts
        yield
    finally:
        os.close(fd)  # releases the lock


def download_running(model_id: str) -> bool:
    """Whether some process holds `model_id`'s download lock right now (the
    models report's `download_running`). Never raises: False when unsure."""
    import fcntl

    p = _download_lock_path(model_id)
    try:
        fd = os.open(p, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        os.close(fd)  # also drops the shared lock just taken
    return False


def resolve_source(cfg) -> tuple[str, str]:
    """Resolve the model download source: (source, mirror_base_url).

    Env overrides config (the app subprocess passes MYNAH_MODEL_SOURCE /
    MYNAH_MODEL_MIRROR). Defaults to ("official", "").
    """
    import os
    src = (os.environ.get("MYNAH_MODEL_SOURCE")
           or (cfg.models.source if cfg else "") or "official").strip()
    base = (os.environ.get("MYNAH_MODEL_MIRROR")
            or (cfg.models.mirror_base_url if cfg else "") or "").strip().rstrip("/")
    return src, base


def _req(url: str):
    import urllib.request
    return urllib.request.Request(url, headers={"User-Agent": "mynah-models"})


_CHUNK = 256 * 1024


def _fetch_manifest(base_url: str, *, retries: int = 3, base_delay: float = 0.5,
                    log=None) -> dict:
    import json
    import time
    import urllib.error
    import urllib.request

    manifest_url = f"{base_url}/manifest.json"
    last: Exception | None = None
    for i in range(max(1, retries)):
        try:
            with urllib.request.urlopen(_req(manifest_url), timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, ValueError, OSError) as exc:
            last = exc
            if log:
                log(f"manifest fetch attempt {i + 1}/{retries} failed: {exc}")
            if i + 1 < retries:
                time.sleep(base_delay * (i + 1))
    raise MirrorManifestError(f"cannot read mirror manifest ({manifest_url}): {last}")


def _sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _parse_content_range(header: str) -> tuple[int | None, int | None]:
    """Parse `Content-Range: bytes START-END/TOTAL` → (start, total). Either
    field is None if unparseable (`*` total, or a malformed header)."""
    try:
        _, _, rng = header.partition("bytes")
        span, _, total = rng.strip().partition("/")
        start = int(span.split("-", 1)[0])
        tot = int(total) if total.strip().isdigit() else None
        return start, tot
    except (ValueError, IndexError):
        return None, None


def _stream_once(file_url: str, staging: Path, have: int, log=None) -> int | None:
    """One transfer pass. Returns the server-advertised total size (int) when it
    can be learned from headers, else None. Appends from byte `have` via Range,
    or restarts clean if the server ignores Range (200 = whole body) or answers
    a 206 from the wrong offset. A 416 (we already hold ≥ the whole file) returns
    `have` so the caller treats the staged file as complete. Raises on any
    network/socket error so the caller can retry from the new offset."""
    import urllib.error
    import urllib.request

    req = _req(file_url)
    if have > 0:
        req.add_header("Range", f"bytes={have}-")
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            # Range Not Satisfiable — the offset is at/past EOF, i.e. the staging
            # file already holds the whole tarball. Signal completeness instead
            # of retrying forever (the manifest-without-`bytes` dead-loop).
            if log:
                log("server returned 416 (range beyond EOF) — staged file is complete")
            return have
        raise
    with resp:
        code = getattr(resp, "status", None) or resp.getcode()
        total: int | None = None
        mode = "ab"
        if have > 0 and code == 206:
            start, total = _parse_content_range(resp.headers.get("Content-Range", ""))
            if start is not None and start != have:
                # A 206 that doesn't start where we asked would mis-assemble the
                # file if appended — restart clean instead.
                if log:
                    log(f"206 Content-Range start {start} != requested {have}; restarting clean")
                mode = "wb"
        elif have > 0 and code != 206:
            # Range ignored (a proxied Cloudflare R2 custom domain does this for
            # >512 MB objects without a cache-bypass rule) — appending the full
            # body after partial bytes would corrupt the file, so restart clean.
            if log:
                log(f"server returned {code} for a Range request; restarting from 0")
            mode = "wb"
        if total is None:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                # A whole-body response (or a clean restart) advertises the full
                # size directly; a mid-file 206 already gave us total above.
                if mode == "wb" or have == 0:
                    total = int(cl)
        with staging.open(mode) as f:
            while True:
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                f.write(chunk)
    return total


def _fetch_to_staging(spec: ModelSpec, file_url: str, staging: Path,
                      expected_bytes: int, *, max_retries: int, base_delay: float,
                      log=None) -> None:
    """Download `file_url` into `staging`, resuming across transient failures.

    A partial staging file is KEPT between attempts (and across whole process
    runs) so a flaky cross-border link resumes from its true offset instead of
    restarting the multi-GB transfer from zero — the core 07-19 failure mode.
    Only exhausting `max_retries` raises MirrorError.
    """
    import http.client
    import time
    import urllib.error

    staging.parent.mkdir(parents=True, exist_ok=True)
    attempt = 0
    delay = base_delay
    while True:
        have = staging.stat().st_size if staging.exists() else 0
        if expected_bytes and have >= expected_bytes:
            return
        try:
            total = _stream_once(file_url, staging, have, log=log)
            # Manifests may omit "bytes"; learn the true size from the response
            # so the short-read check below (and thus resume) still works.
            if not expected_bytes and total:
                expected_bytes = total
            now = staging.stat().st_size if staging.exists() else 0
            if expected_bytes and now < expected_bytes:
                # Server closed the socket early (no exception) — treat as a
                # retryable short read and resume from `now`.
                raise OSError(f"short read {now}/{expected_bytes} bytes")
            return
        # IncompleteRead is http.client.HTTPException, NOT OSError/URLError: a
        # peer that sends Content-Length then half-closes (a classic CDN drop on
        # a slow origin) raises it, and without catching it here the whole
        # download would hard-fail past retry, resume, AND the HF fallback.
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            attempt += 1
            got = staging.stat().st_size if staging.exists() else 0
            if log:
                log(f"tarball attempt {attempt}/{max_retries} stopped at "
                    f"{got}/{expected_bytes or '?'} bytes: {exc}")
            if attempt >= max_retries:
                raise MirrorError(
                    f"mirror download failed for '{spec.id}' after {max_retries} "
                    f"attempts (last stopped at {got}/{expected_bytes or '?'} "
                    f"bytes): {exc}") from exc
            time.sleep(delay)
            delay = min(delay * 2, 30.0)


def cleanup_staging(spec: ModelSpec, hf_home: Path) -> None:
    """Remove any leftover mirror staging tarball (e.g. after the HF fallback
    succeeded, or a prior process died between extract and unlink)."""
    _staging_path(hf_home, spec).unlink(missing_ok=True)


def download_from_mirror(spec: ModelSpec, base_url: str, hf_home: Path, *,
                         max_retries: int = 6, base_delay: float = 1.0,
                         log=None) -> str:
    """Fetch `spec` from a self-hosted mirror and extract into the HF cache.

    The mirror is a plain directory (e.g. a Cloudflare R2 bucket) exposing:
      * `<base_url>/manifest.json` —
          {"models": {"<id>": {"file": "<name>.tar.gz",
                                "sha256": "<hex>", "bytes": 123}}}
      * the referenced tarballs, each packing the top-level HF cache dir
        `models--<org>--<name>/...` (i.e.
        `tar czf x.tar.gz -C <hf_home>/hub models--<org>--<name>`).

    Unlike the old single-shot stream-and-extract, the tarball is first staged
    to `<cache_dir>.incomplete.tar.gz` with HTTP Range resume + bounded retries,
    verified by sha256, and only then extracted — so a mid-stream drop resumes
    instead of discarding gigabytes, and a failure leaves the partial staging
    file for the next attempt (never rmtree's completed progress). On checksum
    or extraction failure MirrorError is raised so the caller can fall back to
    the official source.
    """
    import tarfile

    manifest = _fetch_manifest(base_url, log=log)
    key = spec.manifest_key
    entry = (manifest.get("models") or {}).get(key) or manifest.get(key)
    if not entry or not entry.get("file"):
        raise MirrorUnlistedError(f"'{spec.id}' ('{key}') not found in mirror manifest")
    fn = entry["file"]
    file_url = fn if fn.startswith(("http://", "https://")) else f"{base_url}/{fn}"
    expected = (entry.get("sha256") or "").lower()
    expected_bytes = int(entry.get("bytes") or 0)

    hub = hf_home / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    cache_dir = _repo_cache_dir(hf_home, spec.hf_repo)
    staging = _staging_path(hf_home, spec)

    if log:
        have = staging.stat().st_size if staging.exists() else 0
        log(f"mirror download '{spec.id}' from {file_url} "
            f"(resume from {have} bytes)" if have else
            f"mirror download '{spec.id}' from {file_url}")

    _fetch_to_staging(spec, file_url, staging, expected_bytes,
                      max_retries=max_retries, base_delay=base_delay, log=log)

    if expected:
        actual = _sha256_file(staging)
        if actual != expected:
            # A corrupt file can't be fixed by resuming — discard so the next
            # attempt (or the HF fallback) starts clean.
            staging.unlink(missing_ok=True)
            raise MirrorError(
                f"checksum mismatch for '{spec.id}' (got {actual[:12]}…, "
                f"expected {expected[:12]}…) — mirror tarball corrupt?")

    # If a good copy already exists (a re-download / verify), a failed extract
    # must not destroy it: extract to a temp dir and swap in only on success.
    # A fresh download has nothing to lose, so it extracts in place (lower peak
    # disk — no third full copy).
    snap = cache_dir / "snapshots"
    already_present = snap.exists() and any(snap.iterdir())

    def _no_markers(member, dest_path):
        # A tarball packed from a cache that has our markers must not carry
        # them in: an early-extracted `.mynah-complete` would make a half-
        # extracted cache read as present. Ours are written after the swap.
        # Same for a leftover blobs/*.incomplete (the aligner and pyannote
        # tarballs carry one, up to 134 MB): never useful, only misleading.
        name = Path(member.name).name
        if name in _MARKERS or name.endswith(".incomplete"):
            return None
        return tarfile.data_filter(member, dest_path)

    if already_present:
        tmp_root = hub / (cache_dir.name + ".new")
        shutil.rmtree(tmp_root, ignore_errors=True)
        try:
            tmp_root.mkdir(parents=True)
            with tarfile.open(staging, mode="r:gz") as tf:
                tf.extractall(tmp_root, filter=_no_markers)
            extracted = tmp_root / cache_dir.name
            if not (extracted / "snapshots").is_dir():
                staging.unlink(missing_ok=True)
                raise MirrorError(
                    f"mirror tarball for '{spec.id}' did not contain "
                    f"'{cache_dir.name}/' — check how it was packed "
                    f"(tar -C <hf_home>/hub {cache_dir.name})")
            # Marked before the swap, so the cache that appears under the real
            # name is already a finished one.
            _mark_complete(extracted)
            shutil.rmtree(cache_dir, ignore_errors=True)
            extracted.rename(cache_dir)
        except (tarfile.TarError, OSError) as exc:
            staging.unlink(missing_ok=True)
            raise MirrorError(f"mirror tarball for '{spec.id}' failed to extract: {exc}") from exc
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    else:
        # Extracting in place takes a while for GBs: flag the dir first, so a
        # status() poll (or a kill) mid-extraction never reads it as present.
        try:
            _begin_download(cache_dir)
            with tarfile.open(staging, mode="r:gz") as tf:
                # The data filter (Python 3.12+) blocks path-traversal / device
                # members from a malformed or hostile tarball.
                tf.extractall(hub, filter=_no_markers)
        except (tarfile.TarError, OSError) as exc:
            shutil.rmtree(cache_dir, ignore_errors=True)
            staging.unlink(missing_ok=True)
            raise MirrorError(f"mirror tarball for '{spec.id}' failed to extract: {exc}") from exc
        if not snap.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)
            staging.unlink(missing_ok=True)
            raise MirrorError(
                f"mirror tarball for '{spec.id}' did not contain '{cache_dir.name}/' "
                f"— check how it was packed (tar -C <hf_home>/hub {cache_dir.name})")

        try:
            _mark_complete(cache_dir)
        except OSError as exc:
            raise MirrorError(f"cannot record '{spec.id}' as complete: {exc}") from exc

    staging.unlink(missing_ok=True)
    if log:
        log(f"mirror download '{spec.id}' complete → {cache_dir}")
    return str(cache_dir)


def free_disk_bytes(path: Path) -> int:
    # On a fresh account ~/.cache/huggingface may not exist yet and statvfs on a
    # missing path raises FileNotFoundError (this crashed `models list --json` /
    # `doctor --json` and greyed out the app's first-run download). Walk up to
    # the nearest existing ancestor instead — side-effect-free (no mkdir here;
    # status/report paths must not create dirs).
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    usage = shutil.disk_usage(p)
    return usage.free
