"""Model download + cache status via huggingface_hub.

Reuses the user's existing ~/.cache/huggingface so nothing is duplicated. Gated
repos (pyannote) get a clear, actionable message instead of a raw traceback.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from .registry import ModelSpec, get


@dataclass
class CacheStatus:
    spec: ModelSpec
    present: bool
    local_path: str | None
    on_disk_bytes: int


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


def status(spec: ModelSpec, hf_home: Path) -> CacheStatus:
    cdir = _repo_cache_dir(hf_home, spec.hf_repo)
    snap = cdir / "snapshots"
    present = snap.exists() and any(snap.iterdir()) if snap.exists() else False
    size = _dir_size(cdir)
    # An in-progress mirror download stages the compressed tarball beside the
    # cache dir (which doesn't exist until extraction). Count the larger of the
    # two so the app's byte-poll progress bar advances during the download and
    # a resume restarts from its true offset instead of 0. Side-effect-free.
    staging = _staging_path(hf_home, spec)
    try:
        if staging.exists():
            size = max(size, staging.stat().st_size)
    except OSError:
        pass
    # Guard against a *partially* downloaded multi-GB model reading as present:
    # require a real fraction of the expected size, not just ">1MB" (which a
    # half-fetched 2.4GB model trivially passes mid-download). Estimates are
    # close in practice (measured within ~10%), so 0.5× is a safe floor. The
    # staging file never flips `present` — that hinges on the extracted
    # snapshots/ dir, so a staged-but-unextracted tarball still reads missing.
    min_bytes = max(1_000_000, int(0.5 * spec.approx_bytes))
    if size < min_bytes:
        present = False
    return CacheStatus(spec=spec, present=present, local_path=str(cdir) if present else None,
                       on_disk_bytes=size)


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
    """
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


def download(spec: ModelSpec, hf_home: Path, token: str | None = None) -> str:
    """Download `spec` into the HF cache; return the local snapshot path.

    For gated repos, raise GatedModelError with instructions on 401/gated.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

    kwargs: dict = {
        "repo_id": spec.hf_repo,
        "cache_dir": str(hf_home / "hub"),
    }
    if token:
        kwargs["token"] = token

    try:
        path = snapshot_download(**kwargs)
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
    raise MirrorError(f"cannot read mirror manifest ({manifest_url}): {last}")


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
    entry = (manifest.get("models") or {}).get(spec.id) or manifest.get(spec.id)
    if not entry or not entry.get("file"):
        raise MirrorError(f"'{spec.id}' not found in mirror manifest")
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

    if already_present:
        tmp_root = hub / (cache_dir.name + ".new")
        shutil.rmtree(tmp_root, ignore_errors=True)
        try:
            tmp_root.mkdir(parents=True)
            with tarfile.open(staging, mode="r:gz") as tf:
                tf.extractall(tmp_root, filter="data")
            extracted = tmp_root / cache_dir.name
            if not extracted.exists():
                staging.unlink(missing_ok=True)
                raise MirrorError(
                    f"mirror tarball for '{spec.id}' did not contain "
                    f"'{cache_dir.name}/' — check how it was packed "
                    f"(tar -C <hf_home>/hub {cache_dir.name})")
            shutil.rmtree(cache_dir, ignore_errors=True)
            extracted.rename(cache_dir)
        except (tarfile.TarError, OSError) as exc:
            staging.unlink(missing_ok=True)
            raise MirrorError(f"mirror tarball for '{spec.id}' failed to extract: {exc}") from exc
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    else:
        try:
            with tarfile.open(staging, mode="r:gz") as tf:
                # filter="data" (Python 3.12+) blocks path-traversal / device
                # members from a malformed or hostile tarball.
                tf.extractall(hub, filter="data")
        except (tarfile.TarError, OSError) as exc:
            shutil.rmtree(cache_dir, ignore_errors=True)
            staging.unlink(missing_ok=True)
            raise MirrorError(f"mirror tarball for '{spec.id}' failed to extract: {exc}") from exc
        if not cache_dir.exists():
            staging.unlink(missing_ok=True)
            raise MirrorError(
                f"mirror tarball for '{spec.id}' did not contain '{cache_dir.name}/' "
                f"— check how it was packed (tar -C <hf_home>/hub {cache_dir.name})")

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
