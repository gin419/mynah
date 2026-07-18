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
    # Guard against a *partially* downloaded multi-GB model reading as present:
    # require a real fraction of the expected size, not just ">1MB" (which a
    # half-fetched 2.4GB model trivially passes mid-download). Estimates are
    # close in practice (measured within ~10%), so 0.5× is a safe floor.
    min_bytes = max(1_000_000, int(0.5 * spec.approx_bytes))
    if size < min_bytes:
        present = False
    return CacheStatus(spec=spec, present=present, local_path=str(cdir) if present else None,
                       on_disk_bytes=size)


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


def download_from_mirror(spec: ModelSpec, base_url: str, hf_home: Path) -> str:
    """Fetch `spec` from a self-hosted mirror and extract into the HF cache.

    The mirror is a plain directory (e.g. a Cloudflare R2 bucket) exposing:
      * `<base_url>/manifest.json` —
          {"models": {"<id>": {"file": "<name>.tar.gz",
                                "sha256": "<hex>", "bytes": 123}}}
      * the referenced tarballs, each packing the top-level HF cache dir
        `models--<org>--<name>/...` (i.e.
        `tar czf x.tar.gz -C <hf_home>/hub models--<org>--<name>`).

    The stream is piped straight through tar extraction, so on-disk bytes grow
    live and the app's progress polling works unchanged. sha256 is verified
    afterward; on any failure the partial dir is removed and MirrorError is
    raised so the caller can fall back to the official source.
    """
    import hashlib
    import json
    import tarfile
    import urllib.error
    import urllib.request

    manifest_url = f"{base_url}/manifest.json"
    try:
        with urllib.request.urlopen(_req(manifest_url), timeout=30) as r:
            manifest = json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, ValueError, OSError) as exc:
        raise MirrorError(f"cannot read mirror manifest ({manifest_url}): {exc}") from exc

    entry = (manifest.get("models") or {}).get(spec.id) or manifest.get(spec.id)
    if not entry or not entry.get("file"):
        raise MirrorError(f"'{spec.id}' not found in mirror manifest")
    fn = entry["file"]
    file_url = fn if fn.startswith(("http://", "https://")) else f"{base_url}/{fn}"
    expected = (entry.get("sha256") or "").lower()

    hub = hf_home / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    cache_dir = _repo_cache_dir(hf_home, spec.hf_repo)

    h = hashlib.sha256()

    class _HashingReader:
        def __init__(self, fp):
            self._fp = fp

        def read(self, n=-1):
            b = self._fp.read(n)
            if b:
                h.update(b)
            return b

    try:
        with urllib.request.urlopen(_req(file_url), timeout=60) as resp:
            with tarfile.open(fileobj=_HashingReader(resp), mode="r|gz") as tf:
                # filter="data" (Python 3.12+) blocks path-traversal / device
                # members from a malformed or hostile tarball.
                tf.extractall(hub, filter="data")
    except (urllib.error.URLError, tarfile.TarError, OSError) as exc:
        shutil.rmtree(cache_dir, ignore_errors=True)
        raise MirrorError(f"mirror download failed for '{spec.id}': {exc}") from exc

    if expected and h.hexdigest() != expected:
        shutil.rmtree(cache_dir, ignore_errors=True)
        raise MirrorError(f"checksum mismatch for '{spec.id}' — mirror tarball corrupt?")
    if not cache_dir.exists():
        raise MirrorError(
            f"mirror tarball for '{spec.id}' did not contain '{cache_dir.name}/' "
            f"— check how it was packed (tar -C <hf_home>/hub {cache_dir.name})")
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
