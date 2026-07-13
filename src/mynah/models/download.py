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


def free_disk_bytes(path: Path) -> int:
    usage = shutil.disk_usage(path)
    return usage.free
