"""Filesystem layout for Mynah's runtime home (~/.mynah by default).

Everything the running service needs (config, logs, pid/state) lives under a
single home dir so it is easy to inspect, back up, or delete.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from . import PROJECT

_ENV_HOME = f"{PROJECT.upper()}_HOME"  # e.g. MYNAH_HOME


def home() -> Path:
    """Runtime home. Override with $MYNAH_HOME; defaults to ~/.mynah."""
    override = os.environ.get(_ENV_HOME)
    base = Path(override).expanduser() if override else Path.home() / f".{PROJECT}"
    return base


def home_env_var() -> str:
    """Name of the env var that pins the runtime home ("MYNAH_HOME").

    Public because it is also the ownership stamp every engine child is born
    with: the supervisor writes it into the child's environment and the orphan
    reaper reads it back to tell its own children from another instance's.
    """
    return _ENV_HOME


def config_path() -> Path:
    return home() / "config.toml"


def log_dir() -> Path:
    return home() / "logs"


def run_dir() -> Path:
    return home() / "run"


def state_file() -> Path:
    return run_dir() / "supervisor.json"


def default_hf_home() -> Path:
    """Reuse the user's existing HuggingFace cache so models are not duplicated."""
    env = os.environ.get("HF_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "huggingface"


def ensure_dirs() -> None:
    for d in (home(), log_dir(), run_dir()):
        d.mkdir(parents=True, exist_ok=True)


def atomic_write_text(path: Path, text: str, *, mode: int = 0o600,
                      encoding: str = "utf-8") -> None:
    """Replace `path`'s contents with `text` — never leaving a partial file.

    Why this exists (2026-08-18 incident): every writer of ~/.mynah/config.toml
    used `Path.write_text`, which truncates the target to zero bytes and only
    then writes. That is a real, observable window in which a concurrent reader
    sees an EMPTY config. At login the app and the launchd supervisor start at
    the same moment; the supervisor's one-shot `config.load()` landed inside
    that window, read an empty document, and froze `api_key = ""` into every
    engine it spawned for the next 39 hours. `supervisor/control.py` was already
    doing this correctly — config.toml was the only writer left that wasn't.

    Guarantees:
      * readers only ever observe the complete old or the complete new content
        (`os.replace` is atomic within a filesystem);
      * the key is never world-readable for even an instant — the temp file is
        created 0600 by `mkstemp` and chmod'd to `mode` BEFORE it is moved into
        place, so no window exists between "visible" and "locked down";
      * the bytes are on the platter before the rename (`fsync`), so a crash
        right after a write cannot resurrect a zero-length file;
      * the temp file is removed on any failure — no `.config.toml.*.tmp` litter.

    The temp file is created in the destination directory on purpose: `os.replace`
    is only atomic within one filesystem.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)  # narrow the perms BEFORE the file becomes visible
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    # Best effort: persist the directory entry too, so the rename itself
    # survives a power loss. Not every platform allows opening a directory.
    try:
        dfd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
