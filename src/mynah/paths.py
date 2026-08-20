"""Filesystem layout for Mynah's runtime home (~/.mynah by default).

Everything the running service needs (config, logs, pid/state) lives under a
single home dir so it is easy to inspect, back up, or delete.
"""
from __future__ import annotations

import os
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
