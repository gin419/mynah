"""Cleaner selection based on config.cleanup.backend."""
from __future__ import annotations

from ..config import CleanupCfg, Config
from .base import Cleaner  # noqa: F401
from .noop import NoopCleaner
from .openai_chat import OpenAIChatCleaner


def get_cleaner(cfg: CleanupCfg, api_key: str = "") -> Cleaner:
    backend = (cfg.backend or "none").lower()
    if backend == "none":
        return NoopCleaner()
    if backend in ("lmstudio", "mlxlm", "openai"):
        # all three speak the OpenAI /v1/chat/completions shape; endpoint differs
        return OpenAIChatCleaner(cfg, api_key=api_key)
    raise ValueError(f"Unknown cleanup backend '{cfg.backend}'.")


def cleanup_api_key(cfg: Config) -> str:
    """The key to send to [cleanup].endpoint: [server].api_key when that
    endpoint is one of our own instances (the supervised Enhance server, which
    refuses requests without it since TASK-257), "" for anything else — LM
    Studio, a hand-run server, another machine must never receive it.
    Ownership is doctor.managed_instance_for's host+port match; on doubt it
    answers "not ours", so the key stays home."""
    from ..doctor import managed_instance_for

    return cfg.server.api_key if managed_instance_for(cfg, cfg.cleanup.endpoint) else ""


def cleaner_for(cfg: Config) -> Cleaner:
    """get_cleaner for a whole config, carrying the key only to our own server."""
    return get_cleaner(cfg.cleanup, api_key=cleanup_api_key(cfg))
