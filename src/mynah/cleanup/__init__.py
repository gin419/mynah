"""Cleaner selection based on config.cleanup.backend."""
from __future__ import annotations

from ..config import CleanupCfg
from .base import Cleaner  # noqa: F401
from .noop import NoopCleaner
from .openai_chat import OpenAIChatCleaner


def get_cleaner(cfg: CleanupCfg) -> Cleaner:
    backend = (cfg.backend or "none").lower()
    if backend == "none":
        return NoopCleaner()
    if backend in ("lmstudio", "mlxlm", "openai"):
        # all three speak the OpenAI /v1/chat/completions shape; endpoint differs
        return OpenAIChatCleaner(cfg)
    raise ValueError(f"Unknown cleanup backend '{cfg.backend}'.")
