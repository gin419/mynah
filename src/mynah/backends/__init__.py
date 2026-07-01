"""Backend registry."""
from __future__ import annotations

from .base import AsrBackend, ServeSpec, Transcript  # noqa: F401
from .qwen3_mlx import Qwen3MlxBackend

BACKENDS: dict[str, AsrBackend] = {
    Qwen3MlxBackend.id: Qwen3MlxBackend(),
}


def get_backend(engine_id: str) -> AsrBackend:
    try:
        return BACKENDS[engine_id]
    except KeyError:
        raise KeyError(
            f"Unknown engine '{engine_id}'. Known: {', '.join(BACKENDS)}"
        ) from None
