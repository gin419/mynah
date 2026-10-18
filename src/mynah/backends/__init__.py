"""Backend registry."""
from __future__ import annotations

from .base import AsrBackend, Health, ServeSpec, Transcript  # noqa: F401
from .qwen3_mlx import Qwen3MlxBackend
from .mlxlm import MlxLmBackend
from .fireredasr_sherpa import FireRedSherpaBackend
from .fireredasr_mlx import FireRedMlxBackend

BACKENDS: dict[str, AsrBackend] = {
    FireRedMlxBackend.id: FireRedMlxBackend(),
    Qwen3MlxBackend.id: Qwen3MlxBackend(),
    MlxLmBackend.id: MlxLmBackend(),
    FireRedSherpaBackend.id: FireRedSherpaBackend(),
}


def get_backend(engine_id: str) -> AsrBackend:
    try:
        return BACKENDS[engine_id]
    except KeyError:
        raise KeyError(
            f"Unknown engine '{engine_id}'. Known: {', '.join(BACKENDS)}"
        ) from None
