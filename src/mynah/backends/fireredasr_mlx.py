"""FireRedASR2-AED backend — MLX runtime (mlx-audio), served by `mynah._fire_serve`.

OPTIONAL and ADVANCED (see models.registry `advanced`). The only FireRed build.
`health`/`transcribe` are the shared openai_asr client.
"""
from __future__ import annotations

import os
import subprocess
import sys

from . import openai_asr
from .base import Health, ServeSpec, Transcript

ENGINE_MODULE = "mynah._fire_serve"

_HTTP_FEATURES = {"http"}


class FireRedMlxBackend:
    id = "fireredasr-mlx"

    def serve(self, spec: ServeSpec, *, stdout, stderr) -> subprocess.Popen:
        cmd = [
            sys.executable, "-m", ENGINE_MODULE,
            "--runtime", "mlx",
            "--host", spec.host,
            "--port", str(spec.port),
            "--api-key", spec.api_key,
            "--model", spec.model_repo,
            "--dtype", spec.dtype,
            *spec.extra_args,
        ]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", **spec.env}
        return subprocess.Popen(cmd, stdout=stdout, stderr=stderr, env=env,
                                start_new_session=True)

    def health(self, base_url: str, api_key: str, *, timeout: float = 3.0) -> Health:
        return openai_asr.health(base_url, api_key, timeout=timeout)

    def transcribe(self, base_url: str, api_key: str, audio_path: str, *,
                   context: str | None = None, response_format: str = "json",
                   timeout: float = 600.0) -> Transcript:
        return openai_asr.transcribe(base_url, api_key, audio_path, context=context,
                                     response_format=response_format, timeout=timeout)

    def supports(self, feature: str) -> bool:
        return feature in _HTTP_FEATURES
