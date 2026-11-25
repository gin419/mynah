"""FireRedASR2-AED backend — sherpa-onnx runtime, served by `mynah._fire_serve`.

OPTIONAL and ADVANCED: never the default, never downloaded unless the user asks
(see models.registry `advanced`). Same OpenAI-compatible surface as the Qwen
engine, so `health`/`transcribe` are the shared openai_asr client.
"""
from __future__ import annotations

import os
import subprocess
import sys

from .. import engine_key
from . import openai_asr
from .base import Health, ServeSpec, Transcript

ENGINE_MODULE = "mynah._fire_serve"

_HTTP_FEATURES = {"http"}


class FireRedSherpaBackend:
    id = "fireredasr-sherpa"

    def serve(self, spec: ServeSpec, *, stdout, stderr) -> subprocess.Popen:
        cmd = [
            sys.executable, "-m", ENGINE_MODULE,
            "--host", spec.host,
            "--port", str(spec.port),
            "--model", spec.model_repo,
            *spec.extra_args,
        ]
        # Serving never downloads (HF_HUB_OFFLINE): weights were fetched by
        # `mynah models download`. spec.env carries the HF_HOME pin. The key
        # goes in the environment, never argv (TASK-256, mynah.engine_key).
        env = engine_key.child_env({**os.environ, "HF_HUB_OFFLINE": "1", **spec.env},
                                   spec.api_key)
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
