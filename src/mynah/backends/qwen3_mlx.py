"""Qwen3-ASR (MLX) backend — wraps the `mlx-qwen3-asr` package.

Serving is done by spawning `python -m mlx_qwen3_asr serve ...` using the SAME
interpreter Mynah runs under (sys.executable). This guarantees the engine runs
in our pinned 3.12 venv regardless of PATH — critical because the system python
is 3.14 (no MLX wheels).

Diarization is NOT available over HTTP (upstream: "offline only"); it is handled
by the meeting CLI flow, not here.

We serve via `mynah._engine_serve` (not `mlx_qwen3_asr serve`) to inject a main-thread
warmup that works around MLX's per-thread GPU streams — see that module's docstring.
"""
from __future__ import annotations

import os
import subprocess
import sys

from .. import engine_key
from . import openai_asr
from .base import Health, ServeSpec, Transcript

ENGINE_MODULE = "mynah._engine_serve"
DIARIZE_MODULE = "mynah.diarize_serve"

_HTTP_FEATURES = {"http", "context", "language"}


class Qwen3MlxBackend:
    id = "qwen3-mlx"

    def serve(self, spec: ServeSpec, *, stdout, stderr) -> subprocess.Popen:
        module = DIARIZE_MODULE if spec.diarize else ENGINE_MODULE
        cmd = [
            sys.executable,
            "-m",
            module,
            "--host",
            spec.host,
            "--port",
            str(spec.port),
            "--model",
            spec.model_repo,
            "--dtype",
            spec.dtype,
            *spec.extra_args,
        ]
        # spec.env carries the supervisor's pins (HF_HOME) so the engine child
        # resolves the same cache the model-presence gate checked. The key goes
        # in the environment, never argv: argv is readable by every local
        # account (TASK-256, mynah.engine_key).
        return subprocess.Popen(
            cmd,
            stdout=stdout,
            stderr=stderr,
            env=engine_key.child_env({**os.environ, **spec.env}, spec.api_key),
            start_new_session=True,  # own process group so we can signal cleanly
        )

    def health(self, base_url: str, api_key: str, *, timeout: float = 3.0) -> Health:
        return openai_asr.health(base_url, api_key, timeout=timeout)

    def transcribe(
        self,
        base_url: str,
        api_key: str,
        audio_path: str,
        *,
        context: str | None = None,
        response_format: str = "json",
        timeout: float = 600.0,
    ) -> Transcript:
        return openai_asr.transcribe(
            base_url,
            api_key,
            audio_path,
            context=context,
            response_format=response_format,
            timeout=timeout,
        )

    def supports(self, feature: str) -> bool:
        # diarize/timestamps exist in the engine but only via the offline CLI path
        return feature in _HTTP_FEATURES
