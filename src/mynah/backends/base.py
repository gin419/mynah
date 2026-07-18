"""ASR backend interface.

Thin but real: a backend knows how to (1) start a serving subprocess for a
model, (2) health-check it, and (3) transcribe a file over the OpenAI-compatible
HTTP API. A future engine (whisper.cpp, parakeet, ...) only needs to reimplement
`serve`/`supports`; `health`/`transcribe` are shared via OpenAIAsrClient.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable


@dataclass
class ServeSpec:
    model_repo: str  # HF repo id passed to the engine's --model
    port: int
    api_key: str
    role: str
    dtype: str = "float16"
    host: str = "127.0.0.1"
    diarize: bool = False  # serve the diarizing endpoint instead of plain ASR
    extra_args: Sequence[str] = field(default_factory=tuple)
    env: dict[str, str] = field(default_factory=dict)  # child-env overrides (e.g. the HF_HOME pin)


@dataclass
class Transcript:
    text: str
    segments: list | None = None  # [{start,end,text,speaker?}]
    raw: dict | None = None


@runtime_checkable
class AsrBackend(Protocol):
    id: str

    def serve(self, spec: ServeSpec, *, stdout, stderr) -> subprocess.Popen: ...

    def health(self, base_url: str, api_key: str, *, timeout: float = 3.0) -> bool: ...

    def transcribe(
        self,
        base_url: str,
        api_key: str,
        audio_path: str,
        *,
        context: str | None = None,
        response_format: str = "json",
        timeout: float = 600.0,
    ) -> Transcript: ...

    def supports(self, feature: str) -> bool: ...
