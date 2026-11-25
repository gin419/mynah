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
    api_key: str  # handed to the child in $MYNAH_API_KEY, never argv (TASK-256)
    role: str
    dtype: str = "float16"
    host: str = "127.0.0.1"
    diarize: bool = False  # serve the diarizing endpoint instead of plain ASR
    extra_args: Sequence[str] = field(default_factory=tuple)
    env: dict[str, str] = field(default_factory=dict)  # child-env overrides (e.g. the HF_HOME pin)


@dataclass(frozen=True)
class Health:
    """The outcome of one health probe — richer than a bool, still bool-ish.

    `health()` used to return a plain bool, which erased the single most
    important distinction there is: "the engine did not answer" versus "the
    engine answered, and refused us". A restart fixes the first and can never
    fix the second — on 2026-08-18 the supervisor probed with the same empty
    api_key it had spawned the engine with, read the resulting 403 as "wedged",
    and force-restarted a perfectly healthy engine 5× into its crash breaker.

    `__bool__` keeps every existing `if backend.health(...)` call site working
    unchanged; callers that care ask `.auth_failed` or read `.status`.
    """
    ok: bool
    status: int | None = None   # HTTP status when the server answered, else None
    detail: str = ""            # transport error text when it did not

    def __bool__(self) -> bool:
        return self.ok

    @property
    def auth_failed(self) -> bool:
        """The engine is alive and rejecting OUR credentials (key drift)."""
        return self.status in (401, 403)


@dataclass
class Transcript:
    text: str
    segments: list | None = None  # [{start,end,text,speaker?}]
    raw: dict | None = None


@runtime_checkable
class AsrBackend(Protocol):
    id: str

    def serve(self, spec: ServeSpec, *, stdout, stderr) -> subprocess.Popen: ...

    def health(self, base_url: str, api_key: str, *, timeout: float = 3.0) -> Health: ...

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
