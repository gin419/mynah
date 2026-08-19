"""Generic client for an OpenAI-compatible /v1/audio/transcriptions server.

Shared by every ASR backend that speaks the OpenAI shape (Qwen3-MLX today, any
whisper-compatible server tomorrow). Uses httpx.
"""
from __future__ import annotations

import os
from pathlib import Path

import httpx

from ..netutil import httpx_trust_env
from .base import Health, Transcript

# trust_env is resolved per target URL: a loopback engine must NEVER be
# reached through a proxy (see netutil — the 2026-08-09 system-proxy hijack
# killed healthy engines), while any non-loopback server keeps httpx's
# default env/proxy handling untouched.


def _auth(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def health(base_url: str, api_key: str, *, timeout: float = 3.0) -> Health:
    """Probe /v1/models. Reports WHY it failed, not just that it did.

    401/403 mean the engine is up and rejecting our key — a different problem
    from "no answer", with a different remedy (fix the key, don't restart).
    """
    url = base_url.rstrip("/") + "/models"
    try:
        r = httpx.get(url, headers=_auth(api_key), timeout=timeout,
                      trust_env=httpx_trust_env(url))
        return Health(ok=r.status_code == 200, status=r.status_code)
    except httpx.HTTPError as exc:
        return Health(ok=False, detail=f"{type(exc).__name__}: {exc}"[:200])


def list_models(base_url: str, api_key: str, *, timeout: float = 3.0) -> list[str]:
    url = base_url.rstrip("/") + "/models"
    r = httpx.get(url, headers=_auth(api_key), timeout=timeout,
                  trust_env=httpx_trust_env(url))
    r.raise_for_status()
    data = r.json()
    return [m.get("id", "") for m in data.get("data", [])]


def transcribe(
    base_url: str,
    api_key: str,
    audio_path: str,
    *,
    model: str = "whisper-1",
    context: str | None = None,
    response_format: str = "json",
    language: str | None = None,
    timeout: float = 600.0,
) -> Transcript:
    """POST a file to /v1/audio/transcriptions and normalise the response.

    `context` is sent as the OpenAI `prompt` field (Qwen3-ASR biases its system
    prompt from it — the documented domain-vocabulary hint).
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(audio_path)

    url = base_url.rstrip("/") + "/audio/transcriptions"
    data: dict = {"model": model, "response_format": response_format}
    if context:
        data["prompt"] = context
    if language:
        data["language"] = language

    mime = _guess_mime(path)
    with path.open("rb") as fh:
        files = {"file": (path.name, fh, mime)}
        r = httpx.post(url, headers=_auth(api_key), data=data, files=files, timeout=timeout,
                       trust_env=httpx_trust_env(url))
    r.raise_for_status()

    if response_format in ("text", "srt", "vtt"):
        return Transcript(text=r.text, raw=None)

    payload = r.json()
    text = payload.get("text", "")
    segments = payload.get("segments")
    return Transcript(text=text, segments=segments, raw=payload)


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    return {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "m4a": "audio/mp4",
        "mp4": "audio/mp4",
        "flac": "audio/flac",
        "ogg": "audio/ogg",
        "webm": "audio/webm",
    }.get(ext, "application/octet-stream")


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes")
