"""Run pyannote speaker diarization on the Apple GPU (MPS) instead of the CPU.

Upstream ``mlx_qwen3_asr`` loads the pyannote pipeline with
``Pipeline.from_pretrained(...)`` and never calls ``.to(device)``, so pyannote
runs on the CPU. On an M4 Max a 10-minute meeting took 286 s on CPU vs 18 s on
MPS (TASK-176). ASR + aligner are MLX and already on the GPU.

``install()`` wraps two upstream functions in place (site-packages is untouched):

* ``mlx_qwen3_asr.diarization._load_pyannote_pipeline`` — the freshly loaded
  (and upstream-cached) pipeline is moved to the chosen device once. The upstream
  cache keeps holding the very same object, so cache semantics are unchanged.
* ``infer_speaker_turns`` — if inference fails while a pipeline sits on MPS, the
  pipeline is moved back to the CPU and the call is retried once.

The device choice can never fail a transcription: anything that goes wrong on
MPS falls back to the CPU path upstream always used.

``MYNAH_DIARIZE_DEVICE`` = ``auto`` (default: MPS when available) | ``mps`` | ``cpu``.
"""
from __future__ import annotations

import functools
import importlib
import os
import sys
from typing import Any

ENV_VAR = "MYNAH_DIARIZE_DEVICE"
_CHOICES = ("auto", "mps", "cpu")

# id(pipeline) -> (pipeline, device). Holds the same object the upstream cache
# holds (no extra lifetime); the identity check guards against id() reuse.
_PLACED: dict[int, tuple[Any, str]] = {}


def _log(msg: str) -> None:
    print(f"[mynah.diarize] {msg}", file=sys.stderr, flush=True)


def requested_device() -> str:
    raw = (os.environ.get(ENV_VAR) or "auto").strip().lower()
    if raw not in _CHOICES:
        _log(f"ignoring {ENV_VAR}={raw!r} (expected auto|mps|cpu); using auto")
        return "auto"
    return raw


def _mps_available() -> bool:
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001 — no torch / broken torch => CPU
        return False


def _move(pipeline: Any, device: str) -> None:
    import torch

    pipeline.to(torch.device(device))


def resolve_device() -> str:
    req = requested_device()
    if req == "cpu":
        return "cpu"
    if _mps_available():
        return "mps"
    if req == "mps":
        _log("MPS requested but not available; diarization stays on CPU")
    return "cpu"


def place_pipeline(pipeline: Any) -> str:
    """Move ``pipeline`` to the resolved device; returns the device it ends up on."""
    device = resolve_device()
    if device == "cpu":
        _log("pyannote diarization on cpu")
        return "cpu"  # pyannote loads on CPU already
    try:
        _move(pipeline, device)
    except Exception as exc:  # noqa: BLE001
        _log(f"could not move pyannote to {device} ({exc!r}); falling back to cpu")
        _to_cpu_quietly(pipeline)
        return "cpu"
    _log(f"pyannote diarization on {device}")
    return device


def _to_cpu_quietly(pipeline: Any) -> None:
    try:
        _move(pipeline, "cpu")
    except Exception as exc:  # noqa: BLE001
        _log(f"moving pyannote back to cpu also failed ({exc!r})")


def _wrap_loader(orig):
    @functools.wraps(orig)
    def load_pyannote_pipeline():
        pipeline = orig()
        entry = _PLACED.get(id(pipeline))
        if entry is None or entry[0] is not pipeline:
            _PLACED[id(pipeline)] = (pipeline, place_pipeline(pipeline))
        return pipeline

    load_pyannote_pipeline._mynah_wrapped = True  # type: ignore[attr-defined]
    return load_pyannote_pipeline


def _is_cancel(exc: BaseException | None) -> bool:
    """True when ``exc`` (or what it wraps — upstream re-raises pyannote errors as
    RuntimeError) is a deliberate cancel (``recording_pipeline.Cancelled``)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if getattr(exc, "mynah_cancelled", False):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def _wrap_infer(orig):
    @functools.wraps(orig)
    def infer_speaker_turns(*args, **kwargs):
        try:
            return orig(*args, **kwargs)
        except Exception as exc:
            if _is_cancel(exc):  # a recording stopped on purpose (TASK-182.07):
                raise            # not a GPU fault, so no CPU retry and no demotion
            on_gpu = [(k, p) for k, (p, dev) in _PLACED.items() if dev != "cpu"]
            if not on_gpu:
                raise
            _log(f"diarization failed on GPU ({exc!r}); retrying on cpu")
            for k, p in on_gpu:
                _to_cpu_quietly(p)
                _PLACED[k] = (p, "cpu")
            return orig(*args, **kwargs)

    infer_speaker_turns._mynah_wrapped = True  # type: ignore[attr-defined]
    return infer_speaker_turns


def install() -> bool:
    """Patch upstream diarization to use MPS. Idempotent; False if unavailable."""
    try:
        diarization = importlib.import_module("mlx_qwen3_asr.diarization")
    except Exception:  # noqa: BLE001 — upstream missing => nothing to patch
        return False

    if not getattr(diarization._load_pyannote_pipeline, "_mynah_wrapped", False):
        diarization._load_pyannote_pipeline = _wrap_loader(diarization._load_pyannote_pipeline)
    if not getattr(diarization.infer_speaker_turns, "_mynah_wrapped", False):
        diarization.infer_speaker_turns = _wrap_infer(diarization.infer_speaker_turns)

    # transcribe.py binds infer_speaker_turns by name at import time. (Import the
    # submodule explicitly: the package re-exports a *function* named transcribe.)
    try:
        transcribe = importlib.import_module("mlx_qwen3_asr.transcribe")
    except Exception:  # noqa: BLE001
        return True
    if hasattr(transcribe, "infer_speaker_turns"):
        transcribe.infer_speaker_turns = diarization.infer_speaker_turns
    return True
