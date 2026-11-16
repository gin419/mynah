"""Child process of models/smoke.py: load a Qwen3-ASR build the way the engine
does and transcribe one clip (TASK-210 F1).

Run by `mynah models download` right after a Mynah-built model arrives, with
HF_HOME pointing at the cache it landed in and HF_HUB_OFFLINE=1. Prints one line
`MYNAH_SMOKE_RESULT {"text": ...}` and exits 0, or prints
`MYNAH_SMOKE_RESULT {"error": ...}` and exits 1. Anything worse (a crash in MLX,
a hang) is the parent's to notice.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave


def _read_wav(path: str):
    """16 kHz mono 16-bit PCM → float32 samples, without ffmpeg (a Finder-
    launched app hands its children a PATH without Homebrew)."""
    import numpy as np

    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1 or w.getframerate() != 16000:
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit PCM")
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def _emit(payload: dict) -> None:
    from mynah.models.smoke import RESULT_PREFIX

    print(RESULT_PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mynah._smoke_asr")
    p.add_argument("--model", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--dtype", default="float16")
    args = p.parse_args(argv)
    t0 = time.monotonic()
    try:
        import mlx.core as mx
        from mlx_qwen3_asr import Session

        from mynah.fp16_decode import install as fp16_decode
        from mynah.silence_guard import install as silence_guard

        # The engine's own patches, so the test runs the code path it will.
        silence_guard()
        fp16_decode()
        dt = {"float16": mx.float16, "float32": mx.float32,
              "bfloat16": mx.bfloat16}.get(args.dtype, mx.float16)
        session = Session(args.model, dtype=dt)
        loaded = time.monotonic() - t0
        result = session.transcribe(_read_wav(args.audio))
        text = getattr(result, "text", result)
        if not isinstance(text, str):
            raise TypeError(f"transcribe returned {type(text).__name__}, not text")
    except Exception as exc:  # noqa: BLE001 - the parent wants every failure as data
        _emit({"error": f"{type(exc).__name__}: {exc}"[:500]})
        return 1
    _emit({"text": text, "load_s": round(loaded, 2), "total_s": round(time.monotonic() - t0, 2)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
