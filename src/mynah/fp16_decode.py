"""Keep the Qwen3-ASR decoder in the model's dtype (fp16), not float32 (TASK-212).

In ``mlx-qwen3-asr`` 0.3.5 the audio encoder returns **float32 even when the
model is loaded in fp16**. ``encoder.SinusoidalPositionEmbedding`` builds its
table with ``mx.arange(..., dtype=mx.float32)`` and keeps it in a private
attribute (``_pe``), so the load-time cast (``_cast_tree_dtype`` over
``model.parameters()``) never sees it. ``x + pe`` then promotes the encoder's
hidden states to float32, the audio features injected into the prompt promote
the prefill, the KV cache is allocated float32, and every decode step runs in
float32 — each fp16 Linear upcasts its whole weight matrix on every token.
Measured on a Mac mini M4 16 GB over 50 public clips: casting the encoder
output back is **3.6x faster for 0.6B and 4.5x for 1.7B**, uses 0.8-1.5 GB less
memory during inference, and gave **0 text differences** (50 clips x 8 variants).
Re-measured with this module (47 clips, fresh process each): 0.6B 3.6x, 1.7B 4.0x,
text byte-identical.

``install()`` wraps ``mlx_qwen3_asr.encoder.AudioEncoder.__call__`` in place
(site-packages is untouched): when the encoder hands back float32 features but
its own weights are a lower float precision (fp16/bf16), the features are cast
to that dtype. Nothing else changes.

Why this fix point and not casting the position table at load:

* **It is the measured one.** The output cast is exactly what the TASK-211 study run
  verified (identical text everywhere). The encoder itself keeps running in
  float32 as it always has, so its numerics do not move at all; only the
  hand-off to the decoder changes. Casting ``_pe`` would drop the whole encoder
  stack to fp16 too — a different numeric path that only had a quick 0.6B
  check, not the 50 x 8 identical-text run (upstream's own per-layer fp16 clamp
  shows overflow is a real concern there). It was only ~4% faster again.
* **One choke point covers every caller in a process.** ``transcribe`` (CLI, ``Session``,
  the HTTP server), the speculative draft model, ``streaming`` and the forced
  aligner all call ``model.audio_tower(...)``, i.e. this method. (The aligner
  already casts the features itself, so for it the wrapper is a no-op; its
  single non-autoregressive pass gains nothing either way.) A ``_pe`` cast would
  need a hook into model loading or into ``SinusoidalPositionEmbedding``, and
  would miss encoders built before ``install()``.
* **It retires itself.** If upstream fixes the table, the output already
  arrives in fp16 and the wrapper does nothing.

Target dtype = the encoder's ``ln_post.weight`` dtype (a LayerNorm: cast at load,
never quantized). It is never an upcast: a float32 model is left alone.
If upstream changes shape (no ``AudioEncoder``, no ``ln_post``, a different
return value) the patch logs once and passes the result through untouched.

``MYNAH_FP16_DECODE=0`` (or ``off``/``false``/``no``) disables it.
"""
from __future__ import annotations

import functools
import importlib
import os
import sys
from typing import Any

ENV_VAR = "MYNAH_FP16_DECODE"

_LOGGED: set[str] = set()


def enabled() -> bool:
    raw = (os.environ.get(ENV_VAR) or "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _log_once(key: str, msg: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        print(f"[mynah.fp16] {msg}", file=sys.stderr, flush=True)


def _target_dtype(encoder: Any, mx: Any):
    """The encoder's float dtype if it is below float32, else None (= leave alone)."""
    weight = getattr(getattr(encoder, "ln_post", None), "weight", None)
    if not isinstance(weight, mx.array):
        _log_once("no-ln_post", "AudioEncoder has no ln_post.weight (upstream changed?); "
                                "encoder output left as is")
        return None
    dt = weight.dtype
    if dt in (mx.float16, mx.bfloat16):
        return dt
    return None  # float32 model (or something unexpected): nothing to do


def _cast(features: Any, dtype: Any, mx: Any) -> Any:
    if isinstance(features, mx.array) and features.dtype == mx.float32:
        name = str(dtype).rsplit(".", 1)[-1]
        _log_once("cast", f"audio encoder output float32 -> {name}; decoder stays in {name}")
        return features.astype(dtype)
    return features


def _wrap_call(orig, mx):
    @functools.wraps(orig)
    def __call__(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        try:
            dtype = _target_dtype(self, mx)
            if dtype is None:
                return out
            if isinstance(out, tuple) and out:
                return (_cast(out[0], dtype, mx),) + tuple(out[1:])
            if isinstance(out, mx.array):
                return _cast(out, dtype, mx)
            _log_once("shape", f"unexpected AudioEncoder return type {type(out).__name__}; "
                               "left as is")
        except Exception as exc:  # noqa: BLE001 — never fail a transcription over speed
            _log_once("error", f"could not cast encoder output ({exc!r}); left as is")
        return out

    __call__._mynah_wrapped = True  # type: ignore[attr-defined]
    return __call__


def install() -> bool:
    """Patch upstream's audio encoder. Idempotent; False if disabled or unavailable."""
    if not enabled():
        _log_once("disabled", f"{ENV_VAR} off; decoder may run in float32")
        return False
    try:
        import mlx.core as mx

        enc = importlib.import_module("mlx_qwen3_asr.encoder")
    except Exception:  # noqa: BLE001 — upstream/MLX missing => nothing to patch
        return False
    cls = getattr(enc, "AudioEncoder", None)
    call = getattr(cls, "__call__", None) if isinstance(cls, type) else None
    if call is None or "__call__" not in vars(cls):
        _log_once("layout", "upstream layout changed (no AudioEncoder.__call__); "
                            "fp16 decode fix not installed")
        return False
    if not getattr(call, "_mynah_wrapped", False):
        cls.__call__ = _wrap_call(call, mx)
    return True
