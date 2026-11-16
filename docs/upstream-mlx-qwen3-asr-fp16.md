# Draft upstream issue: mlx-qwen3-asr decodes in float32 when loaded in fp16

> **Draft — not posted.** Target: <https://github.com/moona3k/mlx-qwen3-asr/issues>.
> Whether and when to post is the owner's call. Mynah ships its own workaround
> meanwhile (`src/mynah/fp16_decode.py`, TASK-212).

---

**Title:** Audio encoder returns float32 for fp16 models (float32 position table), so the whole decode runs in float32 — 3.6–4.5× slower

### Summary

With `load_model(..., dtype=mx.float16)` (the default) the audio encoder's output
is **float32**. `SinusoidalPositionEmbedding` builds `_pe` with
`mx.arange(..., dtype=mx.float32)`; it is a private attribute, so it is not in
`model.parameters()` and the load-time cast (`_cast_tree_dtype` in
`load_models.py`) skips it. In `AudioEncoder._encode_single`, `x = x + pe_full`
promotes the hidden states to float32, and everything downstream follows:
the injected audio features promote the prefill embeddings, the KV cache is
allocated from `key.dtype` (float32), and every decode step runs with float32
activations against fp16 weights. Each unquantized `Linear` therefore upcasts
its whole weight matrix on every generated token.

`forced_aligner.py` already works around this locally
(`audio_features.astype(embeds.dtype)`), but `transcribe.py`, `streaming.py`,
`model.Qwen3ASRModel.__call__` and the speculative-draft path do not.

### Environment

- mlx-qwen3-asr 0.3.5, mlx 0.32.0, Python 3.12.8
- Mac mini M4, 16 GB, macOS 26.7.2
- `Qwen/Qwen3-ASR-0.6B` @`5eb1441`, `Qwen/Qwen3-ASR-1.7B` @`7278e1e` (bf16 on disk, loaded as fp16)

### Repro (no audio needed)

```python
import mlx.core as mx
from mlx_qwen3_asr.load_models import load_model
from mlx_qwen3_asr.audio import compute_features
import numpy as np

model, _ = load_model("Qwen/Qwen3-ASR-0.6B", dtype=mx.float16)
print(model.audio_tower.ln_post.weight.dtype)            # float16
print(model.audio_tower.embed_positions._pe.dtype)       # float32  <- skipped by the cast
mel, lens = compute_features(np.random.randn(16000 * 3).astype(np.float32) * 0.1)
feats, _ = model.audio_tower(mel.astype(mx.float16), lens)
print(feats.dtype)                                       # float32  <- expected float16
```

Tracing `nn.Linear.__call__` during one real transcription: 2,829 of 2,869
Linear calls received float32 input against fp16 weights.

### Measured impact

Casting the encoder output back to the model dtype (one line, see below),
same process setup, one model per fresh subprocess, main-thread warm-up first:

| | seconds compute / second of audio, 0.3.5 | with the cast | speed-up | Metal peak during inference |
|---|---|---|---|---|
| Qwen3-ASR-0.6B (fp16) | 0.257 | 0.072 | **3.6×** | 3.51 → 2.68 GB |
| Qwen3-ASR-1.7B (fp16) | 0.806 | 0.178 | **4.5×** | 7.18 → 5.70 GB |

(Mac mini M4 16 GB, 47 public clips — AISHELL-1, ASCEND, LibriSpeech, sherpa-onnx
test wavs — plus 3 attenuated copies, 334.5 s of audio.) **Output text was
byte-identical** on all 50 clips, for the fp16 models and for 8-bit / 4-bit
quantized variants alike (50 clips × 8 variants, 0 differences). Quantized
models gain less (1.1–1.4×) because `quantized_matmul` reads packed weights
whatever the activation dtype.

A second, independent run (same Mac, 47 clips / 313.6 s without the attenuated
copies, one pass per clip, each configuration in a fresh process, upstream code
unchanged except for the cast):

| | 0.3.5 | with the output cast | speed-up | Metal peak during inference | text differences |
|---|---|---|---|---|---|
| Qwen3-ASR-0.6B (fp16) | 0.261 | 0.073 | **3.6×** | 3.26 → 2.49 GiB | 0 / 47 |
| Qwen3-ASR-1.7B (fp16) | 0.722 | 0.182 | **4.0×** | 6.68 → 5.31 GiB | 0 / 47 |

Casting the position table instead (fix 2 below) on 0.6B, 39 of those clips:
16.4 s vs 17.1 s for the output cast (61.1 s unpatched), Metal peak 2.08 GiB, and
also 0 text differences — on that small set. The diarization path
(`--diarize`, pyannote on top) produced byte-identical JSON with and without the
output cast on a 21 s three-source clip.

### Suggested fix

Either of these, in order of how conservative they are:

1. **Cast the encoder output** to the encoder's dtype at the end of
   `AudioEncoder._encode_single` (or in `AudioEncoder.__call__`):

   ```python
   x = self.proj2(x)
   return x.astype(self.ln_post.weight.dtype)   # was: return x
   ```

   This is the measured variant: the encoder keeps its current (float32)
   numerics, only the decoder changes dtype, and text was identical in every
   test above. (`self.ln_post` is a LayerNorm, so it is cast at load and never
   quantized; for quantized checkpoints it carries the stored float dtype.)
   The `astype` in `forced_aligner.py` then becomes a no-op.

2. **Cast the position table**: return `self._pe[...].astype(x.dtype)` at the
   use site in `_encode_single`, or register `_pe` so the load-time cast covers
   it. This also runs the encoder stack in fp16 (which the per-layer fp16
   clamp in `AudioEncoderLayer` suggests was intended), but it changes the
   encoder's numerics. It was a little faster again in a quick check (above)
   with no text change on 39 clips, but it was not part of the 50 × 8
   identical-text measurement.

A regression test could assert `model.audio_tower(...)[0].dtype ==
model.audio_tower.ln_post.weight.dtype` for a tiny randomly initialised
`AudioEncoder` cast the way `load_models` casts.
