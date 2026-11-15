# FireRedASR2-AED: ONNX vs MLX build, with Qwen3-ASR as reference

The ONNX build is no longer shipped. The only FireRed engine is
`fireredasr2-aed-mlx` (MLX). The table below stays as the record of why that
build was kept.

Measured 2026-10-18 on this Apple Silicon Mac, all local. Nothing left the machine.
Harness and raw JSON were kept outside the repo (scratch); numbers below are copied from them.

## Facts (verified)

| | FireRed ASR 2 (ONNX) | FireRed ASR 2 (MLX) |
|---|---|---|
| Weights repo | `csukuangfj2/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26` | `mlx-community/FireRedASR2-AED-mlx` |
| Download | 1,236,616,153 B (int8) | 4,565,783,672 B `model.safetensors` (float32, 1.14 B params; sha256 checked) + ~335 KB |
| Runtime | `sherpa-onnx` 1.13.8 (Apache-2.0), ~12 MB wheels | `mlx-audio` 0.5.9 (**MIT**; model code `mlx_audio/stt/models/fireredasr2`), pure Python on `mlx` |
| Weights licence | Apache-2.0 (upstream FireRedTeam/FireRedASR2-AED, HF card `apache-2.0`) | The mlx-community repo has **no model card / licence metadata**; it is a mechanical conversion of the Apache-2.0 upstream. Registry says Apache-2.0 and credits FireRedTeam + mlx-community. |
| Packaging | `fire` extra, uv.lock untouched | `fire-mlx` extra. mlx-audio pins `transformers>=5.14`, so the single universal `uv.lock` moves `transformers` 5.13.1 -> 5.17.0 and `tokenizers` 0.22.2 -> 0.23.3 (+ new `miniaudio`, `mlx-audio`). Hand-merged (4 package blocks + the `mynah` block, +76/-20 lines); `uv lock --check` passes, `uv export --locked` works, suite green. Qwen ran fine on transformers 5.20 in the test venv, but the pkg build itself was not rebuilt here. |
| Apple Silicon, py3.12 | yes | yes (mlx-audio imports without transformers/miniaudio at runtime; the extra is only for resolver honesty) |
| Network note | | the HF download was ~0.5-1 MB/s here; 4.6 GB took about 2 hours. |

## Clips

23 clips: 17 of Gin's app-history recordings (16 kHz mono, 2.8 s to 128 s; 5 quietest have peak 0.035-0.041, one 53 s clip has peak 0.049) and 6 official sherpa test wavs (incl. Sichuan dialect and 8 kHz). Reference engines are Qwen3-ASR 0.6B and 1.7B; there is **no ground truth**, so "CER" is disagreement between engines (punctuation, case, spaces ignored), not accuracy.

## Results

| engine | load s | RAM after load (RSS) | peak RSS | MLX/Metal peak | empty outputs | speed (s per s of speech) | first-call s |
|---|---|---|---|---|---|---|---|
| FireRed ONNX int8 (4 threads) | 1.3 | 2.9 GB | 4.7 GB | - | 0/23 | 0.179 | 0.74 |
| FireRed MLX fp32 | 1.6 | 4.9 GB | 5.1 GB | 6.6 GB | 0/23 | 0.118 | 0.35 |
| FireRed MLX fp16 (default `--dtype`) | 1.6 | 4.9 GB | 5.1 GB | 5.3 GB | 0/23 | 0.125 | 0.52 |
| Qwen3-ASR 0.6B | 2.3 | 2.1 GB | 2.1 GB | 3.9 GB | 0/23 | 0.043 | 0.40 |
| Qwen3-ASR 1.7B | 2.1 | 4.9 GB | 4.9 GB | 9.4 GB | 0/23 | 0.114 | 0.69 |

Load times are with a warm disk cache (weights mmap'd); a truly cold first start after boot reads 1.2 GB / 4.6 GB from disk first. fp16 gives byte-identical text to fp32 on all 23 clips, but RSS does not drop (fp32 file is mapped first); only the Metal peak does.

Mean pairwise character disagreement (row = reference):

| | ONNX | MLX fp16 | Qwen 0.6B | Qwen 1.7B |
|---|---|---|---|---|
| ONNX | - | 4.2% | 4.7% | 4.4% |
| MLX fp16 | 3.7% | - | 5.2% | 4.2% |
| Qwen 0.6B | 4.6% | 5.7% | - | 2.9% |

ONNX and MLX are the same model: they agree to ~4%, not 0, because int8 vs float and decoder settings differ. Both are about as far from Qwen 1.7B (4.2-4.4%) as Qwen 0.6B is from it (2.9%).

### Quiet clips and the task-160 empty-output bug

* **MLX build reproduces the bug.** Fed the 20 s clip with peak 0.039 *without* level normalisation, MLX returned **empty text, no error**. With the normaliser (x23) it transcribed all 61 characters. Other quiet clips changed by 4-15% between raw and normalised input.
* **ONNX build did not go empty** on any clip raw, but its text still moved with level (raw vs normalised differed 2-38% on 7 of 23 clips, e.g. 21 vs 24 characters), so the normaliser stays in front of both.
* The original 44 s task-160 file is not in the app history; the nearest quiet analogues (53 s peak 0.049, 20 s peak 0.039) are covered above. With the shared normaliser + Qwen fallback, 0/23 outputs were empty on every engine.

### Failure modes seen

* **English is transliterated into Chinese characters by both builds** (code-switching is not a strength): "beta" -> "贝塔", "token" -> "托给", "Docker pull" -> "豆壳 pr..." (ONNX; MLX got part of it as "ro"/"g" fragments). Qwen 1.7B keeps these as English. Examples inspected on 12 clips; the English-term substitutions account for a large part of the 4-6% disagreement, not all of it.
* **Dropped/garbled passages on the 128 s clip**: both builds (chunked at 45 s by our splitter) produce scrambled homophones ("擦拭", "变式") in the same places; ONNX 6% / MLX 5% from Qwen 1.7B.
* No invented text, no repeated loops seen on any clip. Mandarin function-word choices differ ("周"/"礼拜", "就"/"这个") on official wavs; either may be right.
* English casing: ONNX emits ALL CAPS, MLX emits all lower case (its detokenizer lower-cases); neither punctuates. Numbers stayed as the engine wrote them (digits vs Chinese numerals were not altered by tidy).

## Text tidy ("整理大小写与标点")

Deterministic rules in `src/mynah/tidy.py`, applied to FireRed output only (never to the Qwen fallback), no model, no network. Default ON for FireRed engines; `mynah models tidy on|off [--json]`, `tidy_text` in `models list --json`. User terms: `~/.mynah/tidy_terms.txt` (one spelling per line).

* Measured on the 23 clips x 3 FireRed outputs: all changed (final punctuation added); ALL-CAPS words (>=2 letters) in ONNX output **72 -> 1** (the remaining one is a kept acronym); every Chinese character, digit and letter is unchanged (verified by a content comparison that ignores case/punctuation).
* Example: `昨天是 MONDAY TODAY IS礼拜二 ...` -> `昨天是 Monday today is礼拜二 ... 星期三。`; lower-case MLX `monday` -> `Monday`.
* Limits: no commas are guessed inside Chinese; sentence breaks inside a long (>=8 word) English run are a heuristic (the spec example `TODAY IS TUESDAY THE DAY AFTER TOMORROW IS WEDNESDAY` -> `Today is Tuesday. The day after tomorrow is Wednesday.` works, but it can split wrongly); unknown proper nouns come out lower-case; English glued to Chinese mid-sentence is only re-cased, not capitalised. The app vocabulary is not reachable from the backend, so only the built-in list + the terms file are used.
* If rules prove too poor: sherpa-onnx ships a CT-Transformer zh+en punctuation model (OfflinePunctuation, ~70-280 MB) that would add commas and real sentence boundaries. Not added (new model + dependency) without a decision.

## Recommendation

**Keep ONNX as the advanced engine; keep the MLX code but do not promote it** (no first-run/UI prominence, not in the default pkg extras).

* On this audio neither FireRed build beats Qwen3-ASR (they are no closer to Qwen 1.7B than Qwen 0.6B is, and transliterate English terms), and Qwen 0.6B is 3-4x faster. The case for FireRed is Mandarin-heavy speech, not code-switching.
* MLX is ~1.5x faster than ONNX (0.12 vs 0.18) and runs on the GPU, but costs a 4.6 GB download (3.7x), ~5 GB RAM (vs 2.9 GB resident), a `transformers` bump in the lockfile, and it reproduces the quiet-clip empty-output failure raw. ONNX is 1.2 GB, 12 MB of runtime, no lockfile movement.
* If Gin wants only one: ONNX. If speed on long dictation matters more than disk/RAM: MLX is a legitimate choice and works end to end (`models use fireredasr2-aed-mlx`).
