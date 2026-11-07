# Qwen3-ASR quantization: bf16 vs 8-bit vs 4-bit (TASK-193)

Measured 2026-11-08 on a **Mac mini M4, 16 GB** (macOS 26.7.2), which matches the 8–16 GB target Macs. Everything ran locally and nothing left the machine.
This is research only. The service, the model registry, the mirror and `~/.mynah` were not changed.
Harness: `scripts/asr_quant_experiment.py`. Raw JSON is outside the repo in `~/.cache/mynah-asr-quant/results-public*/`; every number below is copied from those files.

**Phase A** (this document) uses public clips that come with reference transcripts. **Phase B**, on Gin's own recordings, has not been run yet (see the end of this document).

## Facts (verified)

| | |
|---|---|
| Runtime | bundled `/usr/local/mynah/python` with `mlx-qwen3-asr` 0.3.5 and `mlx` 0.32.0, run with `-I`; nothing was installed into it |
| Source weights | `Qwen/Qwen3-ASR-0.6B` @`5eb1441` (one `model.safetensors`, 1,876,091,704 B) and `Qwen/Qwen3-ASR-1.7B` @`7278e1e` (2 shards, 4,698,521,512 B). Both are stored as bf16, and **the service loads them as fp16** (`_engine_serve --dtype float16`), so the "bf16" rows are the shipped behaviour |
| Conversion | upstream `nn.quantize` (affine) with group size 64, applied to the model as loaded in fp16. Unquantized tensors stay fp16. The tied `lm_head` is not stored twice, because the loader re-ties it from `embed_tokens` |
| Loading | the **unchanged upstream loader** loads every variant. It finds `.scales`, reads `quantization_config.json`, and quantizes only the modules that have scales. The mixed checkpoint (4-bit decoder, fp16 encoder) loads and runs end to end |
| Modules quantized | 0.6B: 308 for `q8`/`q4`, 197 for `q4dec`. 1.7B: 344 / 197. None were skipped (every input dim is divisible by 64) |
| Comparable published weights | `mlx-community/Qwen3-ASR-{0.6B,1.7B}-4bit` are 708,236,945 B / 1,603,081,617 B. That is within 1 KB of our `q4dec`, so **their "4bit" keeps the audio encoder unquantized**. Their 8-bit (1,006,229,426 / 2,463,307,541 B) is larger than our `q8`, so their encoder is probably unquantized there too. They are mlx-audio conversions, Apache-2.0. Whether `mlx_qwen3_asr` can load them has **not** been tested (nothing was downloaded) |

Variants (per model):

* `bf16`: the original weights, run in fp16 the way the service runs them.
* `q8`: 8-bit, every Linear and Embedding (encoder and decoder).
* `q4`: 4-bit, every Linear and Embedding.
* `q4dec`: 4-bit text decoder and `lm_head`; the audio encoder stays fp16.

## Clips (Phase A)

There are 47 unique public clips, 334.5 s of audio including 3 quiet copies. 38 clips have reference transcripts (779 reference tokens).

| source | licence | clips | ref tokens | what it is |
|---|---|---|---|---|
| AISHELL-1 test, via HF mirror `AudioLLMs/aishell_1_zh_test` | Apache-2.0 (AISHELL-1) | 10 | 155 | read Mandarin news. Partly quiet: peaks 0.05–0.43, 5 of the 10 below 0.12 |
| ASCEND test (`CAiRE/ASCEND`) | CC-BY-SA-4.0 | 8 zh + 12 mixed | 186 + 242 | spontaneous Hong Kong university conversations: Mandarin, and Mandarin–English code-switching |
| LibriSpeech test-clean (`openslr/librispeech_asr`) | CC-BY-4.0 | 8 | 196 | read English |
| sherpa-onnx test wavs (FireRed + paraformer repos) | Apache-2.0 (repos) | 9 | no refs | the FireRed comparison's official wavs: code-switching, Sichuan/Tianjin/Henan dialect, 8 kHz. Disagreement only |
| quiet copies (made in-process) | – | 3 | (same refs) | `ascend-mix-0009`, `aishell-zh-0692` and `libri-en-0004` scaled to peak 0.04, the level of Gin's quietest clips |

The 4 clips in the `streaming-zipformer-bilingual` repo are byte-identical to the FireRed repo's `0–3.wav`. They were dropped after the run; the script now skips identical files. Downloads went into their own folder, came in through the HF datasets-server row API (about 10 MB in total), and nothing in them was executed.

**Metric.** Text is NFKC-normalised and lower-cased. Punctuation, spaces and reference markers such as ASCEND's `[UNK]` are dropped. It is then split into tokens: single CJK characters plus Latin/digit words. The token edit rate is therefore CER on Chinese, WER on English and MER on mixed text, computed corpus-level. Against references it is an **error rate**; between variants it is **disagreement, not accuracy**.

## Results

### Size, memory, speed

**Speed** is in seconds of compute per second of speech, the median of 2 passes, after a main-thread warm-up on the first clip.

The two speed columns:
* *shipped path*: the code exactly as the service runs it.
* *fp16 fix*: the same model with one research patch (`--fp16-activations`, explained below). The patch changed **no text in any variant**: 0 exact-string differences across 50 clips × 8 variants.

| variant | weights on disk | vs bf16 | load s | Metal active after load | Metal peak, load | Metal peak, inference (shipped / fix) | speed, shipped path | speed, fp16 fix | empty |
|---|---|---|---|---|---|---|---|---|---|
| 0.6b-bf16 | 1,876,091,704 B (1.88 GB) | – | 1.0 | 1.88 GB | 3.75 GB | 3.51 / 2.68 GB | 0.257 | **0.072** | 0/50 |
| 0.6b-q8 | 835,619,443 B (0.84 GB) | −55% | 0.5 | 0.84 GB | 0.84 GB | 1.25 / 1.11 GB | 0.049 | 0.044 | 0/50 |
| 0.6b-q4 | 446,622,042 B (0.45 GB) | −76% | 0.4 | 0.45 GB | 0.45 GB | 0.86 / 0.72 GB | 0.038 | 0.030 | 0/50 |
| 0.6b-q4dec | 708,236,151 B (0.71 GB) | −62% | 0.5 | 0.71 GB | 0.71 GB | 1.50 / 1.50 GB | 0.043 | 0.035 | 0/50 |
| 1.7b-bf16 | 4,698,521,512 B (4.70 GB) | – | 3.3 | 4.70 GB | **9.40 GB** | 7.18 / 5.70 GB | 0.806 | **0.178** | 0/50 |
| 1.7b-q8 | 2,169,903,401 B (2.17 GB) | −54% | 1.1 | 2.17 GB | 2.17 GB | 2.72 / 2.49 GB | 0.142 | 0.103 | 0/50 |
| 1.7b-q4 | 1,153,176,430 B (1.15 GB) | −75% | 0.7 | 1.15 GB | 1.15 GB | 1.70 / 1.47 GB | 0.092 | 0.068 | 0/50 |
| 1.7b-q4dec | 1,603,080,671 B (1.60 GB) | −66% | 0.8 | 1.60 GB | 1.60 GB | 2.60 / 2.60 GB | 0.096 | 0.075 | 0/50 |

* Each variant directory also holds about 4.5 MB of tokenizer and config files.
* The six converted variants take 6.92 GB in `~/.cache/mynah-asr-quant/`.
* **Load-time peak:** the bf16 checkpoints briefly hold both the bf16 tensors and the fp16 copy, so loading 1.7B peaks at **9.4 GB of Metal memory** on a 16 GB Mac. Quantized checkpoints load at exactly their file size.
* **RSS is not reported:** under this machine's swap pressure it was unreliable (1.7B bf16 read 0.41 GB RSS with 4.7 GB of Metal memory active). The Metal numbers from `mx.get_*_memory` are the reliable ones.
* **Why `q4dec` peaks higher than `q8` at inference** (likely): its fp16 encoder is upcast too, because the encoder stream itself runs in float32 (see the next section). The fix below only casts the encoder's *output*, so this peak does not change.

### The fp16-activation finding

The speed gap between `bf16` and the quantized variants on the shipped path (5–6×) is mostly **not** caused by quantization:

1. In `mlx-qwen3-asr` 0.3.5 the audio encoder returns **float32** even when the model runs in fp16. The cause is its sinusoidal position table (`_pe`): it is float32, and as a private attribute the load-time dtype cast skips it.
2. The prefill therefore runs in float32, the KV cache is allocated in float32, and every decode step stays in float32. Traced on one clip: 2,829 of 2,869 Linear calls got float32 input against fp16 weights.
3. So every unquantized Linear upcasts its whole weight matrix on every token. A synthetic fp16 decode step reaches 85 GB/s (10 ms), but the real 0.6B decode step took about 50 ms.
4. Quantized layers barely pay this cost, because `quantized_matmul` reads the packed weights whatever the activation dtype.

Casting the encoder output back to fp16, one line, makes bf16 **3.6× faster (0.6B) and 4.5× faster (1.7B)**. It gives byte-identical text on this clip set and lowers the bf16 inference peak by 0.8–1.5 GB. Measured fairly, with the fix on both sides, quantization buys about **1.6–1.7× (8-bit)** and **2.4–2.6× (4-bit)** in speed. That is roughly the weight-byte ratio, as expected for bandwidth-bound decoding.

This deserves its own task: a Mynah in-place patch alongside `silence_guard` / `diarize_device`, an upstream issue, or both. It is independent of any model swap.

### Accuracy against references

Corpus error rate. The number in brackets is the count of reference tokens.

| variant | AISHELL-1 zh read (CER) | ASCEND zh spontaneous (CER) | ASCEND zh–en mixed (MER) | LibriSpeech en (WER) | all refs |
|---|---|---|---|---|---|
| 0.6b-bf16 | 1.3% (155) | 7.0% (186) | 18.6% (242) | 3.1% (196) | 8.5% (779) |
| 0.6b-q8 | 1.3% | 7.0% | 22.3% | 3.1% | 9.6% |
| 0.6b-q4 | 1.9% | 7.5% | 24.0% | 4.6% | 10.8% |
| 0.6b-q4dec | 2.6% | 7.5% | 19.4% | 4.1% | 9.4% |
| 1.7b-bf16 | 0.6% | 7.5% | 16.5% | 2.6% | 7.7% |
| 1.7b-q8 | 0.6% | 7.5% | 16.5% | 2.6% | 7.7% |
| 1.7b-q4 | 0.6% | 6.5% | 14.9% | 3.6% | 7.2% |
| 1.7b-q4dec | 0.6% | 7.0% | 14.9% | 3.6% | 7.3% |

### Disagreement with bf16

All 50 clips, including the ones without references. This is not accuracy.

| variant | vs own bf16 | vs 1.7b-bf16 | clips changed vs own bf16 |
|---|---|---|---|
| 0.6b-bf16 | – | 2.9% | – |
| 0.6b-q8 | 1.6% | 4.1% | 2 |
| 0.6b-q4 | 4.8% | 6.4% | 21 |
| 0.6b-q4dec | 3.0% | 4.7% | 18 |
| 1.7b-q8 | **0.0%** | 0.0% | **0** (one comma differs: `sherpa-fire-3-sichuan`) |
| 1.7b-q4 | 1.9% | 1.9% | 14 |
| 1.7b-q4dec | 1.5% | 1.5% | 10 |

**How big a difference is real.** The set is small: one ASCEND mixed clip of about 20 tokens can move that column by 4 points. Differences of 1–2 points in a single column are noise. The useful signal is in the "clips changed" counts and in *what* changed (next section). For example, 1.7B `q4` reading 7.2% against bf16's 7.7% does not mean 4-bit is more accurate.

## Failure modes seen

* **Language flip on code-switching (0.6B only).** On `ascend-mix-0606` (reference: "然后…高高三是我最胖的时候because I呃do not go out…"):
  * `0.6b-q8` **translated the Chinese half into English**: "Then, but but but, high high school, at that time, because I, um, do not walk around…". This one clip is the entire 18.6% → 22.3% MER jump.
  * `q4dec` started the same way ("Then, not not look.") and then returned to Chinese.
  * Both 1.7B quantized variants kept the bf16 1.7B text on this clip, apart from a filler/punctuation change in `q4`/`q4dec`.
* **English terms in code-switching.**
  * `1.7b-q4`: "always" became "OS" (`sherpa-fire-1`).
  * `0.6b-q4dec`: dropped "Games" ("奥林匹克 Games" became "奥林匹克") and wrote "Opinion" for "opportunity". bf16 0.6B had written "不听" there, so both were already wrong.
* **Rare words in English.** 4-bit variants: "deigned" → "deined", "hidalgo" → "hidalgos" / "hacendal". `0.6b-q4dec`: "Hawkeye" → "Hawkey".
* **Mandarin.** Mostly function words and fillers (就说/就是, 该/得, 管儿/管). `0.6b-q4dec` dropped a character ("不利于" → "不利") and garbled a name ("续小女儿" → "旭祥女儿"); AISHELL CER went from 1.3% to 2.6%.
* **Quiet input: no effect.** Every quiet copy (peak 0.04) gave **exactly the same text as its original** in all 8 variants. AISHELL, whose clips include 5 naturally quiet ones (peaks 0.05–0.12), is the best-scored subset. This matches CLAUDE.md #5 (the model is nearly level-invariant). Caveat: a scaled copy keeps its signal-to-noise ratio, while a really quiet recording also has a higher noise floor. Phase B on Gin's real quiet clips is the real test.
* **No empty outputs, no repetition loops** in any variant (0/50 empty; no length or compression-ratio outliers except the 0.6B flip clip).
* **Metric artefacts, not errors.** "U.S.T" vs the reference "UST" counts as 3 token errors. ASCEND references are spoken-style ("呃") and use [UNK] for unclear speech.

## Measurement conditions (read before quoting speeds)

* **The Mynah service was running throughout:** engines on :8765 and :18766, relay on :8766, launchd supervisor. It was never stopped or restarted. Its engines were mostly swapped or compressed out (about 25 MB RSS each).
* **Memory was already under strain:** swap use was 4.4 GB at the start and up to about 14.6 GB during the 1.7B work; the compressor held about 7.7 GB.
* **Pressure readings:**
  * The macOS pressure level was **WARN** when conversion started.
  * There was **one brief CRITICAL reading** between the 0.6B `q8` and `q4` conversions. The script waited, and it recovered in under 10 s.
  * Every benchmark subprocess started and ended at NORMAL (free 61–84%).
* **Background downloads:** the models were re-downloaded in the background after a cache clean-up. 0.6B was converted while the 1.7B download was still running. All downloads (including qwen3.5-4b, the aligner and pyannote) showed as cached before the benchmark started at 07:19.
* **The shipped-path 1.7B bf16 speed (0.806) is the most pressure-sensitive number.** Its 9.4 GB load peak pushes this 16 GB Mac hard. With the fp16 fix it was 0.178. The FireRed doc measured 0.114 for the same model on a faster Mac.
* **One model per fresh subprocess**, with `HF_HUB_OFFLINE=1` and memory pressure checked before each variant.

## Recommendation

1. **First, separately from quantization: fix the float32 decode (fp16-activation finding).** It is the biggest speed win: 3.6–4.5× on today's bf16 models, with no text change on this set and about 1 GB less inference memory. It needs no model swap, no download and no registry change. Proposed as its own task: an in-place patch like `silence_guard`, plus an upstream report.
2. **`1.7b-q8` looks safe to ship.**
   * Text was identical to bf16 on all 50 clips (one comma differs).
   * Disk 4.70 → 2.17 GB.
   * Load peak 9.4 → 2.2 GB, inference peak 5.7–7.2 → 2.5–2.7 GB.
   * 1.7× faster even after the fp16 fix.

   On a 16 GB Mac this matters most for the meeting engine.
3. **`1.7b-q4` / `1.7b-q4dec` are a promising candidate for dictation, pending Phase B.**
   * At 1.15–1.60 GB they are **smaller than today's 0.6B bf16 (1.88 GB)**.
   * They are about as fast once both have the fp16 fix (0.068–0.075 vs 0.072).
   * Against references they score better than or equal to 0.6B bf16 on every column except English WER (7.2–7.3% vs 8.5% overall).
   * Cost: 10–14 clips change against bf16 1.7B, including one lost English term ("always" → "OS").

   If Phase B on Gin's code-switching recordings holds up, "1.7B 4-bit for dictation" could replace "0.6B bf16" outright. `q4dec` (the same layout as mlx-community's "4bit") changed fewer clips than `q4` (10 vs 14) for 0.45 GB more.
4. **`0.6b-q8`: probably acceptable, but not yet.** It changed only 2 of 50 clips, but one of them was the language flip (it translated Chinese into English), which is exactly the failure that would hurt Gin's use case. Check it on Phase B before shipping.
5. **`0.6b-q4` / `0.6b-q4dec`: not recommended.** They show measurable degradation on every subset (overall 8.5% → 9.4–10.8%; 18–21 clips changed). And 1.7B 4-bit is a better use of the same disk.

### What a swap would touch (when Gin decides)

* **Registry** (`src/mynah/models/registry.py`):
  * a new `hf_repo` (or a new model id), `quant` (`8bit`/`4bit`) and `attribution`;
  * `approx_bytes` must stay ≥ the real download: the app's progress poll and the downloader's "present above 0.5×" rule depend on it. Measured sizes are listed above.
* **Where the weights come from:**
  * *mlx-community repos*: the credit is "upstream quantization", and `notices._modifications` already handles a non-fp16 `quant`. But their 8-bit is a different layout from what was measured here, and compatibility with `mlx_qwen3_asr` must be tested first.
  * *Our own conversion* (`scripts/asr_quant_experiment.py convert`): it would need a published repo or a mirror-only tarball. `notices._modifications` currently says "No modification to the weights by Mynah", which would become **false**. Apache-2.0 §4(b) requires stating that Mynah quantized the weights.
* **Mirror:** `scripts/pack_mirror.py` packs a new `models--…` cache directory, and the mirror `manifest.json` needs new sha256 / size entries.
* **Consumers:**
  * `supervisor/instance.py` passes `hf_repo` as `--model`;
  * `meetings/flow.py` and `recording_pipeline.py` look models up by `hf_repo`;
  * `config.toml` instances reference the model id.
* **Existing installs:** the old bf16 cache stays on disk unless it is removed.
* **The `--dtype float16` engine flag** has no effect on quantized layers, and the unquantized tensors of these checkpoints are already fp16.

## Phase B (prepared, not run)

On Sheffield, or after copying recordings here, using any folder of wav/m4a/etc. files:

```bash
PY="/usr/local/mynah/python/bin/python3 -I"
$PY scripts/asr_quant_experiment.py convert                     # once per machine, ~6.9 GB
$PY scripts/asr_quant_experiment.py bench --clips ~/asr-clips --out ~/asr-quant-results \
    --drafts ~/asr-clips-refs --repeat 2                        # add --fp16-activations for the fixed path
# hand-correct ~/asr-clips-refs/*.txt (drafts are bf16 1.7B; existing files are never overwritten), then:
$PY scripts/asr_quant_experiment.py report --out ~/asr-quant-results --refs ~/asr-clips-refs
```

On Sheffield the default HF cache must already hold both Qwen3-ASR models, because the script never downloads. Phase B should put the most weight on the code-switching clips and the 5–6 real quiet clips from the FireRed comparison.

## Reproduce Phase A

```bash
PY="/usr/local/mynah/python/bin/python3 -I"
$PY scripts/asr_quant_experiment.py convert
for flag in "" "--fp16-activations"; do
  $PY scripts/asr_quant_experiment.py bench --clips ~/.cache/mynah-asr-quant/public/clips \
    --refs ~/.cache/mynah-asr-quant/public/refs --out ~/.cache/mynah-asr-quant/results-public${flag:+-fp16act} \
    --quiet ascend-mix-0009 --quiet aishell-zh-0692 --quiet libri-en-0004 --repeat 2 $flag
done
```

The clip folder's `manifest.json` records the source row and licence of every clip. The fetch scripts were throwaway: they used the HF datasets-server `rows` API with the row indices in the manifest.
