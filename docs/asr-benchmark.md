# Public ASR benchmark (v1)

A fixed, reproducible accuracy benchmark for Mynah's ASR models built from **public test sets**,
weighted toward what Gin actually dictates: Mandarin with English technical terms, and meetings.
It complements Gin's own recordings (TASK-215 "Correct" capture), it does not replace them.

* Harness: `scripts/asr_eval.py` (`fetch` / `bench` / `report`). Metric code is shared with the
  TASK-211 study (`scripts/asr_quant_experiment.py`).
* Manifest (committed): `bench/asr-bench-v1.jsonl`, one row per item: id, subset, source,
  source utterance id, session, cut start/end, duration, overlap seconds, sha256 of the cut WAV and
  sha256 of the reference text. **No audio and no transcripts are in the repo.**
* Source list (committed): `bench/asr-bench-v1.sources.json`: URLs, pinned HF revisions,
  licences, the sha256 of every downloaded file, utterances and hours per subset.
* Audio and references live outside the repo, on the benchmark machine (`~/asr-bench/data` on
  oxford). They are not redistributed, so the ShareAlike terms of the CC BY-SA sets never apply.

## Composition

| slice | subset | source | licence | items | hours | metric |
|---|---|---|---|---|---|---|
| A code-switching | `cs_ascend` | ASCEND test + validation (`CAiRE/ASCEND`), Hong Kong zh–en conversation | CC-BY-SA-4.0 | 2,445 | 1.84 | MER |
| A | `cs_yodas` | CS-YODAS-zh `clean/test` (`georgechang8/code_switch_yodas_zh`), YouTube zh–en talks, 5 videos, **caption references** | CC-BY-3.0 | 3,802 | 2.19 | MER |
| B meetings | `mtg_ali_near` | AliMeeting Test (OpenSLR 119), headset near-field | CC-BY-SA-4.0 | 2,513 | 2.01 | CER |
| B | `mtg_ali_far` | AliMeeting Test, far-field array channel 0 | CC-BY-SA-4.0 | 1,995 | 1.51 | CER |
| B | `mtg_aishell4` | AISHELL-4 test (OpenSLR 111), far-field array channel 0 | CC-BY-SA-4.0 | 865 | 1.02 | CER |
| B | `long_ali` | AliMeeting Test, 2 whole sessions far-field ch0, recording path | CC-BY-SA-4.0 | 2 | 1.09 | CER |
| C read Mandarin | `read_aishell1` | AISHELL-1 test, 20 speakers (OpenSLR 33 `data_aishell.tgz`, streamed; only the test speakers kept) | Apache-2.0 | 710 | 1.00 | CER |
| C | `read_fleurs` | FLEURS `cmn_hans_cn` test (`google/fleurs`) | CC-BY-4.0 | 311 | 1.00 | CER |
| D English | `en_libri_clean` | LibriSpeech test-clean (OpenSLR 12) | CC-BY-4.0 | 250 | 0.50 | WER |
| D | `en_libri_other` | LibriSpeech test-other | CC-BY-4.0 | 268 | 0.50 | WER |

**Total: 13,161 items, 12.66 h** (short items 11.57 h; 76% of the hours are code-switching or meetings).

All licences allow commercial evaluation. Excluded for licence reasons (non-commercial or
agreement-only): WenetSpeech, TALCS, KeSpeech, CS-Dialogue, MagicData-RAMC, the ASRU 2019 CS
test set, SEAME (paid LDC), NTUML2021 (no licence stated). Common Voice zh-CN (CC0) and AMI
(English meetings) are allowed but left out of v1: Common Voice needs a Mozilla Data Collective
account and a 23 GB tarball, and Gin's meetings are Mandarin.

**Known gap:** there is no permissively licensed test set of *mainland* Mandarin with English
technical terms. ASCEND is Hong Kong speech and CS-YODAS has caption references from only five
videos (report it apart from ASCEND). Gin's own corrected recordings (TASK-215) are meant to fill
this slice.

### How items were picked (deterministic)

Each utterance gets `key = sha1("mynah-bench-v1:" + source + ":" + utt_id)`; utterances are taken
in key order until the subset's hour budget is reached. Adding utterances to a source later never
reshuffles the ones already picked, and nothing depends on file order.

* ASCEND and CS-YODAS: every utterance with a non-empty reference.
* AliMeeting Test (20 sessions): the sessions are ordered by key; the first 2 are the long-form
  sessions, the remaining 18 alternate near-field / far-field, so the three pools never share a
  session. Near-field takes 2.0 h and far-field 1.5 h, an **equal share from every session**.
  v1 picked long-form `R8008_M8015` and `R8009_M8022` (31.6 + 33.6 min).
* AISHELL-4 test: 1.0 h, an equal share from each of its 20 sessions.
* Meeting segments are the TextGrid intervals between 0.3 and 30 s. Overlapped segments are kept
  and tagged with the seconds another speaker talks during them, so the meeting CER is also
  reported split into clean / overlapped segments.
* AISHELL-1 and FLEURS: 1.0 h each; LibriSpeech: 0.5 h each of test-clean and test-other.

## Scoring

The TASK-211 token metric: NFKC, lower-case, punctuation and `[...]` / `<...>` annotation markers
dropped (AISHELL-4 `<sil>`/`<%>`, ASCEND `[UNK]`), then single CJK characters + Latin/digit words.
The corpus-level token edit rate is **CER** on the Chinese subsets, **WER** on LibriSpeech and
**MER** on the code-switching subsets. For ASCEND and CS-YODAS both sides go through OpenCC `t2s`
first (both contain traditional characters). "Overall" is the edit rate pooled over every short
item (it weights subsets by their token count, so meetings dominate); "mean of subsets" is the
plain average. LibriSpeech references are upper-case and unpunctuated; the metric ignores both.

Known limits of the metric (they hit every model alike, so comparisons hold, but absolute numbers
are pessimistic):

* **No number normalisation.** A reference "2021年10月21日" against an output "二零二一年十月二十一日"
  counts every character. CS-YODAS captions use digits a lot; AliMeeting and AISHELL write numbers
  in characters.
* **Caption references** (CS-YODAS) are not verbatim; 11 test rows with an empty caption are skipped.
* Filler words (嗯, 呃, 啊) are in the meeting references; a model that drops them pays for it.

Also reported per subset:

* **empty**: no tokens in the output while the reference has some.
* **loops**: repetition / hallucination: output longer than 2× the reference + 10 tokens, or a
  highly compressible output (zlib ratio > 2.4, ≥ 20 tokens, 1.5× the reference), or one n-gram
  (n ≤ 6) repeated back to back over ≥ 12 tokens and 4+ tokens more than in the reference.
* **English-term recall** (code-switching subsets): of the Latin words in the references, the
  share that also appear in the output (multiset intersection).
* **RTF** (seconds of compute per second of audio) and the Metal peak.

## How the models are run

`bench` runs each model in its own fresh subprocess, the way Mynah's dictation engine runs it:
`Session(dtype=float16)`, the repo's `fp16_decode` (TASK-212) and `silence_guard` installed (taken
from the repo's `src/`, not the installed package), `context=""`, language auto-detected,
`HF_HUB_OFFLINE=1`, one warm-up transcription on the main thread before timing. Results are
appended per item, so an interrupted run resumes. The long-form sessions then go through
`RecordingPipeline` (ASR + `Qwen3-ForcedAligner-0.6B`, speakers off; the session text is the
segments joined) in a second fresh subprocess and are scored as one session-level CER, ignoring
speakers. Memory pressure is checked before each model.

## Rerun

On the benchmark Mac (here: oxford, Mac mini M4 16 GB):

```bash
cd ~/Repo/mynah && git pull
# 1) data (~17 GB transferred, peak disk ~10 GB, final ~1.4 GB); stops below 8 GB free
uv run --no-project --python 3.12 --with pyarrow \
    python -I scripts/asr_eval.py fetch --data ~/asr-bench/data
# 2) pause the Mynah service first (it holds models in memory), restore it afterwards
launchctl bootout gui/$(id -u)/ai.mynah.supervisor
/usr/local/mynah/python/bin/python3 -I scripts/asr_eval.py bench \
    --data ~/asr-bench/data --out ~/asr-bench/results \
    --model 1.7b-fp16=Qwen/Qwen3-ASR-1.7B --model 1.7b-q8=$HOME/.cache/mynah-asr-quant/1.7b-q8 \
    --model 0.6b-fp16=Qwen/Qwen3-ASR-0.6B --model 0.6b-q8=$HOME/.cache/mynah-asr-quant/0.6b-q8
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/ai.mynah.supervisor.plist
# 3) score (OpenCC for the t2s step)
uv run --no-project --python 3.12 --with opencc-python-reimplemented \
    python -I scripts/asr_eval.py report --data ~/asr-bench/data --out ~/asr-bench/results \
    --pair 1.7b-fp16:1.7b-q8 --pair 0.6b-fp16:0.6b-q8
```

`fetch` downloads each source into its own fresh directory, reads archives member by member (never
extracts or executes anything from them), checks every reference against the manifest's sha256
(a mismatch stops the build) and every WAV hash (a mismatch is only a warning: another ffmpeg may
resample a few samples differently). `--select` rebuilds the manifest; only for a new version.
`bench --limit 5 --no-long` is a quick smoke test.

## Results (2026-11-15/16, oxford)

Mac mini **M4, 16 GB**, bundled `/usr/local/mynah/python` (`mlx-qwen3-asr` 0.3.5, `mlx` 0.32.0),
harness from backend main `202a7d3`. The Mynah supervisor was paused for the run (memory free
84% at the start) and restored afterwards. Every model ran all 13,161 items, `fp16_decode` and
`silence_guard` active in every worker, 0 worker errors. Raw per-item output and
`summary.md`/`summary.json` stay on oxford in `~/asr-bench/results/` (not committed; aggregate
numbers only here).

Models: `1.7b-fp16` / `0.6b-fp16` = `Qwen/Qwen3-ASR-1.7B` / `-0.6B` as shipped, run in fp16;
`1.7b-q8` = oxford `~/.cache/mynah-asr-quant/1.7b-q8` (tensor-identical to the TASK-210 build);
`0.6b-q8` = oxford `~/.cache/mynah-asr-quant/0.6b-q8` (TASK-211 study build: 8-bit affine g64,
every Linear/Embedding, tied `lm_head` not stored; same recipe as TASK-213, but not checked
tensor for tensor against the Sheffield TASK-213 build).

| subset | metric | hours | 0.6b-fp16 | 0.6b-q8 | 1.7b-fp16 | 1.7b-q8 |
|---|---|---|---|---|---|---|
| cs_ascend | MER | 1.84 | 12.25% | 12.27% | 11.59% | 11.66% |
| cs_yodas | MER | 2.19 | 22.18% | 22.18% | 21.71% | 21.74% |
| mtg_ali_near | CER | 2.01 | 6.31% | 6.33% | 5.90% | 5.95% |
| mtg_ali_far | CER | 1.51 | 23.31% | 23.27% | 22.64% | 22.64% |
| mtg_aishell4 | CER | 1.02 | 16.43% | 16.43% | 14.98% | 14.90% |
| long_ali (2 sessions, recording path) | CER | 1.09 | 15.05% | 15.13% | 14.38% | 14.74% |
| read_aishell1 | CER | 1.00 | 1.93% | 1.96% | 1.55% | 1.55% |
| read_fleurs | CER | 1.00 | 4.55% | 4.38% | 4.01% | 4.01% |
| en_libri_clean | WER | 0.50 | 2.55% | 2.59% | 2.26% | 2.26% |
| en_libri_other | WER | 0.50 | 4.15% | 4.17% | 3.39% | 3.33% |
| slice A code-switching | pooled | | 18.39% | 18.40% | 17.84% | 17.89% |
| slice B meetings (short) | pooled | | 14.14% | 14.14% | 13.43% | 13.44% |
| slice C read Mandarin | pooled | | 3.27% | 3.20% | 2.81% | 2.81% |
| slice D English | pooled | | 3.36% | 3.39% | 2.83% | 2.80% |
| **overall, short items** | pooled | | **13.71%** | **13.71%** | **13.11%** | **13.12%** |
| overall, mean of subsets | macro | | 10.41% | 10.40% | 9.78% | 9.78% |

| model | RTF short items | RTF long-form | Metal peak short | Metal peak long-form (+ aligner) | empty | loops | EN-term recall ASCEND / CS-YODAS |
|---|---|---|---|---|---|---|---|
| 0.6b-fp16 | 0.097 | 0.079 | 2.58 GiB | 5.17 GiB | 69 | 5 | 79.0% / 47.5% |
| 0.6b-q8 | 0.058 | 0.055 | 1.12 GiB | 4.21 GiB | 73 | 5 | 79.0% / 47.3% |
| 1.7b-fp16 | 0.234 | 0.159 | 5.35 GiB | 7.80 GiB | 51 | 3 | 81.2% / 49.8% |
| 1.7b-q8 | 0.120 | 0.101 | 2.45 GiB | 5.45 GiB | 57 | 3 | 81.2% / 49.4% |

Meetings split by overlap (CER on clean / overlapped segments), 1.7b-fp16: AliMeeting near
3.77% / 6.77%, far 5.14% / 33.80%, AISHELL-4 10.18% / 28.81%. The far-field error is almost all
overlapped speech; the other models show the same pattern.

8-bit vs fp16, same model (token-level text comparison over all 13,161 items):

* **1.7B: 318 items differ (2.4%), token disagreement 0.41%**; by subset ASCEND 60, CS-YODAS 64,
  AliMeeting near 43 / far 97, AISHELL-4 41, FLEURS 2, LibriSpeech 3 + 6, long-form 2, AISHELL-1 0.
  Error rates move by at most ±0.08 points on the short subsets; long-form +0.36 points
  (2 sessions). Script flips (Chinese or mixed output in one, English-only in the other): 10, in
  both directions, mostly one-word fillers (嗯 / Um).
* **0.6B: 394 items differ (3.0%), token disagreement 0.46%**; the error rates match fp16 within
  ±0.17 points (FLEURS 8-bit is better), long-form +0.08. Script flips: 11, both directions
  (`cs_ascend/test_00606` is the ASCEND clip that TASK-211 saw turn into English; on this run it is
  fp16 that keeps the Chinese and 8-bit that turns it into English).
* For reference, 0.6B vs 1.7B fp16: 3,941 items differ, token disagreement 5.65%.

What this says (benchmark only; Gin's own speech is still the deciding check):

* 8-bit costs no measurable accuracy for either model on 11.6 h of short items.
* On this M4 16 GB, **8-bit is about 2x faster than fp16 even with the fp16 decode fix**
  (1.7B RTF 0.234 -> 0.120, 0.6B 0.097 -> 0.058) and needs about half the Metal memory
  (1.7B 5.35 -> 2.45 GiB).
* 1.7B beats 0.6B by 0.6 points pooled (0.4-1.5 points per subset); the gap is largest on
  AISHELL-4 and LibriSpeech test-other.
* Code-switching remains the weakest slice: about 80% of ASCEND's English words are recognised.
  CS-YODAS is worse (about 50%), partly because its caption references misspell or translate the
  English (e.g. `pc 的这个马斯克尔`, `点这个 nex`).
