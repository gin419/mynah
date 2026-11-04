#!/usr/bin/env python3
"""Spike (TASK-182.01): punctuated, sentence-cut, speaker-labelled transcript.

Why: the diarizing path (`mynah transcribe --diarize`) loses all punctuation.
Upstream mlx_qwen3_asr runs ONE ASR pass, force-aligns each chunk's text to get
word times, runs pyannote, and labels every word with the speaker whose turn
overlaps it most. Punctuation dies in two places: the aligner keeps only
letters/numbers per token (`ForcedAlignTextProcessor.clean_token`), and
`build_speaker_segments_from_turns` cuts one segment per pyannote turn, so a
sentence splits wherever a turn boundary falls.

The punctuated chunk text still exists (`result.chunks[].text`). The aligner's
tokens are a deterministic function of that text (`tokenize_text`), and every
letter/number of the text belongs, in order, to exactly one token. So this
spike walks the chunk text, gives each aligned token back the punctuation that
follows it, cuts segments at sentence ends (。！？!?… and an English ". "), and
gives each sentence the speaker of the majority of its timed tokens.

Same work as the `--diarize` CLI (same model, aligner, pyannote on the GPU, the
silence guard), plus a pure-Python pass over the words. It sends NO hint or
vocabulary of any kind and has no option to (SPEC decision 2: Recordings never
send hints).

    /usr/local/mynah/python/bin/python3 scripts/spike_recording_pipeline.py \\
        ~/Desktop/01.m4a -o /tmp/spike-out/01.spike.json

`--from-json` re-runs only the re-projection on a saved
`mynah transcribe --diarize -f json` output (it carries `chunks` and the
speaker-labelled word `segments`), for iterating without an 8-minute run.

Output: {"segments": [{"start", "end", "speaker", "text"}, ...], "stats": {...}}.
This is a spike; whatever survives is built properly in TASK-182.04.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

T0 = time.time()

SENTENCE_END = set("。！？!?…")
CLOSERS = set("”’」』）》】〕)\"'")
CJK_LANGS = {"chinese", "zh", "zh-cn", "zh-tw", "cantonese", "yue",
             "japanese", "ja", "jp", "korean", "ko", "kr"}
ASCII_PUNCT = set(",.?!;:")
FULL_PUNCT = set("，。？！；：、")


# --------------------------------------------------------------------------- run
def _ensure_pyannote_token() -> None:
    """Same token source as `mynah transcribe --diarize` (config, then HF login)."""
    if os.environ.get("PYANNOTE_AUTH_TOKEN"):
        return
    tok = None
    try:
        from mynah import config as config_mod
        from mynah.models import resolve_token
        cfg = config_mod.load()
        tok = resolve_token(cfg.diarization.token or None)
    except Exception:  # noqa: BLE001 — fall back to the HF login token
        p = Path.home() / ".cache" / "huggingface" / "token"
        tok = p.read_text(encoding="utf-8").strip() if p.exists() else None
    if tok:
        os.environ.setdefault("PYANNOTE_AUTH_TOKEN", tok)
        os.environ.setdefault("HF_TOKEN", tok)


def run_pipeline(audio: str, model: str) -> dict:
    """One upstream transcribe(diarize=True) call, patched exactly like _diarize_cli."""
    _ensure_pyannote_token()
    from mynah.diarize_device import install as diarize_on_gpu
    from mynah.silence_guard import install as silence_guard
    diarize_on_gpu()   # pyannote on MPS (TASK-176)
    silence_guard()    # skip digitally silent chunks (TASK-177)

    import mlx.core as mx
    from mlx_qwen3_asr.forced_aligner import ForcedAligner
    from mlx_qwen3_asr.transcribe import transcribe

    stages: dict[str, float] = {"start": time.time()}

    def on_progress(ev: dict) -> None:  # stage clock: where the time goes
        name = ev.get("event")
        if name == "chunk_started" and ev.get("chunk_index") == 1:
            stages["first_chunk_started"] = time.time()
        elif name in ("chunks_prepared", "diarization_completed", "completed"):
            stages[name] = time.time()
        elif name == "chunk_completed":
            stages["last_chunk_completed"] = time.time()

    aligner = ForcedAligner(model_path="Qwen/Qwen3-ForcedAligner-0.6B",
                            dtype=mx.float16, backend="mlx")
    result = transcribe(
        audio=audio, model=model, return_timestamps=True, diarize=True,
        return_chunks=True, forced_aligner=aligner, dtype=mx.float16,
        on_progress=on_progress,
    )
    t0 = stages.pop("start")
    return {
        "stage_seconds": {k: round(v - t0, 2) for k, v in stages.items()},
        "language": result.language,
        "chunks": result.chunks or [],
        "segments": result.segments or [],
        "speaker_segments": result.speaker_segments or [],
    }


# --------------------------------------------------------------------------- re-projection
def _tokenize(text: str, lang: str) -> list[str]:
    from mlx_qwen3_asr.forced_aligner import ForcedAlignTextProcessor as P
    try:
        return P.tokenize_text(text, lang)
    except Exception:  # noqa: BLE001 — ja/ko optional deps missing
        return P.tokenize_space_lang(text)


def _locate(text: str, tokens: list[str]) -> list[tuple[int, int]] | None:
    """(start, end) of each token in `text`. Tokens are the text's letters and
    numbers in order, so a greedy left-to-right subsequence match is exact."""
    spans, pos = [], 0
    for tok in tokens:
        start = None
        for ch in tok:
            idx = text.find(ch, pos)
            if idx < 0:
                return None
            if start is None:
                start = idx
            pos = idx + 1
        spans.append((start, pos))
    return spans


def _is_opener(ch: str) -> bool:
    return unicodedata.category(ch) in ("Ps", "Pi") or ch in "“‘「『《【〔"


def _displays(text: str, spans: list[tuple[int, int]]) -> list[str]:
    """Each token's surface: the token plus the punctuation/space after it.
    Opening brackets/quotes go to the NEXT token. Concatenation == text."""
    out, carry = [], text[:spans[0][0]] if spans else ""
    for i, (s, e) in enumerate(spans):
        last = i + 1 == len(spans)
        gap = text[e:spans[i + 1][0]] if not last else text[e:]
        cut = len(gap)
        while not last and cut > 0 and _is_opener(gap[cut - 1]):
            cut -= 1
        out.append(carry + text[s:e] + gap[:cut])
        carry = gap[cut:]
    return out


def _ends_sentence(disp: str) -> bool:
    t = disp.rstrip()
    while t and t[-1] in CLOSERS:
        t = t[:-1]
    if not t:
        return False
    if t[-1] in SENTENCE_END:
        return True
    # English full stop: only when it closes a latin word ("ok." not "3.5").
    return t[-1] == "." and len(t) > 1 and t[-2].isalpha() and t[-2].isascii()


def _speaker_for(start: float, end: float, turns: list[dict]) -> str | None:
    best, best_ov = None, 0.0
    for t in turns:
        ov = min(end, float(t["end"])) - max(start, float(t["start"]))
        if ov > best_ov:
            best, best_ov = t["speaker"], ov
    return best


def reproject(data: dict) -> tuple[list[dict], dict]:
    chunks = [c for c in data.get("chunks") or [] if str(c.get("text", "")).strip()]
    words = data.get("segments") or []
    turns = data.get("speaker_segments") or []
    lang_default = str(data.get("language") or "")

    items: list[dict] = []          # one per aligned token (or unaligned chunk)
    wi = 0
    st = Counter()
    for ch in chunks:
        text = str(ch["text"])
        lang = str(ch.get("language") or lang_default)
        c0, c1 = float(ch["start"]), float(ch["end"])
        toks = _tokenize(text, lang)
        spans = _locate(text, toks) if toks else None
        # The aligner's words for this chunk are a prefix of `toks` (upstream
        # drops only a tail when timestamps run out) and lie inside the chunk.
        n = 0
        while (spans and wi + n < len(words) and n < len(toks)
               and str(words[wi + n].get("text")) == toks[n]
               and c0 - 1.0 <= float(words[wi + n]["start"]) <= c1 + 1.0):
            n += 1
        if not spans or n == 0:
            st["chunks_unaligned"] += 1
            items.append({"disp": text, "start": c0, "end": c1,
                          "speaker": _speaker_for(c0, c1, turns), "timed": False,
                          "c0": c0, "c1": c1})
            continue
        disps = _displays(text, spans)
        if lang.lower() not in CJK_LANGS and items:
            disps[0] = " " + disps[0]
        for k, disp in enumerate(disps):
            if k < n:
                w = words[wi + k]
                items.append({"disp": disp, "start": float(w["start"]), "end": float(w["end"]),
                              "speaker": w.get("speaker"), "timed": True, "c0": c0, "c1": c1})
            else:
                st["tokens_untimed"] += 1
                items.append({"disp": disp, "start": None, "end": None, "speaker": None,
                              "timed": False, "c0": c0, "c1": c1})
        wi += n
    st["words_unconsumed"] = len(words) - wi
    st["words_total"] = len(words)

    sentences: list[dict] = []
    cur: list[dict] = []

    def flush() -> None:
        if not cur:
            return
        timed = [it for it in cur if it["timed"]]
        votes = Counter(it["speaker"] for it in timed if it["speaker"])
        dur = Counter()
        for it in timed:
            dur[it["speaker"]] += max(0.0, it["end"] - it["start"])
        if votes:
            top = max(votes, key=lambda s: (votes[s], dur[s]))
            minority = 1.0 - votes[top] / sum(votes.values())
        else:
            spk = [it["speaker"] for it in cur if it["speaker"]]
            top, minority = (spk[0] if spk else None), 0.0
        starts = [it["start"] for it in cur if it["start"] is not None]
        ends = [it["end"] for it in cur if it["end"] is not None]
        sentences.append({
            "start": round(min(starts) if starts else cur[0]["c0"], 3),
            "end": round(max(ends) if ends else cur[-1]["c1"], 3),
            "speaker": top,
            "text": "".join(it["disp"] for it in cur).strip(),
            "_tokens": len(timed),
            "_minority": round(minority, 3),
            "_speakers": dict(votes),
        })
        cur.clear()

    for it in items:
        cur.append(it)
        if _ends_sentence(it["disp"]):
            flush()
    flush()
    sentences = [s for s in sentences if s["text"]]
    return sentences, dict(st)


def summarize(sentences: list[dict], st: dict, turn_segments: list[dict]) -> dict:
    text = "".join(s["text"] for s in sentences)
    lens = sorted(len(s["text"]) for s in sentences) or [0]
    mins = [s["_minority"] for s in sentences]
    big = [s for s in sentences if s["_tokens"] >= 5]

    def pct(p: float) -> int:
        return lens[min(len(lens) - 1, int(p * (len(lens) - 1)))]

    return {
        **st,
        "sentences": len(sentences),
        "sentences_ending_in_terminator": sum(_ends_sentence(s["text"]) for s in sentences),
        "sentence_chars_p50_p90_max": [pct(0.5), pct(0.9), lens[-1]],
        "sentences_multi_speaker": sum(m > 0 for m in mins),
        "sentences_minority_gt_10pct": sum(m > 0.10 for m in mins),
        "sentences_minority_gt_20pct": sum(m > 0.20 for m in mins),
        "sentences_minority_gt_30pct": sum(m > 0.30 for m in mins),
        "sentences_ge5_tokens": len(big),
        "sentences_ge5_tokens_minority_gt_30pct": sum(s["_minority"] > 0.30 for s in big),
        "punct_fullwidth": sum(c in FULL_PUNCT for c in text),
        "punct_ascii": sum(c in ASCII_PUNCT for c in text),
        "speakers": sorted({s["speaker"] for s in sentences if s["speaker"]}),
        "turn_segments_upstream": len(turn_segments),
    }


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="spike_recording_pipeline.py",
        description=("TASK-182.01 spike: transcribe + diarize an audio file and write "
                     "punctuated sentences, each with its majority speaker, as JSON. "
                     "Takes no hint or vocabulary input, by design (SPEC decision 2)."),
    )
    p.add_argument("audio", help="audio file (anything ffmpeg reads)")
    p.add_argument("-o", "--output", required=True, help="JSON file to write")
    p.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B",
                   help="ASR model (default: the meeting engine's Qwen/Qwen3-ASR-1.7B)")
    p.add_argument("--from-json", metavar="PATH", default=None,
                   help=("skip the models: re-project a saved "
                         "`mynah transcribe --diarize -f json` output instead"))
    args = p.parse_args(argv)

    t_run = time.time()
    if args.from_json:
        data = json.loads(Path(args.from_json).expanduser().read_text(encoding="utf-8"))
        mode = "from-json"
    else:
        data = run_pipeline(str(Path(args.audio).expanduser()), args.model)
        mode = "full"
    t_models = time.time()
    sentences, st = reproject(data)
    t_done = time.time()

    stats = summarize(sentences, st, data.get("speaker_segments") or [])
    stats["seconds_models"] = round(t_models - t_run, 2)
    if data.get("stage_seconds"):
        stats["stage_seconds_since_models_start"] = data["stage_seconds"]
    stats["seconds_reprojection"] = round(t_done - t_models, 3)
    out = {
        "audio": str(Path(args.audio).expanduser()),
        "mode": mode,
        "model": args.model,
        "language": data.get("language"),
        "wall_time_sec": round(t_done - T0, 2),
        "stats": stats,
        "segments": [{k: s[k] for k in ("start", "end", "speaker", "text")} for s in sentences],
        "segment_diagnostics": [{k: s[k] for k in ("_tokens", "_minority", "_speakers")}
                                for s in sentences],
    }
    if mode == "full":  # keep the raw upstream result for later comparison
        out["upstream"] = data
    dst = Path(args.output).expanduser()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(dst), "wall_time_sec": out["wall_time_sec"], **stats},
                     ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
