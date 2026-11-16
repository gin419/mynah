"""Recording pipeline: punctuated sentences with times and speakers (TASK-182.04).

Built on TASK-182.01's GO spike (DECISIONS §23, ``scripts/spike_recording_pipeline.py``).

One ASR pass over the whole file (``Session.transcribe`` with timestamps and the
punctuated chunk texts), pyannote run separately on the same audio, then a pure
Python re-projection:

* The forced aligner's tokens are the chunk text's letters and numbers, in order
  (``ForcedAlignTextProcessor.tokenize_text``), so each token is found again in
  the punctuated chunk text and takes the punctuation that follows it back.
* Segments are cut at sentence ends (。！？!?… and an English ". ").
* Each sentence gets the majority speaker of its words; a word's speaker is the
  pyannote turn it overlaps most (upstream ``diarize_word_segments``).

Every aligned word is kept. Today's ``--diarize`` builds its text per pyannote
turn and silently drops the words that fall between turns (9.8% of 01.m4a);
here the text comes from the chunk text itself, so nothing can fall out.

What it survives:

* **No speaker weights / no pyannote.** A RuntimeError from pipeline init (the
  gated weights missing under ``HF_HUB_OFFLINE``), an ImportError, any other
  error while loading the speaker model (a torch dylib that won't load, a
  torchaudio API pyannote expects), or a failed diarization all give the same
  segments with ``speaker=None`` and ``speakers=False``. Never an exception
  (TASK-064 ①).
* **Japanese / Korean.** Their timestamps need the ``[aligner]`` extra, which
  the .pkg never ships (soynlp is GPL-3.0, DECISIONS §14). When the aligner's
  RuntimeError comes from that missing tokenizer it becomes
  :class:`RecordingUnavailable` naming the language; any other aligner error
  (e.g. its weights failing to load) is raised as it is. That happens when the
  language was forced or the file starts in it; a later chunk detected as
  Japanese / Korean keeps its text with the chunk's times instead.
* **No aligner weights.** Checked before any work (:func:`aligner_missing`):
  :class:`RecordingUnavailable` with code ``aligner_missing`` naming
  ``qwen3-aligner``, never the offline-cache error upstream would raise after
  the first chunk under ``HF_HUB_OFFLINE`` (TASK-182.09).
* **Cancel.** Checked on every upstream ``chunk_completed`` progress event:
  :class:`Cancelled` at the next chunk boundary; during the speaker step,
  between two pyannote batches (its ``hook``).
* **No context.** There is no context / prompt / vocabulary parameter anywhere;
  every ASR call is sent ``context=""`` (SPEC decision 2, the 29:42
  hallucination).

Speaker counts go through upstream's own ``validate_diarization_config`` (what
``Session.transcribe`` uses); only the values are added to its messages.

Command line (writes JSON with the segments and the elapsed seconds)::

    python -m mynah.recording_pipeline AUDIO -o OUT.json [--require-speakers]

Known limits: sentence ends are found from punctuation only. Text the ASR does not
punctuate (Thai, music, noise) is cut at the first chunk boundary after
``MAX_UNPUNCTUATED_SEC`` instead. English abbreviations outside ``_ABBREVIATIONS``
and an ASCII quote right after a sentence end (``好的。"下一个"``) can still be
cut wrongly.
"""
from __future__ import annotations

import sys
import threading
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

SAMPLE_RATE = 16_000
# The registry id whose weights this pipeline loads when no --model is named.
DEFAULT_MODEL_ID = "qwen3-asr-1.7b"
DEFAULT_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"


def default_model() -> str:
    """The repo to load when no model is named: whatever the registry's
    Accurate model serves on this Mac (TASK-210) — Mynah's 8-bit build when
    it is whole, else the earlier fp16 build an older Mynah downloaded, else
    the 8-bit name (so a load error names the weights to fetch). The 8-bit
    build exists only on Mynah's mirror, so it is loaded with the hub offline:
    nobody else's repo of that name may stand in for it."""
    import os

    from . import paths
    from .models import registry, serving_repo

    spec = registry.get(DEFAULT_MODEL_ID)
    repo = serving_repo(spec, paths.default_hf_home())
    if spec.mirror_only and repo == spec.hf_repo:
        os.environ["HF_HUB_OFFLINE"] = "1"
    return repo

SENTENCE_END = frozenset("。！？!?…")
CLOSERS = frozenset("”’」』）》】〕)\"'")
_ASCII_QUOTES = frozenset("\"'")
# English words whose full stop never ends a sentence (lower case). Dotted ones
# ("U.S.", "e.g.") are caught by their inner dot.
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs",
                            "fig", "approx"})
_OPENERS = frozenset("“‘「『《【〔")
CJK_LANGS = frozenset({"chinese", "zh", "zh-cn", "zh-tw", "cantonese", "yue",
                       "japanese", "ja", "jp", "korean", "ko", "kr"})
# Languages whose aligner tokenizer lives in the [aligner] extra (never shipped).
_EXTRA_ALIGNER_LANGS = {"japanese": "Japanese", "ja": "Japanese", "jp": "Japanese",
                        "korean": "Korean", "ko": "Korean", "kr": "Korean"}

# Optional cut where the speaker changes mid-sentence: both runs at least this long.
SPEAKER_CUT_MIN_TOKENS = 8
SPEAKER_CUT_MIN_SEC = 2.0
# Text without sentence punctuation is cut at the first chunk end past this length.
MAX_UNPUNCTUATED_SEC = 30.0

# Why ``speakers`` is False (``RecordingResult.speakers_note``).
NOTE_NO_PYANNOTE = "pyannote_not_installed"
NOTE_NO_WEIGHTS = "speaker_model_unavailable"
NOTE_DIARIZE_FAILED = "diarization_failed"
NOTE_MODEL_FAILED = "speaker_model_failed"  # loading it raised something else
NOTE_NO_SPEECH = "no_speech"  # nothing was said, so pyannote never ran


# Why a recording is unavailable (``RecordingUnavailable.code``): a stable code the
# endpoint passes on as the 422's ``reason``.
UNAVAILABLE_LANGUAGE = "language"
# The timestamp aligner's weights are not on this Mac (TASK-182.09). Checked
# before any work: engines run with HF_HUB_OFFLINE=1, so loading it would
# otherwise fail as an offline-cache error after the first chunk (a 500).
UNAVAILABLE_ALIGNER = "aligner_missing"
ALIGNER_MODEL_ID = "qwen3-aligner"  # its registry id, what `mynah models` calls it


class RecordingUnavailable(Exception):
    """This recording cannot be transcribed on this install (e.g. Japanese).

    ``code`` says why (``UNAVAILABLE_*``); ``language`` is the language at fault,
    or None when the cause is not a language. Pass ``message`` for a cause other
    than a language; ``reason`` is detail appended to the message."""

    def __init__(self, language: Optional[str], reason: str = "", *,
                 code: str = UNAVAILABLE_LANGUAGE, message: Optional[str] = None):
        self.language = language
        self.code = code
        msg = message or (f"Recordings in {language} aren't available: their word "
                          "timings need a tokenizer this install doesn't include.")
        super().__init__(f"{msg} ({reason})" if reason else msg)


class Cancelled(Exception):
    """The run was stopped through its cancel event, at a chunk boundary (or
    between two pyannote batches during the speaker step)."""

    # Read by diarize_device's GPU->CPU retry, which must never retry a cancel.
    mynah_cancelled = True


def _cancel_in_chain(exc: Optional[BaseException]) -> Optional[Cancelled]:
    """The Cancelled behind ``exc`` (upstream wraps pyannote errors), if any."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, Cancelled):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    speaker: Optional[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RecordingResult:
    segments: list[Segment]
    language: str
    speakers: bool
    speakers_note: Optional[str] = None
    duration_sec: float = 0.0
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "speakers": self.speakers,
            "speakers_note": self.speakers_note,
            "duration_sec": self.duration_sec,
            "segments": [s.to_dict() for s in self.segments],
            "stats": self.stats,
        }


def _log(msg: str) -> None:
    print(f"[mynah.recording] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- speakers
def speaker_config(min_speakers: int = 1, max_speakers: int = 8):
    """Upstream's own validation (as ``Session.transcribe`` runs it), with the values
    added to its message. Returns the upstream ``DiarizationConfig``."""
    from mlx_qwen3_asr.diarization import validate_diarization_config

    try:
        return validate_diarization_config(
            num_speakers=None, min_speakers=min_speakers, max_speakers=max_speakers)
    except ValueError as exc:
        raise ValueError(
            f"{exc} Got min_speakers={min_speakers}, max_speakers={max_speakers}.") from exc


def _default_speaker_pipeline() -> object:
    # Looked up at call time so diarize_device's MPS wrapper is the one used.
    from mlx_qwen3_asr import diarization

    return diarization._load_pyannote_pipeline()


def _infer_turns(audio_np, config, pipeline) -> list[dict]:
    from mlx_qwen3_asr import diarization

    return diarization.infer_speaker_turns(
        audio_np, sr=SAMPLE_RATE, config=config, _pipeline=pipeline)


def _label_words(words: list[dict], config, turns: Optional[list[dict]]) -> list[dict]:
    if not turns:
        return [{**w, "speaker": None} for w in words]
    from mlx_qwen3_asr.diarization import diarize_word_segments

    labeled, _ = diarize_word_segments(words, config=config, speaker_turns=turns)
    return labeled


def _speaker_for(start: float, end: float, turns: Optional[list[dict]]) -> Optional[str]:
    best, best_ov = None, 0.0
    for t in turns or []:
        ov = min(end, float(t["end"])) - max(start, float(t["start"]))
        if ov > best_ov:
            best, best_ov = str(t["speaker"]), ov
    return best


class _CancellableSpeakers:
    """The pyannote pipeline with a ``hook`` that raises :class:`Cancelled` once the
    cancel event is set. pyannote calls the hook after every segmentation and
    embedding batch, so a cancel during the speaker step (about 70 s on 01.m4a,
    about 170 s on two hours) frees the engine within one batch instead of when
    pyannote finishes (TASK-182.07)."""

    def __init__(self, inner: Any, cancel: threading.Event):
        self._inner = inner
        self._cancel = cancel

    def _hook(self, *args, **kwargs) -> None:
        if self._cancel.is_set():
            raise Cancelled("cancelled during speaker labels")

    def __call__(self, file, **kwargs):
        self._hook()
        try:
            return self._inner(file, hook=self._hook, **kwargs)
        except TypeError as exc:  # a pipeline without pyannote's hook parameter
            if "hook" not in str(exc):
                raise
            return self._inner(file, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


# --------------------------------------------------------------------------- aligner seam
class _RecordingAligner:
    """Wraps the forced aligner: remembers each call's text, language and word count
    (so words map back to their chunk exactly), and turns the [aligner]-extra
    RuntimeError for Japanese / Korean into RecordingUnavailable.

    That only fails the file when the language was forced, or when it is the
    language of the first chunk with words (upstream's own rule for the file's
    language). A later chunk detected as Japanese / Korean in a file that started
    in another language (a misdetection, or a few words of it) keeps its text
    without word times instead of failing the whole file late in a long one
    (TASK-182.07)."""

    def __init__(self, inner: Any, *, forced_language: bool = False):
        self._inner = inner
        self._forced = forced_language
        self.calls: list[tuple[str, str, int]] = []
        self.language_untimed = 0  # chunks kept without word times (see above)

    def align(self, audio, text, language):
        try:
            words = self._inner.align(audio, text, language)
        except RuntimeError as exc:
            name = _EXTRA_ALIGNER_LANGS.get(str(language or "").strip().lower())
            if name and _tokenizer_missing(str(text), str(language)):
                if self._forced or not self.calls:
                    raise RecordingUnavailable(name, str(exc)) from exc
                _log(f"chunk {len(self.calls) + 1} detected as {name}: kept without "
                     "word times (its tokenizer isn't installed)")
                self.language_untimed += 1
                words = []
            else:
                raise
        self.calls.append((str(text), str(language), len(words)))
        return words

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _tokenizer_missing(text: str, language: str) -> bool:
    """True when the aligner's tokenizer for ``language`` cannot run on this install
    (nagisa / soynlp missing), as opposed to the aligner itself failing."""
    try:
        _tokenize(text or "x", language)
    except (RuntimeError, ImportError):
        return True
    return False


def aligner_missing(aligner: Any) -> str:
    """Why the forced aligner behind ``aligner`` cannot load on this Mac, or "".

    Looks where upstream will: a local directory needs its config.json; a repo
    id Mynah manages (the registry's ``qwen3-aligner``) must be in the HF cache
    under the same rule `mynah models list` uses for ``present``, so the engine
    and the app agree on whether it is there. Never touches the network."""
    if getattr(aligner, "_backend", None) is not None:
        return ""  # already loaded: the weights are in memory
    model_path = getattr(aligner, "model_path", None)
    if not model_path:
        return ""  # not upstream's ForcedAligner (a test double): nothing to look at
    model_path = str(model_path)
    local = Path(model_path).expanduser()
    if local.exists():
        return "" if (local / "config.json").exists() else f"{local} has no config.json"
    from . import paths
    from .models import registry, status

    spec = next((m for m in registry.all_models() if m.hf_repo == model_path), None)
    if spec is None:
        return ""  # a repo Mynah does not manage: left to upstream
    hf = paths.default_hf_home()
    if status(spec, hf).present:
        return ""
    return f"{spec.hf_repo} is not in {hf / 'hub'}"


# --------------------------------------------------------------------------- re-projection
def _tokenize(text: str, language: str) -> list[str]:
    from mlx_qwen3_asr.forced_aligner import ForcedAlignTextProcessor

    return ForcedAlignTextProcessor.tokenize_text(text, language)


def _locate(text: str, tokens: list[str]) -> Optional[list[tuple[int, int]]]:
    """(start, end) of each token in ``text``. Tokens are the text's letters and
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
        if start is None:
            return None
        spans.append((start, pos))
    return spans


def _is_opener(ch: str) -> bool:
    return unicodedata.category(ch) in ("Ps", "Pi") or ch in _OPENERS


def _displays(text: str, spans: list[tuple[int, int]]) -> list[str]:
    """Each token's surface: the token plus the punctuation/space after it. Opening
    brackets and quotes go to the NEXT token. ``"".join(result) == text``."""
    out, carry = [], text[:spans[0][0]]
    for i, (s, e) in enumerate(spans):
        last = i + 1 == len(spans)
        gap = text[e:] if last else text[e:spans[i + 1][0]]
        cut = len(gap)
        while not last and cut > 0 and (
                _is_opener(gap[cut - 1])
                or (gap[cut - 1] in _ASCII_QUOTES and cut > 1 and gap[cut - 2].isspace())):
            cut -= 1
        out.append(carry + text[s:e] + gap[:cut])
        carry = gap[cut:]
    return out


def ends_sentence(disp: str, next_disp: Optional[str] = None) -> bool:
    """Does the token surface ``disp`` end a sentence? ``next_disp`` (the next
    token's surface, if known) decides an English full stop after a number."""
    t = disp.rstrip()
    while t and t[-1] in CLOSERS:
        t = t[:-1].rstrip()
    if not t:
        return False
    if t[-1] in SENTENCE_END:
        return True
    if t[-1] != "." or len(t) < 2 or not t[-2].isascii():
        return False
    if t[-2].isalpha():  # English full stop after a word ("ok." not "Mr." / "e.g.")
        word = t[:-1].split()[-1] if t[:-1].split() else ""
        return "." not in word and word.lower() not in _ABBREVIATIONS
    if t[-2].isdigit():  # "in 2020. Then" but not "3.5" or "No. 5"
        nxt = (next_disp or "").lstrip()
        return disp != disp.rstrip() and nxt[:1].isupper()
    return False


def chunk_words(chunks: list[dict], calls: list[tuple[str, str, int]],
                words: list[dict]) -> list[tuple[dict, Optional[str], list[dict]]]:
    """Pair each chunk with the aligner call (language) and the absolute-time words
    it produced. Upstream aligns chunks in order and appends each call's words to
    one flat list, so the per-call word counts slice that list exactly."""
    out, ci, wi = [], 0, 0
    for ch in chunks:
        text = str(ch.get("text") or "")
        if ci < len(calls) and calls[ci][0] == text:
            _, lang, n = calls[ci]
            out.append((ch, lang, words[wi:wi + n]))
            ci += 1
            wi += n
        else:  # not aligned (empty text, language unknown)
            out.append((ch, None, []))
    if wi != len(words):  # cannot happen with upstream's loop; keep every word anyway
        _log(f"{len(words) - wi} aligned word(s) did not map to a chunk; appended")
        if out:
            ch, lang, ws = out[-1]
            out[-1] = (ch, lang, ws + words[wi:])
    return out


def _chunk_items(ch: dict, lang: Optional[str], words: list[dict], default_lang: str,
                 turns: Optional[list[dict]], first: bool, st: Counter) -> list[dict]:
    text = str(ch.get("text") or "")
    c0 = float(ch.get("start", 0.0))
    c1 = float(ch.get("end", c0))
    if not text.strip():
        return []
    lang = lang or str(ch.get("language") or default_lang)
    space_lang = lang.lower() not in CJK_LANGS
    lead = "" if (first or not space_lang) else " "

    def word_item(w: dict, disp: str) -> dict:
        return {"disp": disp, "start": float(w["start"]), "end": float(w["end"]),
                "speaker": w.get("speaker"), "timed": True}

    if not words:
        st["chunks_unaligned"] += 1
        return [{"disp": lead + text, "start": c0, "end": c1,
                 "speaker": _speaker_for(c0, c1, turns), "timed": False,
                 "chunk_end": True}]
    toks = _tokenize(text, lang)
    spans = _locate(text, toks) if toks else None
    prefix = (spans is not None and len(words) <= len(toks)
              and all(str(w.get("text")) == toks[k] for k, w in enumerate(words)))
    if not prefix:
        # Words that don't match the text's tokens: keep every word's time and
        # speaker vote, and the chunk text whole (cut only after the chunk).
        st["chunks_unmatched"] += 1
        items = [word_item(w, "") for w in words]
        items[-1]["disp"] = lead + text
        items[-1]["chunk_end"] = True
        return items
    disps = _displays(text, spans)
    disps[0] = lead + disps[0]
    last_end = float(words[-1]["end"])
    items = []
    for k, disp in enumerate(disps):
        if k < len(words):
            items.append(word_item(words[k], disp))
        else:  # upstream drops a tail when timestamps run out: text kept, untimed,
            # placed after the last timed word (never back at the chunk start)
            st["tokens_untimed"] += 1
            items.append({"disp": disp, "start": None, "end": None,
                          "speaker": _speaker_for(last_end, max(c1, last_end), turns),
                          "timed": False, "c0": last_end, "c1": max(c1, last_end)})
    items[-1]["chunk_end"] = True
    return items


def _sentence(cur: list[dict]) -> Optional[Segment]:
    text = "".join(it["disp"] for it in cur).strip()
    if not text:
        return None
    timed = [it for it in cur if it["timed"]]
    votes = Counter(it["speaker"] for it in timed if it["speaker"])
    dur: Counter = Counter()
    for it in timed:
        dur[it["speaker"]] += max(0.0, it["end"] - it["start"])
    if votes:
        # most words, then most time; a full tie goes to who spoke first
        speaker = max(votes, key=lambda s: (votes[s], round(dur[s], 3)))
    else:
        speaker = next((it["speaker"] for it in cur if it["speaker"]), None)
    starts = [it["start"] for it in cur if it["start"] is not None]
    ends = [it["end"] for it in cur if it["end"] is not None]
    start = min(starts) if starts else min(it.get("c0", 0.0) for it in cur)
    end = max(ends) if ends else max(it.get("c1", 0.0) for it in cur)
    return Segment(start=round(start, 3), end=round(max(end, start), 3),
                   text=text, speaker=speaker)


def _speaker_cuts(cur: list[dict]) -> list[int]:
    """Indices in ``cur`` where a new speaker run starts and both the run before and
    the run after hold >= SPEAKER_CUT_MIN_TOKENS timed words over >= SPEAKER_CUT_MIN_SEC."""
    runs: list[tuple[str, list[dict], int]] = []  # (speaker, timed items, first index)
    for i, it in enumerate(cur):
        if not (it["timed"] and it["speaker"]):
            continue
        if runs and runs[-1][0] == it["speaker"]:
            runs[-1][1].append(it)
        else:
            runs.append((it["speaker"], [it], i))

    def long(items: list[dict]) -> bool:
        return (len(items) >= SPEAKER_CUT_MIN_TOKENS
                and items[-1]["end"] - items[0]["start"] >= SPEAKER_CUT_MIN_SEC)

    return [runs[k][2] for k in range(1, len(runs)) if long(runs[k - 1][1]) and long(runs[k][1])]


def reproject(paired: list[tuple[dict, Optional[str], list[dict]]], *,
              language: str = "", turns: Optional[list[dict]] = None,
              split_on_speaker_change: bool = False) -> tuple[list[Segment], dict]:
    """Punctuated sentences from (chunk, aligner language, labeled words) triples.

    ``split_on_speaker_change`` (off by default) also cuts a sentence where the
    speaker changes with a long run on both sides (see DECISIONS for why it is off).
    """
    st: Counter = Counter()
    items: list[dict] = []
    for ch, lang, words in paired:
        items.extend(_chunk_items(ch, lang, words, language, turns, not items, st))
        st["words"] += len(words)
    segments: list[Segment] = []

    def emit(cur: list[dict]) -> None:
        bounds = [0, *(_speaker_cuts(cur) if split_on_speaker_change else []), len(cur)]
        if len(bounds) > 2:
            st["speaker_cuts"] += len(bounds) - 2
        for a, b in zip(bounds, bounds[1:]):
            seg = _sentence(cur[a:b])
            if seg:
                segments.append(seg)

    def too_long(cur: list[dict]) -> bool:
        starts = [x["start"] if x["start"] is not None else x.get("c0") for x in cur]
        ends = [x["end"] if x["end"] is not None else x.get("c1") for x in cur]
        starts = [v for v in starts if v is not None]
        ends = [v for v in ends if v is not None]
        return bool(starts and ends) and max(ends) - min(starts) > MAX_UNPUNCTUATED_SEC

    cur: list[dict] = []
    for i, it in enumerate(items):
        cur.append(it)
        nxt = items[i + 1]["disp"] if i + 1 < len(items) else None
        if ends_sentence(it["disp"], nxt):
            emit(cur)
            cur = []
        elif it.get("chunk_end") and too_long(cur):
            st["length_cuts"] += 1
            emit(cur)
            cur = []
    if cur:
        emit(cur)
    return segments, dict(st)


# --------------------------------------------------------------------------- pipeline
def _load_audio(audio: Any):
    from mlx_qwen3_asr.audio import load_audio_np

    return load_audio_np(audio, sr=SAMPLE_RATE)


class RecordingPipeline:
    """One recording at a time on a loaded ASR session and forced aligner.

    ``session`` is an upstream ``mlx_qwen3_asr.session.Session`` (or anything with
    its ``transcribe`` signature); ``aligner`` a ``ForcedAligner``. Use
    :meth:`load` to build both with Mynah's patches installed.
    """

    def __init__(self, session: Any, aligner: Any, *,
                 load_speaker_pipeline: Optional[Callable[[], object]] = None):
        self.session = session
        self.aligner = aligner
        self._load_speaker_pipeline = load_speaker_pipeline or _default_speaker_pipeline

    @classmethod
    def load(cls, model: str | None = None, *, aligner_model: str = DEFAULT_ALIGNER,
             dtype: str = "float16") -> "RecordingPipeline":
        import mlx.core as mx
        from mlx_qwen3_asr.forced_aligner import ForcedAligner
        from mlx_qwen3_asr.session import Session

        from .diarize_device import install as diarize_on_gpu
        from .fp16_decode import install as fp16_decode
        from .silence_guard import install as silence_guard

        diarize_on_gpu()  # pyannote on MPS (TASK-176)
        silence_guard()   # skip digitally silent chunks (TASK-177)
        fp16_decode()     # decoder in fp16, not float32 (TASK-212)
        dt = {"float16": mx.float16, "float32": mx.float32,
              "bfloat16": mx.bfloat16}.get(dtype, mx.float16)
        return cls(Session(model or default_model(), dtype=dt),
                   ForcedAligner(model_path=aligner_model, dtype=dt, backend="mlx"))

    def require_aligner(self) -> None:
        """Raise RecordingUnavailable (``UNAVAILABLE_ALIGNER``) when the aligner's
        weights are not on disk. Cheap (a cache-directory look), so the endpoint
        calls it again before a job waits its turn."""
        missing = aligner_missing(self.aligner)
        if missing:
            raise RecordingUnavailable(
                None, missing, code=UNAVAILABLE_ALIGNER,
                message=(f"Recordings need the timestamp aligner ({ALIGNER_MODEL_ID}), "
                         "which isn't downloaded on this Mac. Download it in Models, "
                         f"or run `mynah models download {ALIGNER_MODEL_ID}`."))

    def run(self, audio: Any, *, language: Optional[str] = None,
            min_speakers: int = 1, max_speakers: int = 8,
            cancel: Optional[threading.Event] = None,
            on_progress: Optional[Callable[[dict], None]] = None,
            split_on_speaker_change: bool = False) -> RecordingResult:
        """Transcribe ``audio`` (a path, or a 16 kHz mono float32 array).

        Raises ValueError (bad speaker counts, before any work), Cancelled,
        RecordingUnavailable (also before any work when the aligner's weights
        are missing). A missing speaker model is never an error.
        """
        config = speaker_config(min_speakers, max_speakers)
        self.require_aligner()
        watch_speakers = cancel is not None  # pyannote gets a cancel hook only then
        cancel = cancel or threading.Event()
        if cancel.is_set():
            raise Cancelled("cancelled before start")
        t0 = time.monotonic()
        clock: dict[str, float] = {}
        audio_np = _load_audio(audio)
        duration = float(len(audio_np) / SAMPLE_RATE)
        aligner = _RecordingAligner(self.aligner,
                                    forced_language=bool(str(language or "").strip()))

        def progress(ev: dict) -> None:
            if on_progress is not None:
                on_progress(ev)
            if ev.get("event") == "chunk_completed" and cancel.is_set():
                raise Cancelled(f"cancelled after chunk {ev.get('chunk_index')}"
                                f" of {ev.get('total_chunks')}")

        result = self.session.transcribe(
            audio_np, context="", language=language, return_timestamps=True,
            return_chunks=True, forced_aligner=aligner, on_progress=progress)
        clock["asr"] = time.monotonic() - t0
        if cancel.is_set():
            raise Cancelled("cancelled after listening")

        words = list(result.segments or [])
        chunks = list(result.chunks or [])
        if any(str(c.get("text") or "").strip() for c in chunks):
            if on_progress is not None:
                on_progress({"event": "speakers_started"})
            turns, note = self._speaker_turns(audio_np, config,
                                              cancel if watch_speakers else None)
        else:
            turns, note = None, NOTE_NO_SPEECH
        clock["speakers"] = time.monotonic() - t0 - clock["asr"]
        if cancel.is_set():
            raise Cancelled("cancelled after speaker labels")

        t1 = time.monotonic()
        labeled = _label_words(words, config, turns)
        paired = chunk_words(chunks, aligner.calls, labeled)
        segments, st = reproject(paired, language=str(result.language or ""), turns=turns,
                                 split_on_speaker_change=split_on_speaker_change)
        clock["reprojection"] = time.monotonic() - t1
        if on_progress is not None:
            on_progress({"event": "recording_completed", "segment_count": len(segments),
                         "speakers": bool(turns)})
        return RecordingResult(
            segments=segments, language=str(result.language or ""),
            speakers=bool(turns), speakers_note=None if turns else (note or NOTE_NO_SPEECH),
            duration_sec=round(duration, 3),
            stats={**st, "chunks": len(chunks),
                   **({"chunks_language_untimed": aligner.language_untimed}
                      if aligner.language_untimed else {}),
                   "speaker_turns": len(turns or []),
                   "seconds": {k: round(v, 3) for k, v in clock.items()}})

    def _speaker_turns(self, audio_np, config, cancel: Optional[threading.Event] = None,
                       ) -> tuple[Optional[list[dict]], Optional[str]]:
        """pyannote turns, or (None, why) — never raises for a missing speaker model.
        Raises Cancelled when ``cancel`` is set while pyannote runs (between batches)."""
        try:
            pipeline = self._load_speaker_pipeline()
        except ImportError as exc:
            _log(f"no speaker labels: pyannote not installed ({exc})")
            return None, NOTE_NO_PYANNOTE
        except RuntimeError as exc:  # gated weights missing (HF_HUB_OFFLINE), no token
            _log(f"no speaker labels: {exc}")
            return None, NOTE_NO_WEIGHTS
        except Exception as exc:  # noqa: BLE001 — OSError (torch dylib), AttributeError
            # (torchaudio API pyannote expects): the ASR work is already done; keep it
            _log(f"no speaker labels: speaker model failed to load ({exc!r})")
            return None, NOTE_MODEL_FAILED
        if cancel is not None:
            pipeline = _CancellableSpeakers(pipeline, cancel)
        try:
            return _infer_turns(audio_np, config, pipeline), None
        except Exception as exc:  # noqa: BLE001 — a recording never fails on speakers
            stopped = _cancel_in_chain(exc)
            if stopped is not None:
                raise stopped from None
            _log(f"no speaker labels: diarization failed ({exc!r})")
            return None, NOTE_DIARIZE_FAILED


# --------------------------------------------------------------------------- CLI
def _ensure_pyannote_token() -> None:
    """Same token source as ``mynah transcribe --diarize`` (config, then HF login)."""
    import os
    from pathlib import Path

    if os.environ.get("PYANNOTE_AUTH_TOKEN"):
        return
    tok = None
    try:
        from . import config as config_mod
        from .models import resolve_token

        tok = resolve_token(config_mod.load().diarization.token or None)
    except Exception:  # noqa: BLE001 — fall back to the HF login token
        p = Path.home() / ".cache" / "huggingface" / "token"
        tok = p.read_text(encoding="utf-8").strip() if p.exists() else None
    if tok:
        os.environ.setdefault("PYANNOTE_AUTH_TOKEN", tok)
        os.environ.setdefault("HF_TOKEN", tok)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    import json
    from pathlib import Path

    t_start = time.monotonic()
    p = argparse.ArgumentParser(
        prog="python -m mynah.recording_pipeline",
        description=("Transcribe a recording into punctuated sentences with times and "
                     "speakers, as JSON. Takes no hint or vocabulary, by design."))
    p.add_argument("audio", help="audio file (anything ffmpeg reads)")
    p.add_argument("-o", "--output", required=True, help="JSON file to write")
    p.add_argument("--model", default=None,
                   help="repo to load (default: what the registry's Accurate model serves here)")
    p.add_argument("--language", default=None, help="force a language (default: detect)")
    p.add_argument("--min-speakers", type=int, default=1)
    p.add_argument("--max-speakers", type=int, default=8)
    p.add_argument("--split-on-speaker-change", action="store_true",
                   help="also cut sentences where the speaker changes (off by default)")
    p.add_argument("--require-speakers", action="store_true",
                   help=("exit 4 (JSON still written) when no speaker labels came out, "
                         "e.g. the speaker model is missing; for timing runs"))
    args = p.parse_args(argv)

    # Refuse bad input before loading any model.
    try:
        speaker_config(args.min_speakers, args.max_speakers)
    except ValueError as exc:
        p.error(str(exc))
    audio = str(Path(args.audio).expanduser())
    if not Path(audio).is_file():
        p.error(f"no such audio file: {audio}")

    _ensure_pyannote_token()
    args.model = args.model or default_model()
    pipe = RecordingPipeline.load(args.model)
    t_loaded = time.monotonic()
    try:
        res = pipe.run(audio, language=args.language, min_speakers=args.min_speakers,
                       max_speakers=args.max_speakers,
                       split_on_speaker_change=args.split_on_speaker_change)
    except RecordingUnavailable as exc:
        print(f"recording unavailable: {exc}", file=sys.stderr)
        return 3
    t_done = time.monotonic()
    out = {"audio": audio, "model": args.model,
           "elapsed_sec": round(t_done - t_start, 2),
           "load_sec": round(t_loaded - t_start, 2),
           "run_sec": round(t_done - t_loaded, 2),
           **res.to_dict()}
    dst = Path(args.output).expanduser()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(dst), "elapsed_sec": out["elapsed_sec"],
                      "run_sec": out["run_sec"], "segments": len(res.segments),
                      "speakers": res.speakers, "speakers_note": res.speakers_note,
                      "duration_sec": res.duration_sec},
                     ensure_ascii=False), file=sys.stderr)
    if args.require_speakers and not res.speakers:
        print(f"no speaker labels ({res.speakers_note}); --require-speakers",
              file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
