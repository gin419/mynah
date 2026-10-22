"""Keep the context hint from being "transcribed" out of silence (TASK-177).

Qwen3-ASR takes the context string (``--context``, the HTTP ``prompt`` /
``context`` field; Mynah.app sends the user's vocabulary this way) as its
system prompt. On a chunk with no speech the decoder has nothing to anchor to
and reads the prompt back: the Cernet meeting transcribed with
``--context "塞尔网络"`` produced 113 chunks whose whole text was "塞尔网络。",
all in its near-silent tail.

``install()`` wraps upstream's per-chunk pipeline in place (site-packages is
untouched) with a cheap energy check on every chunk's waveform:

* **silent** — digital silence: nothing louder than ``SILENT_DB`` for more
  than ``SILENT_MAX_SEC`` (a muted mic, zero padding). The chunk is not decoded
  at all: no text, with or without context.
* **no clear speech** — less than ``SPEECH_MIN_SEC`` of frames that are both
  louder than ``SPEECH_ABS_DB`` and ``SPEECH_REL_DB`` above the chunk's own
  noise floor: if the decoded text contains a context term, the chunk is
  decoded again WITHOUT the context. If that unbiased reading backs the term
  up (it reads like the term, e.g. 赛尔网络 for 塞尔网络, or it has other words
  at the term's spot), the term was spoken and the hinted text stands;
  otherwise the unbiased reading is used — empty for silence, the real words
  for faint speech.
* **speech** — untouched. A context term that is actually spoken is kept.

Why the silent level is so low: the model barely cares about level (its
log-mel features are clamped relative to each chunk's own peak). The Cernet meeting
attenuated by 45 dB, speech peaking near -80 dBFS, still transcribes almost
word for word, so any "quiet = silence" level would drop real quiet
recordings. Below ``SILENT_DB`` only digital silence remains. Everything
audible is judged by the model itself: the re-decode without the hint.

Text is only ever dropped on that evidence: a result from a chunk with clear
speech is kept as is, and any other chunk is re-decoded, never blanked.

``MYNAH_SILENCE_GUARD=0`` (or ``off``/``false``/``no``) disables all of it.
"""
from __future__ import annotations

import contextvars
import difflib
import functools
import importlib
import os
import re
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

ENV_VAR = "MYNAH_SILENCE_GUARD"
SAMPLE_RATE = 16_000

# ---- thresholds: the only place they live --------------------------------------
FRAME_SEC = 0.03        # analysis frame (RMS per 30 ms)
SILENT_DB = -90.0       # frame RMS (dBFS) below which there is nothing at all...
SILENT_MAX_SEC = 0.1    # ...a chunk with no more than this above it is silent
SPEECH_ABS_DB = -50.0   # an "active" frame is louder than this...
SPEECH_REL_DB = 12.0    # ...and this far above the chunk's noise floor
FLOOR_PERCENTILE = 10   # noise floor = this percentile of the frame levels
SPEECH_MIN_SEC = 0.5    # this much active audio = clear speech
TERM_SIMILARITY = 0.5   # unbiased text this close to a term confirms it was spoken

SILENT, QUIET, SPEECH = "silent", "quiet", "speech"


def enabled() -> bool:
    raw = (os.environ.get(ENV_VAR) or "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _log(msg: str) -> None:
    print(f"[mynah.silence] {msg}", file=sys.stderr, flush=True)


# ---- audio evidence -------------------------------------------------------------
@dataclass(frozen=True)
class ChunkAudio:
    kind: str            # SILENT | QUIET | SPEECH
    active_sec: float    # seconds of clearly active frames
    loud_sec: float      # seconds of frames above SILENT_DB
    peak_db: float       # loudest frame (dBFS)


def frame_db(samples: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Per-frame RMS level in dBFS (one vectorised pass; ~1 ms per minute of audio)."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    fl = max(1, int(FRAME_SEC * sr))
    n = len(x) // fl
    if n == 0:
        if len(x) == 0:
            return np.full(1, -120.0, dtype=np.float32)
        n, fl = 1, len(x)
    f = x[: n * fl].reshape(n, fl)
    ms = np.mean(f * f, axis=1)
    ms = np.where(np.isfinite(ms), ms, 0.0)
    return (10.0 * np.log10(ms + 1e-12)).astype(np.float32)


def assess(samples: np.ndarray, sr: int = SAMPLE_RATE) -> ChunkAudio:
    db = frame_db(samples, sr)
    frame_sec = max(1, int(FRAME_SEC * sr)) / sr
    loud_sec = float(np.count_nonzero(db > SILENT_DB)) * frame_sec
    floor = float(np.percentile(db, FLOOR_PERCENTILE))
    thr = max(SPEECH_ABS_DB, floor + SPEECH_REL_DB)
    active_sec = float(np.count_nonzero(db > thr)) * frame_sec
    if loud_sec <= SILENT_MAX_SEC:
        kind = SILENT
    elif active_sec >= SPEECH_MIN_SEC:
        kind = SPEECH
    else:
        kind = QUIET
    return ChunkAudio(kind=kind, active_sec=active_sec, loud_sec=loud_sec,
                      peak_db=float(db.max()))


# ---- text evidence --------------------------------------------------------------
_SPLIT = re.compile(r"[\s,，、;；|/]+")
_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def context_terms(context: str) -> list[str]:
    """The vocabulary terms in a context string, longest first, normalised."""
    terms = {_norm(t) for t in _SPLIT.split(context or "")}
    return sorted((t for t in terms if t), key=len, reverse=True)


def _norm(text: str) -> str:
    return _NON_WORD.sub("", text or "").casefold()


def mentions_term(text: str, terms: list[str]) -> bool:
    """True when ``text`` (ignoring punctuation/space/case) contains a context term."""
    t = _norm(text)
    return bool(t) and any(term in t for term in terms)


def term_was_heard(hinted: str, plain: str, terms: list[str]) -> bool:
    """Does the context-free reading ``plain`` back up a term in ``hinted``?

    Yes when ``plain`` contains something that reads like a term (赛尔网络 for
    塞尔网络), or when it says *something else at the same spot*: the term's span
    in ``hinted`` is replaced, between matching words, by other words in
    ``plain`` (塞尔网络这些 → 三种东西). A term the hint merely added has nothing
    under it in ``plain`` — it aligns to a deletion, or there are no matching
    words around it at all.
    """
    p, h = _norm(plain), _norm(hinted)
    terms = [t for t in terms if t in h]  # only the terms actually in question
    if not p or not terms:
        return False
    for term in terms:
        n = len(term)
        for i in range(max(1, len(p) - n + 1)):
            if difflib.SequenceMatcher(None, p[i:i + n], term).ratio() >= TERM_SIMILARITY:
                return True
    spans = [(m.start(), m.end()) for term in terms for m in re.finditer(re.escape(term), h)]
    ops = difflib.SequenceMatcher(None, h, p, autojunk=False).get_opcodes()
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag != "replace" or j2 <= j1:
            continue
        anchored = any(0 <= x < len(ops) and ops[x][0] == "equal" and ops[x][2] - ops[x][1] >= 2
                       for x in (k - 1, k + 1))
        if anchored and any(min(i2, e) - max(i1, s) >= (e - s) / 2 for s, e in spans):
            return True
    return False


# ---- the upstream patch -----------------------------------------------------------
@dataclass
class _CallState:
    terms: list[str]
    tokenizer: Any                     # the real upstream tokenizer
    chunk: ChunkAudio | None = None    # evidence for the chunk being decoded
    prompt: tuple | None = None        # (n_audio_tokens, language) of that chunk
    skipped: int = 0
    redecoded: int = 0


# Set for the duration of one upstream ``_transcribe_loaded_components`` call
# (every Qwen3 path ends there: CLI, Session, the HTTP server). Outside it, the
# per-chunk hooks below are pure pass-throughs, so e.g. streaming is untouched.
_STATE: contextvars.ContextVar[_CallState | None] = contextvars.ContextVar(
    "mynah_silence_guard", default=None)

_UP: dict[str, Any] = {}  # original upstream callables, filled by install()


class _TokenizerProxy:
    """Delegates to the real tokenizer; remembers each chunk's prompt shape."""

    def __init__(self, real: Any, state: _CallState):
        self._real = real
        self._state = state

    def build_prompt_tokens(self, n_audio_tokens, language=None, context=""):
        self._state.prompt = (n_audio_tokens, language)
        return self._real.build_prompt_tokens(
            n_audio_tokens=n_audio_tokens, language=language, context=context)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _prompt_inputs(token_ids: list[int]):
    """(input_ids, position_ids) for a prompt — exactly as upstream builds them."""
    import mlx.core as mx

    input_ids = mx.array([token_ids])
    positions = mx.arange(input_ids.shape[1])[None, :]
    return input_ids, mx.stack([positions, positions, positions], axis=1)


# The guard must never fail a transcription: any error in it means "no opinion"
# and upstream's own result is used.
def _assess_or_none(audio, sr: int = SAMPLE_RATE) -> ChunkAudio | None:
    try:
        return assess(np.asarray(audio), sr)
    except Exception as exc:  # noqa: BLE001
        _log(f"could not assess chunk ({exc!r}); leaving it alone")
        return None


def _kind_or_none(audio, sr: int) -> str | None:
    a = _assess_or_none(audio, sr)
    return a.kind if a else None


def _wrap_components(orig):
    @functools.wraps(orig)
    def _transcribe_loaded_components(**kwargs):
        if not enabled() or _STATE.get() is not None or kwargs.get("tokenizer") is None:
            return orig(**kwargs)
        state = _CallState(terms=context_terms(kwargs.get("context") or ""),
                           tokenizer=kwargs["tokenizer"])
        kwargs["tokenizer"] = _TokenizerProxy(kwargs["tokenizer"], state)
        token = _STATE.set(state)
        try:
            return orig(**kwargs)
        finally:
            _STATE.reset(token)
            if state.skipped or state.redecoded:
                _log(f"skipped {state.skipped} silent chunk(s); "
                     f"re-decoded {state.redecoded} hint-term chunk(s) without context")

    _transcribe_loaded_components._mynah_wrapped = True  # type: ignore[attr-defined]
    return _transcribe_loaded_components


def _wrap_split(orig):
    @functools.wraps(orig)
    def split_audio_into_chunks(audio, *args, **kwargs):
        chunks = orig(audio, *args, **kwargs)
        state = _STATE.get()
        if state is None:
            return chunks
        try:
            sr = kwargs.get("sr", args[0] if args else SAMPLE_RATE)
            # Offsets travel with each chunk, so dropping one shifts nothing else.
            kept = [(c, off) for c, off in chunks if _kind_or_none(c, sr) != SILENT]
        except Exception as exc:  # noqa: BLE001 — e.g. upstream changed the chunk shape
            _log(f"could not screen chunks ({exc!r}); decoding all of them")
            return chunks
        state.skipped += len(chunks) - len(kept)
        return kept

    split_audio_into_chunks._mynah_wrapped = True  # type: ignore[attr-defined]
    return split_audio_into_chunks


def _wrap_features(orig):
    @functools.wraps(orig)
    def compute_features(audio, *args, **kwargs):
        state = _STATE.get()
        if state is not None:
            state.chunk = _assess_or_none(audio)
            state.prompt = None
        return orig(audio, *args, **kwargs)

    compute_features._mynah_wrapped = True  # type: ignore[attr-defined]
    return compute_features


def _wrap_generate(orig):
    @functools.wraps(orig)
    def generate(*args, **kwargs):
        out = orig(*args, **kwargs)
        state = _STATE.get()
        if (state is None or not state.terms or args or state.prompt is None
                or state.chunk is None or state.chunk.kind == SPEECH):
            return out
        try:
            return _second_opinion(orig, out, state, kwargs)
        except Exception as exc:  # noqa: BLE001
            _log(f"re-decode check failed ({exc!r}); keeping the hinted text")
            return out

    generate._mynah_wrapped = True  # type: ignore[attr-defined]
    return generate


def _second_opinion(orig, out, state: _CallState, kwargs: dict):
    """``out`` unless it mentions a term the context-free decode does not back up."""
    tokens = _UP["coerce"](out, kwargs.get("config")).tokens
    n_audio_tokens, language = state.prompt
    _, text = _UP["parse"](state.tokenizer.decode(tokens), user_language=language)
    if not mentions_term(text, state.terms):
        return out
    # A hint term in audio without clear speech: ask again with no hint.
    input_ids, position_ids = _prompt_inputs(state.tokenizer.build_prompt_tokens(
        n_audio_tokens=n_audio_tokens, language=language, context=""))
    state.redecoded += 1
    plain = orig(**{**kwargs, "input_ids": input_ids, "position_ids": position_ids})
    _, plain_text = _UP["parse"](
        state.tokenizer.decode(_UP["coerce"](plain, kwargs.get("config")).tokens),
        user_language=language)
    # The unbiased reading backs the term up: it was spoken, so the hint's
    # spelling stands. Otherwise the unbiased reading wins.
    return out if term_was_heard(text, plain_text, state.terms) else plain


def _patch(module: Any, name: str, wrapper) -> None:
    fn = getattr(module, name, None)
    if fn is not None and not getattr(fn, "_mynah_wrapped", False):
        setattr(module, name, wrapper(fn))


def install() -> bool:
    """Patch upstream Qwen3-ASR chunk decoding. Idempotent; False if unavailable."""
    try:
        # importlib: the package re-exports a *function* named ``transcribe``.
        tr = importlib.import_module("mlx_qwen3_asr.transcribe")
    except Exception:  # noqa: BLE001 — upstream missing => nothing to patch
        return False
    needed = ("_transcribe_loaded_components", "split_audio_into_chunks",
              "compute_features", "generate", "coerce_generation_result",
              "parse_asr_output")
    if not all(hasattr(tr, n) for n in needed):
        _log("upstream layout changed; silence guard not installed")
        return False
    _UP.setdefault("coerce", tr.coerce_generation_result)
    _UP.setdefault("parse", tr.parse_asr_output)
    _patch(tr, "split_audio_into_chunks", _wrap_split)
    _patch(tr, "compute_features", _wrap_features)
    _patch(tr, "generate", _wrap_generate)
    _patch(tr, "generate_speculative", _wrap_generate)
    _patch(tr, "_transcribe_loaded_components", _wrap_components)
    # session.py binds _transcribe_loaded_components by name at import time.
    try:
        session = importlib.import_module("mlx_qwen3_asr.session")
    except Exception:  # noqa: BLE001
        return True
    if hasattr(session, "_transcribe_loaded_components"):
        session._transcribe_loaded_components = tr._transcribe_loaded_components
    return True
