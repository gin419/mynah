"""Recording pipeline (TASK-182.04): punctuated sentences with times and speakers.

The seam: the REAL upstream ``Session.transcribe`` -> ``_transcribe_loaded_components``
chunk loop runs (progress events, per-chunk prompt building, aligner calls with
chunk offsets, chunk items), with only the model faked: chunking, features, the
audio tower, ``generate`` and the tokenizer's decode are scripted per chunk. The
aligner tokenizes with upstream's real ``ForcedAlignTextProcessor`` and gives each
token a scripted time. pyannote is a callable returning turns, fed through
upstream's real ``infer_speaker_turns`` / ``diarize_word_segments``. Everything
of ours (projection, sentence cutting, majority speaker, degrade paths) is real.
"""
from __future__ import annotations

import inspect
import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
tr = pytest.importorskip("mlx_qwen3_asr.transcribe")
from mlx_qwen3_asr import diarization as up_diar  # noqa: E402
from mlx_qwen3_asr.forced_aligner import AlignedWord, ForcedAlignTextProcessor  # noqa: E402
from mlx_qwen3_asr.session import Session  # noqa: E402

from mynah import recording_pipeline as rp  # noqa: E402

SR = 16_000
STEP = 0.5  # fake aligner: token k of a chunk spans [k*STEP, k*STEP + 0.4] in the chunk


class FakeEngine:
    """Scripted model under the real upstream chunk loop."""

    def __init__(self, chunks: list[tuple[float, str, str]]):
        # (duration_sec, language, text) per chunk
        self.chunks = chunks
        self.contexts: list[str] = []      # context of every per-chunk ASR prompt
        self.generated = 0
        self.align_calls: list[tuple[str, str]] = []

    def audio(self) -> np.ndarray:
        n = int(sum(d for d, _, _ in self.chunks) * SR)
        return (np.random.default_rng(0).standard_normal(n) * 0.1).astype(np.float32)

    # --- patched upstream callables
    def split(self, audio, *args, **kwargs):
        out, off = [], 0.0
        for dur, _, _ in self.chunks:
            a, b = int(off * SR), int((off + dur) * SR)
            out.append((audio[a:b], off))
            off += dur
        return out

    def features(self, audio, *args, **kwargs):
        mel = SimpleNamespace(astype=lambda dtype: mel)
        return mel, None

    def generate(self, *args, **kwargs):
        self.generated += 1
        return [(self.generated - 1) % len(self.chunks)]  # token id = chunk index

    # --- fake tokenizer / model
    def build_prompt_tokens(self, n_audio_tokens, language=None, context=""):
        self.contexts.append(context)
        return [1, 2, 3]

    def decode(self, tokens):
        _, lang, text = self.chunks[tokens[0]]
        return f"language {lang}<asr_text>{text}"

    def session(self) -> Session:
        s = object.__new__(Session)
        s.dtype = mx.float16
        s.model_id = "fake"
        s.config = None
        s.model = SimpleNamespace(
            audio_tower=lambda mel, lens: (SimpleNamespace(shape=(1, 4)), None),
            config=SimpleNamespace(support_languages=[]))
        s.tokenizer = SimpleNamespace(build_prompt_tokens=self.build_prompt_tokens,
                                      decode=self.decode)
        return s


class FakeAligner:
    """Upstream's real tokenizer; scripted times. ``drop_tail`` mimics upstream's
    parse_timestamp_ms running out of timestamps."""

    def __init__(self, engine: FakeEngine, drop_tail: int = 0):
        self.engine = engine
        self.drop_tail = drop_tail

    def align(self, audio, text, language):
        self.engine.align_calls.append((text, language))
        words = ForcedAlignTextProcessor.tokenize_text(text, language)
        if self.drop_tail:
            words = words[:-self.drop_tail]
        return [AlignedWord(text=w, start_time=round(k * STEP, 3),
                            end_time=round(k * STEP + 0.4, 3)) for k, w in enumerate(words)]


class FakePyannote:
    def __init__(self, turns: list[tuple[str, float, float]]):
        self.turns = turns
        self.calls: list[dict] = []

    def __call__(self, audio_input, **kwargs):
        self.calls.append(kwargs)
        return [{"speaker": s, "start": a, "end": b} for s, a, b in self.turns]


@pytest.fixture
def make(monkeypatch):
    """make(chunks, turns=None, loader=None, drop_tail=0) -> (pipeline, engine, pyannote)."""
    monkeypatch.setenv("MYNAH_SILENCE_GUARD", "0")

    def _make(chunks, turns=None, loader=None, drop_tail=0):
        eng = FakeEngine(chunks)
        monkeypatch.setattr(tr, "split_audio_into_chunks", eng.split)
        monkeypatch.setattr(tr, "compute_features", eng.features)
        monkeypatch.setattr(tr, "generate", eng.generate)
        pya = FakePyannote(turns or [])
        pipe = rp.RecordingPipeline(eng.session(), FakeAligner(eng, drop_tail),
                                    load_speaker_pipeline=loader or (lambda: pya))
        return pipe, eng, pya

    return _make


def clean(text: str) -> str:
    return "".join(ForcedAlignTextProcessor.clean_token(c) for c in text)


# Two people, two chunks; the middle sentence runs across the chunk boundary.
# chunk 0 tokens: 好的我们开始吧 k0-6 (0.0-3.4 s) | 今天先看预算然后看进度 k7-17 (3.5-8.9 s)
# chunk 1 tokens: 和风险 (10.0-11.4 s) | 我同意 (11.5-12.9 s)
TWO_SPEAKERS = [
    (10.0, "Chinese", "好的，我们开始吧。今天先看预算，然后看进度"),
    (10.0, "Chinese", "和风险。我同意。"),
]
# alice owns sentence 1 and the first two words of sentence 2; bob the other 12.
TURNS = [("alice", 0.0, 4.45), ("bob", 4.45, 11.45), ("alice", 11.45, 13.0)]


def segs(result):
    return [(s.start, s.end, s.text, s.speaker) for s in result.segments]


# ---------------------------------------------------------------- AC 1: sentences + speakers
def test_whole_sentences_fullwidth_punctuation_majority_speaker(make):
    pipe, eng, _ = make(TWO_SPEAKERS, TURNS)
    res = pipe.run(eng.audio())
    assert segs(res) == [
        (0.0, 3.4, "好的，我们开始吧。", "SPEAKER_00"),
        (3.5, 11.4, "今天先看预算，然后看进度和风险。", "SPEAKER_01"),  # 12 bob vs 2 alice
        (11.5, 12.9, "我同意。", "SPEAKER_00"),
    ]
    assert res.speakers is True and res.speakers_note is None
    assert res.language == "Chinese"
    text = "".join(s.text for s in res.segments)
    assert not set(text) & set(",.?!;:")  # the chunk text's full-width marks, no ASCII
    assert all(rp.ends_sentence(s.text) for s in res.segments)


def test_every_aligned_word_is_kept_even_between_pyannote_turns(make):
    # Gaps between turns (4.0-6.0 s, 8.0-11.5 s) hold 9 of the 24 aligned words.
    turns = [("alice", 0.0, 4.0), ("bob", 6.0, 8.0), ("alice", 11.5, 13.0)]
    pipe, eng, _ = make(TWO_SPEAKERS, turns)
    res = pipe.run(eng.audio())

    aligned = [w for text, lang in eng.align_calls
               for w in ForcedAlignTextProcessor.tokenize_text(text, lang)]
    assert len(aligned) == 24
    assert clean("".join(s.text for s in res.segments)) == "".join(aligned)
    assert all(s.speaker for s in res.segments)  # gap words still get a speaker

    # Today's --diarize text (one segment per turn) loses exactly those gap words.
    offs = [0.0, 10.0]
    words = [{"text": w, "start": offs[c] + k * STEP, "end": offs[c] + k * STEP + 0.4}
             for c, (text, lang) in enumerate(eng.align_calls)
             for k, w in enumerate(ForcedAlignTextProcessor.tokenize_text(text, lang))]
    up_turns = [{"speaker": s, "start": a, "end": b} for s, a, b in turns]
    old = up_diar.build_speaker_segments_from_turns(speaker_turns=up_turns, word_segments=words)
    assert len("".join(t["text"].replace(" ", "") for t in old)) == 24 - 9


def test_english_sentences_spacing_and_decimal_point(make):
    pipe, eng, _ = make([(10.0, "English", "OK. Let's start at 3.5 percent."),
                         (10.0, "English", "Fine? Yes.")],
                        [("a", 0.0, 20.0)])
    res = pipe.run(eng.audio())
    assert [s.text for s in res.segments] == [
        "OK.", "Let's start at 3.5 percent.", "Fine?", "Yes."]


def test_untimed_tail_tokens_keep_their_text(make):
    pipe, eng, _ = make([(10.0, "Chinese", "今天先看预算。然后看进度。")],
                        [("a", 0.0, 10.0)], drop_tail=3)  # 看进度 get no timestamps
    res = pipe.run(eng.audio())
    assert [s.text for s in res.segments] == ["今天先看预算。", "然后看进度。"]
    assert res.segments[1].end == 3.9  # last timed word (然后, k6-7)
    assert res.stats["tokens_untimed"] == 3


def test_untimed_whole_last_sentence_stays_in_order_with_a_speaker(make):
    # Upstream ran out of timestamps for the whole of 然后看进度 (k6-10).
    pipe, eng, _ = make([(10.0, "Chinese", "今天先看预算。然后看进度。"),
                         (10.0, "Chinese", "今天先看预算。然后看进度。")],
                        [("a", 0.0, 3.0), ("b", 3.0, 13.0), ("a", 13.0, 20.0)],
                        drop_tail=5)
    res = pipe.run(eng.audio())
    assert segs(res) == [
        (0.0, 2.9, "今天先看预算。", "SPEAKER_00"),
        (2.9, 10.0, "然后看进度。", "SPEAKER_01"),   # after the last timed word, not 0.0
        (10.0, 12.9, "今天先看预算。", "SPEAKER_01"),
        (12.9, 20.0, "然后看进度。", "SPEAKER_00"),  # not back at the chunk start 10.0
    ]
    starts = [s.start for s in res.segments]
    assert starts == sorted(starts)
    assert res.stats["tokens_untimed"] == 10


def test_unpunctuated_text_is_cut_at_a_chunk_end_past_the_limit(make):
    text = "今天先看预算然后看进度"  # 11 tokens, k10 ends at 5.4 s in its chunk
    pipe, eng, _ = make([(10.0, "Chinese", text)] * 6, [("a", 0.0, 60.0)])
    res = pipe.run(eng.audio())
    assert [(s.start, s.end) for s in res.segments] == [(0.0, 35.4), (40.0, 55.4)]
    assert [s.text for s in res.segments] == [text * 4, text * 2]
    assert res.stats["length_cuts"] == 1
    assert rp.MAX_UNPUNCTUATED_SEC == 30.0


def test_thai_without_sentence_punctuation_is_not_one_segment(make):
    text = "สวัสดีครับ วันนี้เราจะคุยกัน"
    pipe, eng, _ = make([(20.0, "Thai", text)] * 4, [("a", 0.0, 80.0)])
    res = pipe.run(eng.audio())
    assert len(res.segments) == 2
    assert clean("".join(s.text for s in res.segments)) == clean(text) * 4


def test_english_abbreviations_numbers_and_quotes(make):
    pipe, eng, _ = make([(20.0, "English",
                          'Mr. Smith said OK. "Next one." The U.S. team, e.g. Bob, '
                          'grew in 2020. Then it fell at 3.5 percent.')],
                        [("a", 0.0, 20.0)])
    res = pipe.run(eng.audio())
    assert [s.text for s in res.segments] == [
        "Mr. Smith said OK.", '"Next one."', "The U.S. team, e.g. Bob, grew in 2020.",
        "Then it fell at 3.5 percent."]


def test_silent_chunk_without_text_adds_nothing(make):
    pipe, eng, _ = make([(5.0, "Chinese", ""), (10.0, "Chinese", "我同意。")],
                        [("a", 0.0, 15.0)])
    res = pipe.run(eng.audio())
    assert segs(res) == [(5.0, 6.4, "我同意。", "SPEAKER_00")]
    assert len(eng.align_calls) == 1


def test_words_that_do_not_match_the_text_keep_times_and_votes():
    chunk = {"text": "嗯，好。", "start": 0.0, "end": 5.0, "language": "Chinese"}
    words = [{"text": "x", "start": 1.0, "end": 1.4, "speaker": "S1"},
             {"text": "y", "start": 1.5, "end": 1.9, "speaker": "S1"}]
    segments, st = rp.reproject([(chunk, "Chinese", words)], language="Chinese")
    assert [(s.start, s.end, s.text, s.speaker) for s in segments] == [
        (1.0, 1.9, "嗯，好。", "S1")]
    assert st["chunks_unmatched"] == 1


# Optional cut where the speaker changes (off by default).
# 20 tokens, 0.5 s apart: k0-9 = 0.0-4.9 s, k10-19 = 5.0-9.9 s.
LONG = [(10.0, "Chinese", "甲乙丙丁戊己庚辛壬癸，子丑寅卯辰巳午未申酉。")]


def test_speaker_change_cut_is_off_by_default(make):
    pipe, eng, _ = make(LONG, [("a", 0.0, 5.45), ("b", 5.45, 10.0)])  # 11 a, 9 b
    res = pipe.run(eng.audio())
    assert segs(res) == [(0.0, 9.9, LONG[0][2], "SPEAKER_00")]


def test_full_tie_goes_to_the_first_speaker(make):
    pipe, eng, _ = make(LONG, [("a", 0.0, 4.95), ("b", 4.95, 10.0)])  # 10 a, 10 b
    assert pipe.run(eng.audio()).segments[0].speaker == "SPEAKER_00"


def test_speaker_change_cut_with_long_runs_on_both_sides(make):
    pipe, eng, _ = make(LONG, [("a", 0.0, 4.95), ("b", 4.95, 10.0)])
    res = pipe.run(eng.audio(), split_on_speaker_change=True)
    assert segs(res) == [(0.0, 4.9, "甲乙丙丁戊己庚辛壬癸，", "SPEAKER_00"),
                         (5.0, 9.9, "子丑寅卯辰巳午未申酉。", "SPEAKER_01")]
    assert res.stats["speaker_cuts"] == 1
    assert clean("".join(s.text for s in res.segments)) == clean(LONG[0][2])


def test_speaker_change_cut_needs_a_long_run_on_both_sides(make):
    # b holds only the last 3 words (8.5-9.9 s): too short to cut.
    pipe, eng, _ = make(LONG, [("a", 0.0, 8.45), ("b", 8.45, 10.0)])
    res = pipe.run(eng.audio(), split_on_speaker_change=True)
    assert segs(res) == [(0.0, 9.9, LONG[0][2], "SPEAKER_00")]


# ---------------------------------------------------------------- AC 2: no speaker model
@pytest.fixture
def real_loader(monkeypatch):
    """Upstream's real pyannote loader, with a model id no cache entry can match."""
    monkeypatch.setenv("PYANNOTE_MODEL_ID", "mynah-test/no-such-diarization-model")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return rp._default_speaker_pipeline


def _assert_times_without_speakers(res, note):
    assert [(s.start, s.end, s.text) for s in res.segments] == [
        (0.0, 3.4, "好的，我们开始吧。"),
        (3.5, 11.4, "今天先看预算，然后看进度和风险。"),
        (11.5, 12.9, "我同意。"),
    ]
    assert all(s.speaker is None for s in res.segments)
    assert res.speakers is False and res.speakers_note == note
    assert res.to_dict()["speakers"] is False


def test_missing_speaker_weights_runtime_error_degrades(make, real_loader, monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    class Pipeline:  # what pyannote raises offline without the gated weights
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            raise LocalEntryNotFoundError("cannot find the requested files in the local cache")

    fake = types.ModuleType("pyannote.audio")
    fake.Pipeline = Pipeline
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake)
    with pytest.raises(RuntimeError, match="Failed to initialize pyannote pipeline"):
        real_loader()  # the upstream init error this test is about
    pipe, eng, _ = make(TWO_SPEAKERS, TURNS, loader=real_loader)
    _assert_times_without_speakers(pipe.run(eng.audio()), rp.NOTE_NO_WEIGHTS)


def test_pyannote_import_error_degrades(make, real_loader, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)  # import fails
    with pytest.raises(ImportError):
        real_loader()
    pipe, eng, _ = make(TWO_SPEAKERS, TURNS, loader=real_loader)
    _assert_times_without_speakers(pipe.run(eng.audio()), rp.NOTE_NO_PYANNOTE)


@pytest.mark.parametrize("exc", [
    OSError("dlopen(libtorchaudio.so): Library not loaded"),
    AttributeError("module 'torchaudio' has no attribute 'list_audio_backends'"),
])
def test_any_speaker_model_load_error_degrades_after_asr(make, exc):
    def loader():
        raise exc

    pipe, eng, _ = make(TWO_SPEAKERS, TURNS, loader=loader)
    res = pipe.run(eng.audio())
    assert eng.generated == 2  # the listening work is what this protects
    _assert_times_without_speakers(res, rp.NOTE_MODEL_FAILED)


@pytest.mark.parametrize("chunks", [[(5.0, "Chinese", "")], []])
def test_nothing_said_skips_pyannote_and_reports_no_speakers(make, chunks):
    pipe, eng, pya = make(chunks, [("a", 0.0, 5.0)])
    res = pipe.run(eng.audio())
    assert res.segments == []
    assert res.speakers is False and res.speakers_note == rp.NOTE_NO_SPEECH
    assert pya.calls == []


def test_failed_diarization_inference_degrades(make):
    def broken(audio_input, **kwargs):
        raise ValueError("pyannote blew up")

    pipe, eng, _ = make(TWO_SPEAKERS, loader=lambda: broken)
    _assert_times_without_speakers(pipe.run(eng.audio()), rp.NOTE_DIARIZE_FAILED)


# ---------------------------------------------------------------- AC 3: speaker counts
def test_speaker_counts_reach_pyannote(make):
    pipe, eng, pya = make(TWO_SPEAKERS, TURNS)
    pipe.run(eng.audio(), min_speakers=2, max_speakers=4)
    pipe.run(eng.audio())
    assert pya.calls == [{"min_speakers": 2, "max_speakers": 4},
                         {"min_speakers": 1, "max_speakers": 8}]  # upstream's defaults


@pytest.mark.parametrize("lo, hi, upstream_msg", [
    (0, 8, "diarization_min_speakers must be >= 1."),
    (-1, 3, "diarization_min_speakers must be >= 1."),
    (5, 3, "diarization_max_speakers must be >= diarization_min_speakers."),
    (1, 0, "diarization_max_speakers must be >= diarization_min_speakers."),
])
def test_bad_speaker_counts_name_both_values(make, lo, hi, upstream_msg):
    pipe, eng, pya = make(TWO_SPEAKERS, TURNS)
    with pytest.raises(ValueError) as exc:
        pipe.run(eng.audio(), min_speakers=lo, max_speakers=hi)
    msg = str(exc.value)
    assert msg.startswith(upstream_msg)  # upstream's validation, reused
    assert f"min_speakers={lo}" in msg and f"max_speakers={hi}" in msg
    assert eng.generated == 0 and pya.calls == []  # refused before any work


# ---------------------------------------------------------------- AC 4: no context; ja / ko
def test_every_asr_call_has_an_empty_context(make):
    chunks = [(10.0, "Chinese", "第一句。"), (10.0, "Chinese", "第二句。"),
              (10.0, "Chinese", "第三句。")]
    pipe, eng, _ = make(chunks, [("a", 0.0, 30.0)])
    pipe.run(eng.audio(), language="Chinese")
    assert eng.contexts == ["", "", ""]


def test_pipeline_has_no_context_parameter_anywhere():
    banned = ("context", "prompt", "hint", "vocab")
    for fn in (rp.RecordingPipeline.__init__, rp.RecordingPipeline.load,
               rp.RecordingPipeline.run):
        names = inspect.signature(fn).parameters
        assert not [n for n in names if any(b in n.lower() for b in banned)], fn
    with pytest.raises(SystemExit):
        rp.main(["a.wav", "-o", "out.json", "--context", "塞尔网络"])


@pytest.fixture
def no_aligner_extra(monkeypatch):
    """The .pkg's install: no nagisa, no soynlp (whatever this venv has)."""
    for mod in ("nagisa", "soynlp", "soynlp.tokenizer"):
        monkeypatch.setitem(sys.modules, mod, None)
    monkeypatch.setattr(ForcedAlignTextProcessor, "_nagisa", None)
    monkeypatch.setattr(ForcedAlignTextProcessor, "_ko_tokenizer", None)
    monkeypatch.setattr(ForcedAlignTextProcessor, "_ko_tokenizer_error", None)


@pytest.mark.parametrize("language, text", [
    ("Japanese", "こんにちは。"), ("Korean", "안녕하세요."),
])
def test_japanese_korean_become_recording_unavailable(make, no_aligner_extra, language, text):
    pipe, eng, _ = make([(10.0, language, text), (10.0, language, text)])
    with pytest.raises(rp.RecordingUnavailable) as exc:
        pipe.run(eng.audio())
    assert exc.value.language == language and language in str(exc.value)
    assert not isinstance(exc.value, RuntimeError)
    assert eng.generated == 1  # stopped at the first chunk, not after the file


@pytest.mark.parametrize("chunks", [
    TWO_SPEAKERS,
    [(10.0, "Japanese", "こんにちは。")],  # tokenizer present: a backend error stays one
])
def test_other_aligner_errors_are_not_disguised(make, monkeypatch, chunks):
    monkeypatch.setattr(ForcedAlignTextProcessor, "_tokenize_japanese",
                        classmethod(lambda cls, text: [c for c in text if c.isalpha()]))
    pipe, eng, _ = make(chunks, TURNS)

    def fail(audio, text, language):
        raise RuntimeError("Failed to load MLX aligner backend: boom")

    pipe.aligner.align = fail
    with pytest.raises(RuntimeError, match="boom") as info:
        pipe.run(eng.audio())
    assert not isinstance(info.value, rp.RecordingUnavailable)


# ---------------------------------------------------------------- AC 5: cancel
def test_cancel_stops_at_the_next_chunk_boundary(make):
    chunks = [(10.0, "Chinese", f"第{i}句。") for i in range(1, 5)]
    pipe, eng, pya = make(chunks, [("a", 0.0, 40.0)])
    cancel = threading.Event()
    events = []

    def progress(ev):
        events.append((ev["event"], ev.get("chunk_index")))
        if ev["event"] == "chunk_started" and ev["chunk_index"] == 2:
            cancel.set()  # the person stops listening while chunk 2 is decoding

    with pytest.raises(rp.Cancelled):
        pipe.run(eng.audio(), cancel=cancel, on_progress=progress)
    assert eng.generated == 2           # chunk 2 finished; chunk 3 never decoded
    assert events[-1] == ("chunk_completed", 2)
    assert pya.calls == []              # no speaker labels after a cancel


def test_cancel_set_before_start(make):
    pipe, eng, _ = make(TWO_SPEAKERS, TURNS)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(rp.Cancelled):
        pipe.run(eng.audio(), cancel=cancel)
    assert eng.generated == 0


def test_uncancelled_event_runs_to_the_end(make):
    pipe, eng, _ = make(TWO_SPEAKERS, TURNS)
    res = pipe.run(eng.audio(), cancel=threading.Event())
    assert len(res.segments) == 3


# ---------------------------------------------------------------- command line
def test_cli_writes_segments_and_elapsed_seconds(make, monkeypatch, tmp_path):
    import json

    pipe, eng, _ = make(TWO_SPEAKERS, TURNS)
    monkeypatch.setattr(rp, "_ensure_pyannote_token", lambda: None)
    monkeypatch.setattr(rp.RecordingPipeline, "load", classmethod(lambda cls, model: pipe))
    monkeypatch.setattr(rp, "_load_audio", lambda audio: eng.audio())
    out = tmp_path / "r.json"
    audio = tmp_path / "meeting.m4a"
    audio.write_bytes(b"")
    assert rp.main([str(audio), "-o", str(out), "--min-speakers", "2"]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["segments"][1] == {"start": 3.5, "end": 11.4, "speaker": "SPEAKER_01",
                                   "text": "今天先看预算，然后看进度和风险。"}
    assert data["speakers"] is True and data["duration_sec"] == 20.0
    assert data["elapsed_sec"] >= data["run_sec"] >= 0


def _cli_must_not_load(monkeypatch):
    def boom(cls, model):
        raise AssertionError("models loaded before the input was checked")

    monkeypatch.setattr(rp, "_ensure_pyannote_token", lambda: None)
    monkeypatch.setattr(rp.RecordingPipeline, "load", classmethod(boom))


def test_cli_refuses_bad_speaker_counts_before_loading(monkeypatch, tmp_path, capsys):
    _cli_must_not_load(monkeypatch)
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"")
    with pytest.raises(SystemExit) as exc:
        rp.main([str(audio), "-o", str(tmp_path / "o.json"),
                 "--min-speakers", "5", "--max-speakers", "3"])
    assert exc.value.code == 2
    assert "min_speakers=5, max_speakers=3" in capsys.readouterr().err


def test_cli_refuses_a_missing_file_before_loading(monkeypatch, tmp_path, capsys):
    _cli_must_not_load(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        rp.main([str(tmp_path / "nope.m4a"), "-o", str(tmp_path / "o.json")])
    assert exc.value.code == 2
    assert "no such audio file" in capsys.readouterr().err


def test_cli_require_speakers_fails_a_run_without_speaker_labels(make, monkeypatch, tmp_path):
    import json

    def no_weights():
        raise RuntimeError("Failed to initialize pyannote pipeline")

    pipe, eng, _ = make(TWO_SPEAKERS, TURNS, loader=no_weights)
    monkeypatch.setattr(rp, "_ensure_pyannote_token", lambda: None)
    monkeypatch.setattr(rp.RecordingPipeline, "load", classmethod(lambda cls, model: pipe))
    monkeypatch.setattr(rp, "_load_audio", lambda audio: eng.audio())
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"")
    out = tmp_path / "o.json"
    assert rp.main([str(audio), "-o", str(out)]) == 0  # without the flag: degrade, exit 0
    assert rp.main([str(audio), "-o", str(out), "--require-speakers"]) == 4
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["speakers"] is False and data["speakers_note"] == rp.NOTE_NO_WEIGHTS


# ------------------------------------------- TASK-182.07: language per chunk, speaker cancel
def test_a_forced_language_is_used_for_every_chunk(make, no_aligner_extra):
    # Chunk 2 would be detected as Japanese; with the sheet's language it never is.
    pipe, eng, _ = make([(10.0, "Chinese", "好的，我们开始吧。"),
                         (10.0, "Japanese", "我同意。")], [("a", 0.0, 20.0)])
    res = pipe.run(eng.audio(), language="Chinese")
    assert [lang for _, lang in eng.align_calls] == ["Chinese", "Chinese"]
    assert segs(res) == [(0.0, 3.4, "好的，我们开始吧。", "SPEAKER_00"),
                         (10.0, 11.4, "我同意。", "SPEAKER_00")]
    assert "chunks_language_untimed" not in res.stats


def test_a_later_chunk_detected_as_japanese_keeps_its_text_with_chunk_times(
        make, no_aligner_extra):
    pipe, eng, _ = make([(10.0, "Chinese", "好的，我们开始吧。"),
                         (10.0, "Japanese", "我同意。"),
                         (10.0, "Chinese", "今天先看预算。")],
                        [("a", 0.0, 12.0), ("b", 12.0, 30.0)])
    res = pipe.run(eng.audio())
    assert eng.generated == 3  # the file ran to the end instead of failing at chunk 2
    assert segs(res) == [(0.0, 3.4, "好的，我们开始吧。", "SPEAKER_00"),
                         (10.0, 20.0, "我同意。", "SPEAKER_01"),  # the chunk's span
                         (20.0, 22.9, "今天先看预算。", "SPEAKER_01")]
    assert res.stats["chunks_language_untimed"] == 1
    assert res.stats["chunks_unaligned"] == 1


def test_a_forced_japanese_still_fails_at_the_first_chunk(make, no_aligner_extra):
    pipe, eng, _ = make([(10.0, "Chinese", "好的。"), (10.0, "Chinese", "我同意。")])
    with pytest.raises(rp.RecordingUnavailable) as exc:
        pipe.run(eng.audio(), language="Japanese")
    assert exc.value.language == "Japanese"
    assert eng.generated == 1


class HookedPyannote:
    """pyannote-like: calls ``hook`` after each of ``batches`` batches; the test's
    ``on_batch`` runs after each hook call."""

    def __init__(self, batches=50, on_batch=None):
        self.batches = batches
        self.on_batch = on_batch or (lambda i: None)
        self.done = 0

    def __call__(self, audio_input, hook=None, **kwargs):
        for i in range(self.batches):
            if hook is not None:
                hook("embeddings", None, total=self.batches, completed=i)
            self.done = i + 1
            self.on_batch(i)
        return [{"speaker": "a", "start": 0.0, "end": 20.0}]


def test_cancel_during_the_speaker_step_stops_at_the_next_pyannote_batch(make):
    cancel = threading.Event()
    pya = HookedPyannote(on_batch=lambda i: cancel.set() if i == 2 else None)
    pipe, eng, _ = make(TWO_SPEAKERS, loader=lambda: pya)
    events = []
    with pytest.raises(rp.Cancelled, match="speaker labels"):
        pipe.run(eng.audio(), cancel=cancel, on_progress=lambda ev: events.append(ev["event"]))
    assert pya.done == 3        # batch 3 ran, the hook before batch 4 stopped it
    assert "speakers_started" in events and "recording_completed" not in events


def test_a_cancel_during_the_speaker_step_is_not_retried_on_the_cpu(make, monkeypatch):
    from mynah import diarize_device

    class Pipe(HookedPyannote):
        def to(self, device):
            moves.append(str(device))

    moves: list[str] = []
    cancel = threading.Event()
    pya = Pipe(on_batch=lambda i: cancel.set() if i == 0 else None)
    monkeypatch.setattr(up_diar, "infer_speaker_turns",
                        diarize_device._wrap_infer(up_diar.infer_speaker_turns))
    monkeypatch.setitem(diarize_device._PLACED, id(pya), (pya, "mps"))
    pipe, eng, _ = make(TWO_SPEAKERS, loader=lambda: pya)
    with pytest.raises(rp.Cancelled):
        pipe.run(eng.audio(), cancel=cancel)
    assert moves == [] and diarize_device._PLACED[id(pya)][1] == "mps"
    assert pya.done == 1        # no second (CPU) run


def test_uncancelled_speaker_step_runs_every_batch_and_a_hookless_pipeline_works(make):
    pya = HookedPyannote(batches=5)
    pipe, eng, _ = make(TWO_SPEAKERS, loader=lambda: pya)
    res = pipe.run(eng.audio(), cancel=threading.Event())
    assert pya.done == 5 and res.speakers is True

    class NoHook:
        def __call__(self, audio_input, min_speakers=None, max_speakers=None):
            return [{"speaker": "a", "start": 0.0, "end": 20.0}]

    pipe, eng, _ = make(TWO_SPEAKERS, loader=NoHook)
    res = pipe.run(eng.audio(), cancel=threading.Event())
    assert res.speakers is True and {s.speaker for s in res.segments} == {"SPEAKER_00"}


# ------------------------------------------- missing aligner weights (TASK-182.09)
def _seed_aligner(hf, size: int):
    """A cached qwen3-aligner of ``size`` bytes (sparse: no real disk used)."""
    snap = hf / "hub" / "models--Qwen--Qwen3-ForcedAligner-0.6B" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    with open(snap / "model.safetensors", "wb") as f:
        f.truncate(size)
    (snap / "config.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def empty_hf(tmp_path, monkeypatch):
    """What a supervised engine sees: HF_HOME from the config, offline."""
    hf = tmp_path / "hf"
    hf.mkdir()
    monkeypatch.setenv("HF_HOME", str(hf))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return hf


def test_missing_aligner_weights_refuse_before_any_work(make, empty_hf):
    """The real upstream ForcedAligner, never loaded: the run stops before the
    audio is read or a chunk is transcribed, with the stable code and the model's
    registry id, instead of upstream's offline-cache RuntimeError after chunk 1
    (which the endpoint could only answer with a 500)."""
    from mlx_qwen3_asr.forced_aligner import ForcedAligner

    pipe, eng, pya = make(TWO_SPEAKERS, TURNS)
    pipe.aligner = ForcedAligner(model_path=rp.DEFAULT_ALIGNER, dtype=mx.float16,
                                 backend="mlx")
    with pytest.raises(rp.RecordingUnavailable) as exc:
        pipe.run(eng.audio())
    assert exc.value.code == rp.UNAVAILABLE_ALIGNER == "aligner_missing"
    assert exc.value.language is None
    assert "qwen3-aligner" in str(exc.value)
    assert "mynah models download qwen3-aligner" in str(exc.value)
    assert eng.generated == 0 and eng.align_calls == [] and pya.calls == []
    assert pipe.aligner._backend is None, "never tried to load the weights"


def test_the_check_comes_before_any_aligner_load(make, empty_hf):
    """Whatever the aligner would raise when it loads (here: upstream's wrapper
    around the offline cache miss), the run never gets that far."""
    pipe, eng, _ = make(TWO_SPEAKERS, TURNS)

    class OfflineAligner:
        model_path = rp.DEFAULT_ALIGNER
        _backend = None

        def align(self, audio, text, language):
            raise RuntimeError("Failed to load MLX aligner backend: "
                               "LocalEntryNotFoundError (offline cache miss)")

    pipe.aligner = OfflineAligner()
    with pytest.raises(rp.RecordingUnavailable) as exc:
        pipe.run(eng.audio())
    assert exc.value.code == rp.UNAVAILABLE_ALIGNER
    assert eng.generated == 0


def test_aligner_on_disk_is_found_by_the_same_rule_as_models_list(empty_hf):
    from mlx_qwen3_asr.forced_aligner import ForcedAligner

    from mynah.models import registry, status

    spec = registry.get(rp.ALIGNER_MODEL_ID)
    aligner = ForcedAligner(model_path=rp.DEFAULT_ALIGNER, backend="mlx")
    assert "is not in" in rp.aligner_missing(aligner)
    _seed_aligner(empty_hf, spec.approx_bytes)
    assert status(spec, empty_hf).present
    assert rp.aligner_missing(aligner) == ""


def test_a_half_downloaded_aligner_still_counts_as_missing(empty_hf):
    """`models list` reads it as not present, so the engine must too."""
    from mlx_qwen3_asr.forced_aligner import ForcedAligner

    _seed_aligner(empty_hf, 10_000_000)
    aligner = ForcedAligner(model_path=rp.DEFAULT_ALIGNER, backend="mlx")
    assert rp.aligner_missing(aligner)


def test_a_local_aligner_directory_needs_its_config(tmp_path):
    from mlx_qwen3_asr.forced_aligner import ForcedAligner

    local = tmp_path / "aligner"
    local.mkdir()
    aligner = ForcedAligner(model_path=str(local), backend="mlx")
    assert "config.json" in rp.aligner_missing(aligner)
    (local / "config.json").write_text("{}", encoding="utf-8")
    assert rp.aligner_missing(aligner) == ""


def test_a_loaded_aligner_and_a_test_double_need_no_look(empty_hf):
    from mlx_qwen3_asr.forced_aligner import ForcedAligner

    loaded = ForcedAligner(model_path=rp.DEFAULT_ALIGNER, backend="mlx")
    loaded._backend = object()  # weights already in memory
    assert rp.aligner_missing(loaded) == ""
    assert rp.aligner_missing(FakeAligner(FakeEngine(TWO_SPEAKERS))) == ""
