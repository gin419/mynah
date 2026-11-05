"""Silence guard (TASK-177) — zero model weights, no MLX.

Upstream ``mlx_qwen3_asr.transcribe`` is replaced by a stand-in whose chunk loop
mirrors upstream's (split -> compute_features -> build_prompt_tokens -> generate
-> decode/parse). The fake decoder reproduces the bug: with a context in the
prompt and no speech in the audio, it "transcribes" the context.
"""
import sys
import types

import numpy as np
import pytest

import mynah.silence_guard as g

SR = 16_000
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- synthetic audio
def silence(sec, level_db=-90.0):
    return (rng.standard_normal(int(sec * SR)) * 10 ** (level_db / 20)).astype(np.float32)


def tone(sec, level_db=-25.0, hz=220.0):
    t = np.arange(int(sec * SR)) / SR
    return (np.sqrt(2) * 10 ** (level_db / 20) * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def syllables(n, level_db=-25.0, on=0.18, off=0.07, floor_db=-70.0):
    """Speech-like: n tone bursts separated by short gaps, over a noise floor."""
    parts = []
    for i in range(n):
        parts += [tone(on, level_db, 180 + 40 * (i % 3)), silence(off, floor_db)]
    x = np.concatenate(parts)
    return x + silence(len(x) / SR, floor_db)


def pad(x, before=1.0, after=1.0, floor_db=-70.0):
    return np.concatenate([silence(before, floor_db), x, silence(after, floor_db)])


# ---------------------------------------------------------------- audio evidence
def test_digital_silence_is_silent():
    assert g.assess(np.zeros(SR * 5, dtype=np.float32)).kind == g.SILENT
    assert g.assess(silence(20, -110)).kind == g.SILENT


def test_near_silence_is_not_skipped_only_doubted():
    # a quiet room is not silence to a level-invariant model
    assert g.assess(silence(20, -75)).kind == g.QUIET


def test_heavily_attenuated_speech_is_never_silent():
    # TASK-177 finding: the 1.7B transcribes a meeting 45 dB down (~-80 dBFS)
    assert g.assess(pad(syllables(20, level_db=-80, floor_db=-105), floor_db=-105)).kind != g.SILENT


def test_empty_and_tiny_inputs_do_not_crash():
    assert g.assess(np.zeros(0, dtype=np.float32)).kind == g.SILENT
    assert g.assess(np.zeros(10, dtype=np.float32)).kind == g.SILENT


def test_steady_noise_is_not_speech():
    # loud fan / hum: plenty of energy, no modulation above its own floor
    assert g.assess(silence(10, -35)).kind == g.QUIET
    assert g.assess(tone(10, -30)).kind == g.QUIET


def clicks(sec=20):
    """Near-silence with three 60 ms ticks at -45 dBFS: audible, but no speech."""
    x = silence(sec, -80)
    for at in (2, 7, 13):
        x[at * SR: at * SR + int(0.06 * SR)] += tone(0.06, -45, 1000)
    return x


def test_faint_clicks_are_not_speech():
    assert g.assess(clicks()).kind == g.QUIET


def test_short_dictated_word_is_speech():
    # one vocabulary word (~1 s, 4 syllables) at dictation level in a padded clip
    assert g.assess(pad(syllables(4))).kind == g.SPEECH


def test_far_field_meeting_speech_is_speech():
    # the Cernet meeting's speech sat around -40 dBFS
    assert g.assess(pad(syllables(20, level_db=-40, floor_db=-65))).kind == g.SPEECH


def test_continuous_speech_without_pauses_is_speech():
    # a tightly trimmed clip: no silent lead-in, short gaps only
    assert g.assess(syllables(12, level_db=-22, off=0.05, floor_db=-45)).kind == g.SPEECH


def test_assess_is_cheap():
    import time

    x = silence(30, -60)
    t0 = time.perf_counter()
    for _ in range(20):
        g.assess(x)
    assert (time.perf_counter() - t0) / 20 < 0.02  # well under 20 ms per 30 s chunk


# ---------------------------------------------------------------- text evidence
@pytest.mark.parametrize("text", ["塞尔网络。", "啊，塞尔网络，塞尔网络，", " 塞尔网络 ! ",
                                  "这也是塞尔网络二十多年来"])
def test_mentions_term(text):
    assert g.mentions_term(text, g.context_terms("塞尔网络"))


@pytest.mark.parametrize("text", ["", "。", "嗯。", "赛尔网络。", "我们做塞尔负责"])
def test_does_not_mention_term(text):
    assert not g.mentions_term(text, g.context_terms("塞尔网络"))


def test_terms_split_on_spaces_and_list_punctuation():
    terms = g.context_terms("Mynah, 塞尔网络、MacWhisper  交易 停滞")
    assert set(terms) == {"mynah", "塞尔网络", "macwhisper", "交易", "停滞"}
    assert g.mentions_term("MacWhisper, mynah.", terms)
    assert g.mentions_term("交易停滞", terms)
    assert not g.context_terms("")


# ---------------------------------------------------------------- fake upstream
SPOKEN = "spoken words"
_real_assess = g.assess  # the fake decoder's own ear, immune to monkeypatching g


def _fake_decoder(prompt, audio):
    """Upstream's failure mode: no speech + a context => the context comes back."""
    _, _, context = prompt
    heard = getattr(audio, "heard", None)  # (with context, without context)
    if heard:
        return heard[0] if context else heard[1]
    if _real_assess(audio).kind == g.SPEECH or getattr(audio, "says", None):
        return getattr(audio, "says", SPOKEN)
    return f"{context}。" if context else ""


class _Audio(np.ndarray):
    """A waveform that can carry the words the fake decoder should 'hear'."""


def says(x, words):
    a = np.asarray(x).view(_Audio)
    a.says = words
    return a


class _Tokenizer:
    def build_prompt_tokens(self, n_audio_tokens, language=None, context=""):
        return (n_audio_tokens, language, context)

    def decode(self, tokens):
        return tokens


@pytest.fixture
def upstream(monkeypatch):
    calls = {"generate": 0, "features": 0}
    pkg = types.ModuleType("mlx_qwen3_asr")
    tr = types.ModuleType("mlx_qwen3_asr.transcribe")
    session = types.ModuleType("mlx_qwen3_asr.session")

    def split_audio_into_chunks(audio, sr=SR):
        return list(audio)  # tests pass a list of (chunk, offset) directly

    def compute_features(audio):
        calls["features"] += 1
        return audio, len(audio)

    def generate(model, input_ids, audio_features, position_ids, config=None):
        calls["generate"] += 1
        return types.SimpleNamespace(tokens=_fake_decoder(input_ids, audio_features))

    def coerce_generation_result(out, config):
        return out

    def parse_asr_output(raw, user_language=None):
        return (user_language or "Chinese"), raw

    def _transcribe_loaded_components(*, audio_np, tokenizer, context="", language=None,
                                      **_):
        texts = []
        for chunk, offset in tr.split_audio_into_chunks(audio_np, sr=SR):
            feats, _n = tr.compute_features(chunk)
            prompt = tokenizer.build_prompt_tokens(
                n_audio_tokens=len(chunk), language=language, context=context)
            out = tr.generate(model=None, input_ids=prompt, audio_features=feats,
                              position_ids=None, config=None)
            tokens = tr.coerce_generation_result(out, None).tokens
            _lang, text = tr.parse_asr_output(tokenizer.decode(tokens), user_language=language)
            texts.append((offset, text))
        return texts

    for f in (split_audio_into_chunks, compute_features, generate,
              coerce_generation_result, parse_asr_output, _transcribe_loaded_components):
        setattr(tr, f.__name__, f)
    tr.generate_speculative = generate
    session._transcribe_loaded_components = _transcribe_loaded_components
    pkg.transcribe, pkg.session = tr, session
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", pkg)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.transcribe", tr)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.session", session)
    monkeypatch.setattr(g, "_UP", {})
    monkeypatch.setattr(g, "_prompt_inputs", lambda token_ids: (token_ids, None))
    monkeypatch.delenv(g.ENV_VAR, raising=False)
    tr.calls = calls
    return tr


def run(tr, chunks, context="塞尔网络", via_session=False):
    fn = (sys.modules["mlx_qwen3_asr.session"]._transcribe_loaded_components
          if via_session else tr._transcribe_loaded_components)
    return [t for _off, t in fn(audio_np=chunks, tokenizer=_Tokenizer(), context=context)]


def test_bug_reproduces_without_guard(upstream):
    assert run(upstream, [(silence(20, -75), 0.0)]) == ["塞尔网络。"]
    assert run(upstream, [(np.zeros(SR * 5, np.float32), 0.0)]) == ["塞尔网络。"]


def test_silent_chunk_yields_nothing_and_is_not_decoded(upstream):
    assert g.install()
    chunks = [(silence(20, -110), 0.0), (np.zeros(SR * 5, np.float32), 20.0)]
    assert run(upstream, chunks) == []
    assert run(upstream, chunks, context="") == []
    assert upstream.calls["generate"] == 0 and upstream.calls["features"] == 0


@pytest.mark.parametrize("make", [clicks, lambda: silence(20, -75), lambda: silence(10, -35)])
def test_hint_from_no_speech_is_redecoded_without_context(upstream, make):
    assert g.install()
    assert run(upstream, [(make(), 0.0)]) == [""]
    assert upstream.calls["generate"] == 2  # once with the hint, once without


def test_quiet_chunk_with_real_faint_words_keeps_them(upstream):
    assert g.install()
    x = says(silence(10, -55), "有人在小声说话")
    assert run(upstream, [(x, 0.0)]) == ["有人在小声说话"]
    assert upstream.calls["generate"] == 1  # not hint-only => no second decode


def test_quiet_spoken_term_keeps_hint_spelling(upstream):
    # faint, but the unbiased decode hears a near-homophone => the term was said
    x = np.asarray(silence(10, -55)).view(_Audio)
    x.heard = ("塞尔网络。", "赛尔网络。")
    assert g.install()
    assert run(upstream, [(x, 0.0)]) == ["塞尔网络。"]
    assert upstream.calls["generate"] == 2


def test_quiet_chunk_unrelated_unbiased_reading_wins(upstream):
    x = np.asarray(silence(10, -55)).view(_Audio)
    x.heard = ("塞尔网络。", "嗯。")
    assert g.install()
    assert run(upstream, [(x, 0.0)]) == ["嗯。"]


@pytest.mark.parametrize("hinted,plain,expected", [
    # the unbiased reading reads like the term
    ("塞尔网络。", "赛尔网络。", True),
    ("Mynah.", "Myna.", True),
    ("这也是塞尔网络店二十多年来", "这也是我们塞尔顿这边二十多年来", True),
    # other words at the term's spot, between matching words (Cernet meeting, 2981 s)
    ("我觉得大概吧，塞尔网络这些，从网上看的", "我觉得大概吧，三种东西，从网上看的", True),
    # nothing under the term: the hint added it (Cernet tail, 0.6B and 1.7B)
    ("塞尔网络。", "", False),
    ("塞尔网络。", "嗯。", False),
    ("塞尔网络。", "没有啊，没有啊，没有啊。", False),
    ("啊，塞尔网络，塞尔网络，塞尔网络，", "啊。", False),
    ("塞尔网络。我都不肯耍，真是次。", "我都不肯耍，真是次。", False),
    ("塞尔网络。嗯，是是。嗯，是是。", "嗯，是是。嗯，是是。", False),
    ("Mynah.", "Ser network.", False),
])
def test_term_was_heard(hinted, plain, expected):
    assert g.term_was_heard(hinted, plain, g.context_terms("塞尔网络 Mynah")) is expected


def test_tacked_on_term_in_quiet_chunk_is_removed(upstream):
    x = np.asarray(silence(10, -55)).view(_Audio)
    x.heard = ("塞尔网络。嗯，是是。", "嗯，是是。")
    assert g.install()
    assert run(upstream, [(x, 0.0)]) == ["嗯，是是。"]


def test_term_in_quiet_real_sentence_keeps_hint_spelling(upstream):
    x = np.asarray(silence(10, -55)).view(_Audio)
    x.heard = ("我觉得大概吧，塞尔网络这些，从网上看的", "我觉得大概吧，三种东西，从网上看的")
    assert g.install()
    assert run(upstream, [(x, 0.0)]) == ["我觉得大概吧，塞尔网络这些，从网上看的"]


def test_term_in_clear_speech_is_never_redecoded(upstream):
    x = says(pad(syllables(20, -40, floor_db=-65)), "塞尔网络。塞尔网络。")
    assert g.install()
    assert run(upstream, [(x, 0.0)]) == ["塞尔网络。塞尔网络。"]
    assert upstream.calls["generate"] == 1


def test_spoken_hint_word_survives(upstream):
    assert g.install()
    word = says(pad(syllables(4)), "塞尔网络。")
    sentence = says(pad(syllables(20, -40, floor_db=-65)), "这也是塞尔网络二十多年来")
    assert run(upstream, [(word, 0.0), (sentence, 3.0)]) == ["塞尔网络。", "这也是塞尔网络二十多年来"]
    assert upstream.calls["generate"] == 2  # no re-decode for speech chunks


def test_mixed_recording_keeps_offsets_of_kept_chunks(upstream):
    assert g.install()
    chunks = [(says(pad(syllables(8)), "开会"), 0.0), (np.zeros(SR * 30, np.float32), 4.0),
              (says(pad(syllables(8)), "散会"), 34.0)]
    fn = upstream._transcribe_loaded_components
    out = fn(audio_np=chunks, tokenizer=_Tokenizer(), context="塞尔网络")
    assert out == [(0.0, "开会"), (34.0, "散会")]


def test_session_binding_is_patched_too(upstream):
    assert g.install()
    assert run(upstream, [(np.zeros(SR * 5, np.float32), 0.0)], via_session=True) == []
    assert run(upstream, [(silence(20, -75), 0.0)], via_session=True) == [""]


def test_no_context_means_no_redecode(upstream):
    assert g.install()
    assert run(upstream, [(clicks(), 0.0)], context="") == [""]
    assert upstream.calls["generate"] == 1


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_env_disables_guard(upstream, monkeypatch, value):
    assert g.install()
    monkeypatch.setenv(g.ENV_VAR, value)
    assert run(upstream, [(silence(20, -75), 0.0)]) == ["塞尔网络。"]
    assert run(upstream, [(np.zeros(SR * 5, np.float32), 0.0)]) == ["塞尔网络。"]


def test_install_is_idempotent(upstream):
    assert g.install()
    first = upstream.generate
    assert g.install()
    assert upstream.generate is first
    assert run(upstream, [(silence(20, -80), 0.0)]) == [""]
    assert upstream.calls["generate"] == 2  # wrapped once, not twice


def test_hooks_are_passthrough_outside_a_transcription(upstream):
    # e.g. streaming calls compute_features/generate without the components wrapper
    assert g.install()
    out = upstream.generate(model=None, input_ids=(1, None, "塞尔网络"),
                            audio_features=silence(5, -80), position_ids=None)
    assert out.tokens == "塞尔网络。"
    assert upstream.split_audio_into_chunks([(silence(5, -80), 0.0)])[0][1] == 0.0


def test_install_without_upstream_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", None)
    # Also the submodules install() imports: once any test has imported them,
    # sys.modules would hand them back past the masked package.
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.transcribe", None)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.session", None)
    assert g.install() is False


def test_install_refuses_unknown_upstream_layout(monkeypatch):
    pkg = types.ModuleType("mlx_qwen3_asr")
    tr = types.ModuleType("mlx_qwen3_asr.transcribe")
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", pkg)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.transcribe", tr)
    assert g.install() is False


def test_entry_points_install_the_guard():
    import inspect

    import mynah._diarize_cli as cli
    import mynah._engine_serve as eng
    import mynah.diarize_serve as ds

    for fn in (cli.main, eng._build_app, ds.lifespan):
        assert "silence_guard" in inspect.getsource(fn)


def test_guard_errors_never_fail_a_transcription(upstream, monkeypatch):
    assert g.install()

    def boom(*a, **k):
        raise RuntimeError("guard bug")

    monkeypatch.setattr(g, "term_was_heard", boom)
    assert run(upstream, [(clicks(), 0.0)]) == ["塞尔网络。"]  # upstream's own result
    monkeypatch.setattr(g, "assess", boom)
    assert run(upstream, [(np.zeros(SR * 5, np.float32), 0.0)]) == ["塞尔网络。"]


def test_split_screening_error_decodes_every_chunk():
    """An unexpected chunk shape from upstream must not fail the transcription."""
    odd = ["not-a-(chunk, offset)-pair", "another"]
    wrapped = g._wrap_split(lambda audio, *a, **k: odd)
    token = g._STATE.set(g._CallState(terms=["塞尔网络"], tokenizer=None))
    try:
        assert wrapped(np.zeros(16_000, dtype=np.float32)) == odd
    finally:
        g._STATE.reset(token)
