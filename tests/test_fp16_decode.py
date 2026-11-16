"""fp16 decode fix (TASK-212) — zero model weights.

The real upstream ``AudioEncoder`` is built with a tiny config and random
weights, then cast to fp16 exactly the way ``load_models`` casts a loaded model
(``_cast_tree_dtype`` over ``parameters()``), which reproduces the bug: the
private float32 position table survives the cast and promotes the output.
"""
import sys
import types

import pytest

mx = pytest.importorskip("mlx.core")
enc_mod = pytest.importorskip("mlx_qwen3_asr.encoder")
from mlx.utils import tree_flatten  # noqa: E402
from mlx_qwen3_asr.config import AudioEncoderConfig  # noqa: E402
from mlx_qwen3_asr.load_models import _cast_tree_dtype  # noqa: E402

import mynah.fp16_decode as f  # noqa: E402

MELS = 16


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    # Start every test from upstream's own method (other tests in the session
    # may have installed the patch), restore after, and start enabled.
    orig = enc_mod.AudioEncoder.__call__
    while getattr(orig, "_mynah_wrapped", False):
        orig = orig.__wrapped__
    monkeypatch.setattr(enc_mod.AudioEncoder, "__call__", orig)
    monkeypatch.delenv(f.ENV_VAR, raising=False)
    monkeypatch.setattr(f, "_LOGGED", set())


def tiny_encoder(dtype=mx.float16):
    cfg = AudioEncoderConfig(num_mel_bins=MELS, encoder_layers=1, encoder_attention_heads=2,
                             encoder_ffn_dim=32, d_model=16, output_dim=8,
                             max_source_positions=100, n_window=50, n_window_infer=100,
                             downsample_hidden_size=4)
    enc = enc_mod.AudioEncoder(cfg)
    if dtype != mx.float32:  # what load_models does after load_weights
        enc.load_weights(list(tree_flatten(_cast_tree_dtype(enc.parameters(), dtype))))
    mx.eval(enc.parameters())
    return enc


def encode(enc, dtype=mx.float16, frames=230):
    mel = mx.random.normal((1, MELS, frames)).astype(dtype)  # upstream: mel.astype(dtype)
    feats, lens = enc(mel, mx.array([frames]))
    mx.eval(feats, lens)
    return feats, lens


def test_bug_reproduces_without_patch():
    feats, _ = encode(tiny_encoder())
    assert feats.dtype == mx.float32  # the float32 position table leaked through


def test_patch_keeps_encoder_output_in_fp16():
    enc = tiny_encoder()
    before, lens_before = encode(enc, frames=230)
    assert f.install() is True
    after, lens_after = encode(enc, frames=230)
    assert after.dtype == mx.float16
    assert after.shape == before.shape
    assert lens_after.tolist() == lens_before.tolist()  # lengths untouched


def test_patch_matches_unpatched_values():
    enc = tiny_encoder()
    mel = mx.random.normal((1, MELS, 230)).astype(mx.float16)
    ref, _ = enc(mel, mx.array([230]))
    f.install()
    out, _ = enc(mel, mx.array([230]))
    # the encoder itself is unchanged; only its output is rounded to fp16
    assert mx.allclose(out.astype(mx.float32), ref.astype(mx.float16).astype(mx.float32)).item()


def test_bf16_model_gets_bf16():
    f.install()
    feats, _ = encode(tiny_encoder(mx.bfloat16), dtype=mx.bfloat16)
    assert feats.dtype == mx.bfloat16


def test_noop_for_float32_model():
    enc = tiny_encoder(mx.float32)
    mel = mx.random.normal((1, MELS, 230))
    ref, _ = enc(mel, mx.array([230]))
    f.install()
    out, _ = enc(mel, mx.array([230]))
    assert out.dtype == mx.float32
    assert mx.array_equal(out, ref).item()


def test_install_is_idempotent():
    assert f.install() is True
    first = enc_mod.AudioEncoder.__call__
    assert f.install() is True
    assert enc_mod.AudioEncoder.__call__ is first  # not wrapped twice
    assert getattr(first, "_mynah_wrapped", False)
    assert encode(tiny_encoder())[0].dtype == mx.float16


def test_patch_reaches_encoders_built_before_install():
    enc = tiny_encoder()  # e.g. a model loaded before install()
    f.install()
    assert encode(enc)[0].dtype == mx.float16


@pytest.mark.parametrize("value", ["0", "off", "false", "no", " OFF "])
def test_env_switch_disables(monkeypatch, value):
    orig = enc_mod.AudioEncoder.__call__
    monkeypatch.setenv(f.ENV_VAR, value)
    assert f.install() is False
    assert enc_mod.AudioEncoder.__call__ is orig
    assert encode(tiny_encoder())[0].dtype == mx.float32


def test_missing_ln_post_passes_through(capsys):
    enc = tiny_encoder()
    f.install()
    del enc["ln_post"]  # upstream renamed it: we cannot tell the dtype

    def fake_call(self, *_a):
        return mx.zeros((1, 2, 8), dtype=mx.float32), mx.array([2])

    # Run the wrapper over a stand-in body so the missing layer is not needed.
    wrapped = f._wrap_call(fake_call, mx)
    out1, _ = wrapped(enc, None)
    out2, _ = wrapped(enc, None)
    assert out1.dtype == out2.dtype == mx.float32
    assert capsys.readouterr().err.count("ln_post") == 1  # logged once


def test_unexpected_return_shape_passes_through():
    enc = tiny_encoder()
    wrapped = f._wrap_call(lambda self, *_a: {"features": 1}, mx)
    assert wrapped(enc) == {"features": 1}
    bare = f._wrap_call(lambda self, *_a: mx.zeros((2, 8), dtype=mx.float32), mx)
    assert bare(enc).dtype == mx.float16  # a bare array is cast too


def test_upstream_layout_change_is_a_logged_noop(monkeypatch, capsys):
    stub = types.ModuleType("mlx_qwen3_asr.encoder")  # no AudioEncoder
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.encoder", stub)
    assert f.install() is False
    assert f.install() is False
    assert capsys.readouterr().err.count("layout changed") == 1


def test_install_without_upstream_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", None)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.encoder", None)
    assert f.install() is False


@pytest.mark.parametrize("module, func", [
    ("mynah._engine_serve", "_build_app"),
    ("mynah.diarize_serve", "lifespan"),
    ("mynah._diarize_cli", "main"),
    ("mynah.recording_pipeline", "RecordingPipeline"),
    ("mynah._fire_serve", "build_qwen_fallback"),  # its own process
])
def test_every_qwen_path_installs_it(module, func):
    """Each path imports ``fp16_decode.install`` and calls it. Checked on the
    syntax tree, so a comment or docstring naming the module does not pass."""
    import ast
    import importlib
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(getattr(importlib.import_module(module), func)))
    tree = ast.parse(src)
    names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("fp16_decode")
        for alias in node.names if alias.name == "install"
    }
    assert names, f"{module}.{func} does not import fp16_decode.install"
    called = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert names & called, f"{module}.{func} imports fp16_decode.install but never calls it"


def test_fire_fallback_installs_before_loading(monkeypatch):
    """FireRed's 0.6B fallback patches the encoder before it builds the model."""
    import huggingface_hub

    import mynah._fire_serve as fs

    events = []
    monkeypatch.setattr(f, "install", lambda: events.append("install") or True)
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda *a, **k: events.append("cache"))

    class _Session:
        def __init__(self, *a, **k):
            events.append("session")

    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.session",
                        types.SimpleNamespace(Session=_Session))
    fs.build_qwen_fallback()
    assert events == ["install", "cache", "session"]
