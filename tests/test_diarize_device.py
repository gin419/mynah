"""pyannote device placement (TASK-176) — zero model weights, no torch needed.

The real pipeline is replaced by a fake whose ``.to`` records the device; the
upstream mlx_qwen3_asr modules are replaced by stand-ins in sys.modules.
"""
import sys
import types

import pytest

import mynah.diarize_device as dd


class _FakePipeline:
    def __init__(self, fail_on=()):
        self.moves = []
        self.fail_on = set(fail_on)

    def to(self, device):
        self.moves.append(device)
        if device in self.fail_on:
            raise RuntimeError(f"no {device} for you")
        return self


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.delenv(dd.ENV_VAR, raising=False)
    monkeypatch.setattr(dd, "_PLACED", {})
    # str device instead of torch.device, so torch is never imported
    monkeypatch.setattr(dd, "_move", lambda pipeline, device: pipeline.to(device))


def _mps(monkeypatch, available: bool):
    monkeypatch.setattr(dd, "_mps_available", lambda: available)


def test_auto_moves_to_mps_when_available(monkeypatch):
    _mps(monkeypatch, True)
    p = _FakePipeline()
    assert dd.place_pipeline(p) == "mps"
    assert p.moves == ["mps"]


def test_auto_stays_on_cpu_without_mps(monkeypatch):
    _mps(monkeypatch, False)
    p = _FakePipeline()
    assert dd.place_pipeline(p) == "cpu"
    assert "mps" not in p.moves


@pytest.mark.parametrize("value", ["cpu", "CPU", " cpu "])
def test_cpu_override_honoured(monkeypatch, value):
    _mps(monkeypatch, True)
    monkeypatch.setenv(dd.ENV_VAR, value)
    p = _FakePipeline()
    assert dd.place_pipeline(p) == "cpu"
    assert "mps" not in p.moves


def test_mps_override_without_mps_falls_back_to_cpu(monkeypatch):
    _mps(monkeypatch, False)
    monkeypatch.setenv(dd.ENV_VAR, "mps")
    p = _FakePipeline()
    assert dd.place_pipeline(p) == "cpu"
    assert "mps" not in p.moves


def test_unknown_override_means_auto(monkeypatch):
    _mps(monkeypatch, True)
    monkeypatch.setenv(dd.ENV_VAR, "cuda")
    assert dd.resolve_device() == "mps"


def test_move_failure_falls_back_to_cpu(monkeypatch):
    _mps(monkeypatch, True)
    p = _FakePipeline(fail_on={"mps"})
    assert dd.place_pipeline(p) == "cpu"
    assert p.moves == ["mps", "cpu"]  # tried mps, then put back on cpu


def test_move_failure_never_raises_even_if_cpu_move_fails(monkeypatch):
    _mps(monkeypatch, True)
    p = _FakePipeline(fail_on={"mps", "cpu"})
    assert dd.place_pipeline(p) == "cpu"


# --------------------------------------------------------------------------- install()
@pytest.fixture()
def upstream(monkeypatch):
    """Stand-in mlx_qwen3_asr with the upstream cache + by-name import shape."""
    pkg = types.ModuleType("mlx_qwen3_asr")
    diar = types.ModuleType("mlx_qwen3_asr.diarization")
    tr = types.ModuleType("mlx_qwen3_asr.transcribe")
    diar.cache = {}
    diar.loads = 0
    diar.fail_infer_on = set()

    def _load_pyannote_pipeline():
        if "k" not in diar.cache:
            diar.loads += 1
            diar.cache["k"] = _FakePipeline()
        return diar.cache["k"]

    def infer_speaker_turns(audio, *, sr, config, _pipeline=None):
        pipeline = _pipeline or diar._load_pyannote_pipeline()
        if pipeline.moves and pipeline.moves[-1] in diar.fail_infer_on:
            raise RuntimeError("boom on " + pipeline.moves[-1])
        return [{"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0}]

    diar._load_pyannote_pipeline = _load_pyannote_pipeline
    diar.infer_speaker_turns = infer_speaker_turns
    tr.infer_speaker_turns = infer_speaker_turns  # `from .diarization import ...`
    pkg.diarization = diar
    pkg.transcribe = lambda *a, **k: None  # upstream re-exports a function by this name
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", pkg)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.diarization", diar)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.transcribe", tr)
    return diar, tr


def test_install_moves_cached_pipeline_once(monkeypatch, upstream):
    diar, tr = upstream
    _mps(monkeypatch, True)
    assert dd.install() is True
    assert dd.install() is True  # idempotent: no double wrapping
    p1 = diar._load_pyannote_pipeline()
    p2 = diar._load_pyannote_pipeline()
    assert p1 is p2 is diar.cache["k"]  # upstream cache untouched
    assert diar.loads == 1
    assert p1.moves == ["mps"]  # moved exactly once
    assert tr.infer_speaker_turns is diar.infer_speaker_turns


def test_install_reaches_transcribe_by_name_import(monkeypatch, upstream):
    diar, tr = upstream
    _mps(monkeypatch, True)
    dd.install()
    tr.infer_speaker_turns(None, sr=16000, config=None)
    assert diar.cache["k"].moves == ["mps"]


def test_inference_failure_on_gpu_retries_on_cpu(monkeypatch, upstream):
    diar, tr = upstream
    _mps(monkeypatch, True)
    diar.fail_infer_on = {"mps"}
    dd.install()
    turns = tr.infer_speaker_turns(None, sr=16000, config=None)
    assert turns and turns[0]["speaker"] == "SPEAKER_00"
    assert diar.cache["k"].moves == ["mps", "cpu"]
    # later calls go straight to cpu, no second retry dance
    tr.infer_speaker_turns(None, sr=16000, config=None)
    assert diar.cache["k"].moves == ["mps", "cpu"]


def test_inference_failure_on_cpu_is_not_swallowed(monkeypatch, upstream):
    diar, tr = upstream
    monkeypatch.setenv(dd.ENV_VAR, "cpu")
    diar.fail_infer_on = {"cpu"}
    dd.install()
    p = diar._load_pyannote_pipeline()
    p.moves.append("cpu")  # simulate a pipeline sitting on cpu
    with pytest.raises(RuntimeError, match="boom"):
        tr.infer_speaker_turns(None, sr=16000, config=None)


def test_install_without_upstream_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", None)  # import -> ImportError
    # Also the submodules install() imports: once any test has imported them,
    # sys.modules would hand them back past the masked package.
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.diarization", None)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.transcribe", None)
    assert dd.install() is False


# --------------------------------------------------------------------------- CLI path
def test_diarize_cli_uses_mynah_wrapper_module(monkeypatch, tmp_path):
    """`mynah transcribe --diarize` must run the wrapper, same args as upstream."""
    from mynah.meetings import flow

    seen = {}

    def fake_run(cmd, env, capture_output, text):
        seen["cmd"] = cmd
        return types.SimpleNamespace(returncode=0, stdout="hi", stderr="")

    monkeypatch.setattr(flow.subprocess, "run", fake_run)
    monkeypatch.setattr(flow, "resolve_token", lambda _t: None)
    cfg = types.SimpleNamespace(
        instance_by_role=lambda role: None,
        diarization=types.SimpleNamespace(token=None),
        hf_home=lambda: tmp_path,  # where the meeting model's weights are looked up
    )
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"")
    flow._diarize_cli(cfg, audio, "meeting", None, "json", str(tmp_path))
    cmd = seen["cmd"]
    assert cmd[1:3] == ["-m", "mynah._diarize_cli"]
    assert cmd[3] == str(audio)
    assert cmd[4:] == ["--model", cmd[5], "--diarize", "-f", "json", "-o", str(tmp_path)]


def test_diarize_cli_module_installs_then_hands_off(monkeypatch, upstream):
    import mynah._diarize_cli as entry

    calls = []
    monkeypatch.setattr(dd, "install", lambda: calls.append("install") or True)
    cli = types.ModuleType("mlx_qwen3_asr.cli")
    cli.main = lambda: calls.append("upstream") or None
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.cli", cli)
    assert entry.main() is None
    assert calls == ["install", "upstream"]
