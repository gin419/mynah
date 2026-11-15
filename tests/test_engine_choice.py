"""TASK-162: choosing the dictation engine; FireRedASR2-AED as an optional extra.

No model weights are needed anywhere in here: engines are fakes, HF_HOME is a
throwaway dir seeded with a fake cached model.
"""
import json
from argparse import Namespace

import numpy as np
import pytest

from mynah import audio_norm
from mynah._fire_serve import FALLBACK_NAME, PRIMARY_NAME, FireService


# ------------------------------------------------------------- normalisation
def _tone(amp, n=16000):
    return (amp * np.sin(np.linspace(0, 400, n))).astype(np.float32)


def test_quiet_clip_is_brought_to_target_peak():
    x = _tone(0.055)  # the 5.5 % clip from task-160
    y, gain = audio_norm.normalise_level(x)
    assert audio_norm.peak_of(y) == pytest.approx(0.9, abs=1e-3)
    assert gain == pytest.approx(0.9 / audio_norm.peak_of(x), rel=1e-3)
    assert y.dtype == np.float32


def test_gain_is_capped():
    x = _tone(0.005)  # would need ~180x
    y, gain = audio_norm.normalise_level(x)
    assert gain == audio_norm.MAX_GAIN
    assert audio_norm.peak_of(y) == pytest.approx(0.005 * audio_norm.MAX_GAIN, rel=1e-2)


@pytest.mark.parametrize("x", [np.zeros(16000, np.float32), _tone(5e-4), np.zeros(0, np.float32)])
def test_silence_is_never_amplified(x):
    y, gain = audio_norm.normalise_level(x)
    assert gain == 1.0
    assert np.array_equal(y, x)


def test_loud_audio_is_left_alone():
    x = _tone(0.95)
    y, gain = audio_norm.normalise_level(x)
    assert gain == 1.0 and np.array_equal(x, y)


def test_nonfinite_samples_do_not_crash():
    x = _tone(0.1)
    x[10] = np.nan
    x[11] = np.inf
    y, _ = audio_norm.normalise_level(x)
    assert np.all(np.isfinite(y))


def test_split_for_engine_short_and_long():
    sr = audio_norm.SAMPLE_RATE
    assert len(audio_norm.split_for_engine(np.ones(10 * sr, np.float32))) == 1
    long = np.ones(130 * sr, np.float32)
    long[int(40 * sr):int(40.3 * sr)] = 0.0  # a pause inside the search window
    parts = audio_norm.split_for_engine(long)
    assert all(p.shape[0] <= 45 * sr for p in parts)
    assert sum(p.shape[0] for p in parts) == long.shape[0]  # nothing lost
    assert 39.9 * sr < parts[0].shape[0] < 40.4 * sr  # cut landed in the pause


def test_join_texts():
    assert audio_norm.join_texts(["你好", " 世界 ", ""]) == "你好世界"
    assert audio_norm.join_texts(["hello", "world"]) == "hello world"


# ------------------------------------------------------- empty -> fallback
class Spy:
    def __init__(self, ret="", raises=False):
        self.ret, self.raises, self.calls, self.peaks = ret, raises, 0, []

    def __call__(self, samples):
        self.calls += 1
        self.peaks.append(audio_norm.peak_of(samples))
        if self.raises:
            raise RuntimeError("boom")
        return self.ret


def test_primary_sees_normalised_audio():
    primary = Spy("你好")
    svc = FireService(primary, None, log=lambda m: None)
    text, used = svc.transcribe(_tone(0.05))
    assert (text, used) == ("你好", PRIMARY_NAME)
    assert primary.peaks[0] == pytest.approx(0.9, abs=1e-3)


def test_empty_result_falls_back_lazily_and_logs():
    primary, fb, logs, built = Spy(""), Spy("fallback text"), [], []

    def factory():
        built.append(1)
        return fb

    svc = FireService(primary, factory, log=logs.append)
    assert not svc.fallback_loaded
    text, used = svc.transcribe(_tone(0.05))
    assert (text, used) == ("fallback text", FALLBACK_NAME)
    assert svc.fallback_loaded and svc.fallback_count == 1
    assert any("FALLBACK" in m for m in logs)
    svc.transcribe(_tone(0.05))
    assert len(built) == 1  # loaded once, reused


def test_whitespace_result_counts_as_empty():
    svc = FireService(Spy("  \n "), lambda: Spy("ok"), log=lambda m: None)
    assert svc.transcribe(_tone(0.2)) == ("ok", FALLBACK_NAME)


def test_good_result_never_loads_the_fallback():
    built = []

    def factory():
        built.append(1)
        return Spy("x")

    svc = FireService(Spy("good"), factory, log=lambda m: None)
    assert svc.transcribe(_tone(0.2)) == ("good", PRIMARY_NAME)
    assert not built


def test_primary_exception_falls_back():
    svc = FireService(Spy(raises=True), lambda: Spy("saved"), log=lambda m: None)
    assert svc.transcribe(_tone(0.2)) == ("saved", FALLBACK_NAME)


def test_pure_silence_is_empty_without_loading_fallback():
    built = []

    def factory():
        built.append(1)
        return Spy("x")

    svc = FireService(Spy(""), factory, log=lambda m: None)
    assert svc.transcribe(np.zeros(16000, np.float32)) == ("", PRIMARY_NAME)
    assert not built


def test_fallback_unavailable_or_crashing_still_returns_valid_empty():
    attempts = []

    def no_model():
        attempts.append(1)
        raise FileNotFoundError("not cached")

    svc = FireService(Spy(""), no_model, log=lambda m: None)
    assert svc.transcribe(_tone(0.2)) == ("", PRIMARY_NAME)
    assert svc.transcribe(_tone(0.2)) == ("", PRIMARY_NAME)
    assert len(attempts) == 1  # does not retry a failed load on every request
    svc2 = FireService(Spy(""), lambda: Spy(raises=True), log=lambda m: None)
    assert svc2.transcribe(_tone(0.2))[0] == ""


def test_odd_input_does_not_crash():
    svc = FireService(Spy("x"), None, log=lambda m: None)
    assert svc.transcribe(np.zeros(0, np.float32)) == ("", PRIMARY_NAME)
    assert svc.transcribe(np.array([np.nan] * 100, np.float32))[1] == PRIMARY_NAME


def test_http_surface_with_fakes(fire_key):
    from starlette.testclient import TestClient
    from mynah._fire_serve import create_app

    svc = FireService(Spy("你好 world"), None, log=lambda m: None)
    app = create_app(lambda: svc, api_keys={fire_key}, loader=lambda p: _tone(0.3))
    hdr = {"Authorization": f"Bearer {fire_key}"}
    with TestClient(app) as c:
        assert c.get("/v1/models").status_code == 401
        assert c.get("/v1/models", headers=hdr).status_code == 200
        assert c.get("/health").json()["ready"] is True
        r = c.post("/v1/audio/transcriptions", headers=hdr, files={"file": ("a.wav", b"RIFFxx")})
        assert r.status_code == 200 and r.json()["text"] == "你好 world"
        r = c.post("/v1/audio/transcriptions", headers=hdr,
                   files={"file": ("a.wav", b"RIFFxx")}, data={"response_format": "text"})
        assert r.text == "你好 world"
        assert c.post("/v1/audio/transcriptions", headers=hdr).status_code == 400
        assert c.post("/v1/audio/transcriptions", headers=hdr,
                      files={"file": ("a.wav", b"")}).status_code == 400


def test_http_undecodable_audio_is_400_not_a_crash(fire_key):
    from starlette.testclient import TestClient
    from mynah._fire_serve import create_app

    def bad(_p):
        raise RuntimeError("ffmpeg failed")

    app = create_app(lambda: FireService(Spy("x"), None), api_keys={fire_key}, loader=bad)
    with TestClient(app) as c:
        r = c.post("/v1/audio/transcriptions", headers={"Authorization": f"Bearer {fire_key}"},
                   files={"file": ("a.bin", b"garbage")})
        assert r.status_code == 400
        assert c.get("/health").status_code == 200  # still alive


# ------------------------------------------------------------------ registry
def test_registry_entry_for_fireredasr2():
    from mynah.models import registry

    s = registry.get("fireredasr2-aed-mlx")
    assert s.display_name == "FireRed ASR 2 (MLX)"
    assert s.engine == "fireredasr-mlx" and s.advanced and s.role == "dictation"
    assert s.license == "Apache-2.0" and "Xiaohongshu" in s.attribution and "FireRed" in s.attribution
    assert s.approx_bytes >= 4_565_783_672 + 335_000  # measured weights + small files
    assert registry.is_selectable(s)
    from mynah.backends import get_backend
    assert get_backend("fireredasr-mlx").id == "fireredasr-mlx"


def test_advanced_models_are_excluded_from_bulk_selection():
    from mynah import cli
    from mynah.models import registry

    assert "fireredasr2-aed-mlx" not in [m.id for m in registry.by_role("dictation")]
    specs = cli._select_download_specs(Namespace(all=True, role=None, id=None), None)
    assert "fireredasr2-aed-mlx" not in [s.id for s in specs]
    named = cli._select_download_specs(Namespace(all=False, role=None, id="fireredasr2-aed-mlx"), None)
    assert [s.id for s in named] == ["fireredasr2-aed-mlx"]


def test_notices_cover_the_new_model():
    from mynah.models import notices

    text = notices.render_notices()
    assert "fireredasr2-aed-mlx" in text and "Xiaohongshu" in text


# ------------------------------------------------------------- models use / report
@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    hf = tmp_path / "hf"
    monkeypatch.setenv("HF_HOME", str(hf))
    (hf / "hub").mkdir(parents=True)
    from mynah import config
    config.init()
    return hf


def _cfg_text(hf):
    return (hf.parent / "home" / "config.toml").read_text()


def _seed(hf, repo_id, size):
    """A model Mynah finished downloading: weights plus the completion marker
    (TASK-172) — without it a cache this far under its estimate is partial.

    Sparse: `status()` counts `st_size`, and the MLX weights are 4.6 GB.
    """
    cdir = hf / "hub" / ("models--" + repo_id.replace("/", "--"))
    snap = cdir / "snapshots" / "abc"
    snap.mkdir(parents=True)
    with open(snap / "w.bin", "wb") as fh:
        fh.truncate(size)
    (cdir / ".mynah-complete").write_text("")


def _use(cli, capsys, model_id):
    capsys.readouterr()
    rc = cli.cmd_models(Namespace(models_cmd="use", id=model_id, json=True))
    return rc, json.loads(capsys.readouterr().out)


def _dictation():
    from mynah import config
    i = config.load().instance_by_role("dictation")
    return i.engine, i.model


def test_use_refuses_when_not_downloaded(env, capsys):
    from mynah import cli

    before = _cfg_text(env)
    rc, out = _use(cli, capsys, "fireredasr2-aed-mlx")
    assert rc == 3 and out["error"] == "not_downloaded"
    assert _cfg_text(env) == before
    assert _dictation() == ("qwen3-mlx", "qwen3-asr-0.6b")


def test_use_refuses_without_runtime(env, capsys, monkeypatch):
    from mynah import cli
    from mynah.models import registry

    spec = registry.get("fireredasr2-aed-mlx")
    _seed(env, spec.hf_repo, spec.approx_bytes)
    monkeypatch.setattr(cli, "_runtime_missing", lambda spec: "no runtime")
    rc, out = _use(cli, capsys, "fireredasr2-aed-mlx")
    assert rc == 3 and out["error"] == "runtime_missing"


def test_use_switches_and_reverts(env, capsys, monkeypatch):
    from mynah import appapi, cli, config
    from mynah.models import registry

    monkeypatch.setattr(cli, "_runtime_missing", lambda spec: None)
    spec = registry.get("fireredasr2-aed-mlx")
    _seed(env, spec.hf_repo, spec.approx_bytes)
    _seed(env, "Qwen/Qwen3-ASR-0.6B", 1_000_000_000)
    text_before = _cfg_text(env)

    rc, out = _use(cli, capsys, "fireredasr2-aed-mlx")
    assert rc == 0 and out == {"active_dictation_model": "fireredasr2-aed-mlx",
                               "engine": "fireredasr-mlx", "changed": True}
    assert _dictation() == ("fireredasr-mlx", "fireredasr2-aed-mlx")
    # only the two lines changed: api key, comments, other instances survive
    assert _cfg_text(env).count("\n") == text_before.count("\n")
    cfg = config.load()
    assert cfg.instance_by_role("enhance").model == "qwen3.5-4b"
    assert cfg.instance_by_role("meeting").model == "qwen3-asr-1.7b"
    assert appapi.models_report()["active_dictation_model"] == "fireredasr2-aed-mlx"
    by_id = {m["id"]: m for m in appapi.models_report()["models"]}
    assert by_id["fireredasr2-aed-mlx"]["required"] is True  # now referenced by an enabled instance

    rc, out = _use(cli, capsys, "fireredasr2-aed-mlx")
    assert rc == 0 and out["changed"] is False

    rc, out = _use(cli, capsys, "qwen3-asr-0.6b")
    assert rc == 0 and out["changed"] is True
    assert _cfg_text(env) == text_before
    assert _dictation() == ("qwen3-mlx", "qwen3-asr-0.6b")


def test_use_rejects_unknown_and_non_dictation(env, capsys):
    from mynah import cli

    rc, out = _use(cli, capsys, "nope")
    assert rc == 2 and out["error"] == "unknown_model"
    assert "fireredasr2-aed-mlx" in out["known"]
    assert "fireredasr2-aed" not in out["known"]
    rc, out = _use(cli, capsys, "qwen3-aligner")
    assert rc == 2 and out["error"] == "not_selectable"


def test_use_parses_on_the_real_parser():
    from mynah import cli

    a = cli.build_parser().parse_args(["models", "use", "fireredasr2-aed-mlx", "--json"])
    assert a.models_cmd == "use" and a.id == "fireredasr2-aed-mlx" and a.json is True


def test_set_instance_fields_rejects_bad_input(env):
    from mynah import config

    with pytest.raises(config.ConfigError):
        config.set_instance_fields("nope", {"model": "a"})
    with pytest.raises(config.ConfigError):
        config.set_instance_fields("dictation", {"model": 'a"b'})


def test_models_report_new_keys_and_contract_unchanged(env):
    from mynah import appapi

    rep = appapi.models_report()
    assert rep["active_dictation_model"] == "qwen3-asr-0.6b"
    by_id = {m["id"]: m for m in rep["models"]}
    for m in rep["models"]:
        assert isinstance(m["advanced"], bool) and isinstance(m["selectable"], bool)
        for key in ("id", "role", "engine", "hf_repo", "quant", "approx_gb", "approx_bytes",
                    "present", "on_disk_gb", "on_disk_bytes", "gated", "required",
                    "license", "license_url", "attribution"):
            assert key in m
    f = by_id["fireredasr2-aed-mlx"]
    assert f["advanced"] and f["selectable"] and not f["required"] and not f["present"]
    assert by_id["qwen3-asr-0.6b"]["selectable"] and not by_id["qwen3-asr-0.6b"]["advanced"]
    assert by_id["qwen3-asr-1.7b"]["selectable"]  # meeting-role ASR can still be chosen
    assert not by_id["qwen3.5-4b"]["selectable"] and not by_id["qwen3-aligner"]["selectable"]
    assert by_id["fireredasr2-aed-mlx"]["display_name"] == "FireRed ASR 2 (MLX)"
    assert all(m["display_name"] for m in rep["models"])
    assert appapi.BACKEND_API == 1


def test_sherpa_tag_tokens_are_not_text():
    from mynah._fire_serve import _SPECIAL

    assert _SPECIAL.sub("", "<sil>") == ""
    assert _SPECIAL.sub("", "你好<sil>") == "你好"
