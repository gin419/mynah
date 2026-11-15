"""Choosable FireRed fallback: qwen3-asr-0.6b | qwen3-asr-1.7b | off. Fakes only."""
from __future__ import annotations

import json
from argparse import Namespace

import numpy as np
import pytest

from mynah._fire_serve import (FALLBACK_NAME, FALLBACK_NAME_17B, FireEngineError, FireService,
                               build_meeting_forward, create_app)

PRIMARY = "fireredasr2-aed-mlx"


class Spy:
    def __init__(self, text="", raises=False):
        self.text, self.raises, self.calls = text, raises, 0

    def __call__(self, x):
        self.calls += 1
        if self.raises:
            raise RuntimeError("boom")
        return self.text


def tone(peak=0.3):
    t = np.arange(16000, dtype=np.float32) / 16000
    return (peak * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def svc(primary, fallback, factory=None, forward=None, logs=None):
    return FireService(primary, factory, log=(logs.append if logs is not None else (lambda m: None)),
                       fallback=fallback, forward=forward)


# ---------------------------------------------------------------- 0.6B default
def test_default_is_the_in_process_06b():
    logs = []
    s = FireService(Spy(""), lambda: Spy("q06"), log=logs.append)
    assert s.fallback == FALLBACK_NAME
    assert s.transcribe(tone()) == ("q06", FALLBACK_NAME)
    assert any("FALLBACK to qwen3-asr-0.6b" in m for m in logs)


# ---------------------------------------------------------------------- 1.7B
def test_17b_forwards_and_never_loads_a_local_model():
    loaded, fwd = [], Spy("from meeting")
    s = svc(Spy(""), FALLBACK_NAME_17B, factory=lambda: loaded.append(1) or Spy("x"), forward=fwd)
    assert s.transcribe(tone()) == ("from meeting", FALLBACK_NAME_17B)
    assert fwd.calls == 1 and not loaded


def test_17b_on_primary_exception_forwards():
    s = svc(Spy(raises=True), FALLBACK_NAME_17B, forward=Spy("saved"))
    assert s.transcribe(tone()) == ("saved", FALLBACK_NAME_17B)


def test_17b_forward_failure_on_empty_falls_through_to_empty():
    logs = []
    s = svc(Spy(""), FALLBACK_NAME_17B, forward=Spy(raises=True), logs=logs)
    assert s.transcribe(tone()) == ("", PRIMARY)
    assert any("forward failed" in m for m in logs)


def test_17b_forward_failure_on_engine_error_is_a_clean_error():
    s = svc(Spy(raises=True), FALLBACK_NAME_17B, forward=Spy(raises=True))
    with pytest.raises(FireEngineError):
        s.transcribe(tone())


def test_17b_without_a_meeting_url_degrades_like_a_failed_forward():
    assert svc(Spy(""), FALLBACK_NAME_17B).transcribe(tone()) == ("", PRIMARY)


def test_good_result_never_touches_any_fallback():
    for target in (FALLBACK_NAME, FALLBACK_NAME_17B, "off"):
        fwd, factory_calls = Spy("no"), []
        s = svc(Spy("good"), target, factory=lambda: factory_calls.append(1) or Spy("no"), forward=fwd)
        assert s.transcribe(tone()) == ("good", PRIMARY)
        assert fwd.calls == 0 and not factory_calls


def test_silence_skips_every_fallback():
    for target in (FALLBACK_NAME, FALLBACK_NAME_17B, "off"):
        fwd = Spy("no")
        s = svc(Spy(""), target, factory=lambda: Spy("no"), forward=fwd)
        assert s.transcribe(np.zeros(16000, np.float32)) == ("", PRIMARY)
        assert fwd.calls == 0


# ------------------------------------------------------------------------ off
def test_off_returns_the_empty_result_honestly():
    factory_calls = []
    s = svc(Spy(""), "off", factory=lambda: factory_calls.append(1) or Spy("no"), forward=Spy("no"))
    assert s.transcribe(tone()) == ("", PRIMARY) and not factory_calls


def test_off_engine_exception_is_a_clean_error():
    s = svc(Spy(raises=True), "off")
    with pytest.raises(FireEngineError):
        s.transcribe(tone())


def test_unknown_target_rejected():
    with pytest.raises(ValueError):
        FireService(Spy(""), None, fallback="gpt")


def test_http_off_exception_is_502_not_a_crash(fire_key):
    from fastapi.testclient import TestClient

    app = create_app(lambda: svc(Spy(raises=True), "off"), api_keys={fire_key}, loader=lambda p: tone())
    with TestClient(app) as c:
        r = c.post("/v1/audio/transcriptions", headers={"Authorization": f"Bearer {fire_key}"},
                   files={"file": ("a.wav", b"RIFFxxxx", "audio/wav")})
        assert r.status_code == 502
        assert c.get("/health").status_code == 200  # process still up


def test_http_engine_field_says_who_answered(fire_key):
    from fastapi.testclient import TestClient

    app = create_app(lambda: svc(Spy(""), FALLBACK_NAME_17B, forward=Spy("meeting says")),
                     api_keys={fire_key}, loader=lambda p: tone())
    with TestClient(app) as c:
        r = c.post("/v1/audio/transcriptions", headers={"Authorization": f"Bearer {fire_key}"},
                   files={"file": ("a.wav", b"RIFFxxxx", "audio/wav")})
        assert r.json() == {"text": "meeting says", "engine": FALLBACK_NAME_17B}


# ------------------------------------------------------------ the HTTP forward
def test_meeting_forward_posts_wav_with_key_and_strips_speaker_labels(monkeypatch):
    import httpx

    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"text": "〔发言人1〕 你好 world"}

    def fake_post(url, headers, files, data, timeout):
        seen.update(url=url, headers=headers, wav=files["file"][1][:4], timeout=timeout)
        return Resp()

    monkeypatch.setattr(httpx, "post", fake_post)
    out = build_meeting_forward("http://127.0.0.1:8766/", "KEY", timeout=7)(tone())
    assert out == "你好 world"
    assert seen["url"] == "http://127.0.0.1:8766/v1/audio/transcriptions"
    assert seen["headers"]["Authorization"] == "Bearer KEY" and seen["wav"] == b"RIFF"
    assert seen["timeout"] == 7


def test_meeting_forward_http_error_raises(monkeypatch):
    import httpx

    class Resp:
        def raise_for_status(self):
            raise httpx.HTTPStatusError("500", request=None, response=None)

    monkeypatch.setattr(httpx, "post", lambda *a, **k: Resp())
    with pytest.raises(httpx.HTTPStatusError):
        build_meeting_forward("http://x", "k")(tone())


# ----------------------------------------------- config / CLI / report / spawn
@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    (tmp_path / "hf" / "hub").mkdir(parents=True)
    from mynah import config
    config.init()
    return tmp_path


def _run(capsys, target):
    from mynah import cli
    capsys.readouterr()
    rc = cli.cmd_models(Namespace(models_cmd="fallback", target=target, json=True))
    return rc, json.loads(capsys.readouterr().out)


def _seed_17b(env):
    snap = env / "hf" / "hub" / "models--Qwen--Qwen3-ASR-1.7B" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "w.bin").write_bytes(b"\0" * 3_000_000_000 if False else b"\0" * 10)


def test_default_report_key(env):
    from mynah import appapi

    assert appapi.models_report()["dictation_fallback"] == "qwen3-asr-0.6b"


def test_cli_round_trip_06b_off_06b(env, capsys):
    from mynah import appapi, config

    before = (env / "home" / "config.toml").read_text()
    rc, out = _run(capsys, "off")
    assert rc == 0 and out == {"dictation_fallback": "off", "changed": True, "applies_to": False}
    assert config.load().instance_by_role("dictation").fallback == "off"
    assert appapi.models_report()["dictation_fallback"] == "off"
    rc, out = _run(capsys, "off")
    assert out["changed"] is False
    rc, out = _run(capsys, "qwen3-asr-0.6b")
    assert rc == 0 and appapi.models_report()["dictation_fallback"] == "qwen3-asr-0.6b"
    after = (env / "home" / "config.toml").read_text()
    assert after.replace('fallback = "qwen3-asr-0.6b"\n', "") == before  # only that line differs


def test_17b_refused_when_not_downloaded(env, capsys):
    from mynah import config

    rc, out = _run(capsys, "qwen3-asr-1.7b")
    assert rc == 3 and out["error"] == "not_downloaded"
    assert config.load().instance_by_role("dictation").fallback == "qwen3-asr-0.6b"


def test_17b_refused_when_meeting_disabled(env, capsys, monkeypatch):
    from mynah import cli
    from mynah.models import registry

    monkeypatch.setattr("mynah.models.status",
                        lambda spec, hf: Namespace(present=True, on_disk_bytes=1))
    rc, out = _run(capsys, "qwen3-asr-1.7b")
    assert rc == 3 and out["error"] == "meeting_disabled" and "meeting" in out["detail"]


def test_17b_accepted_when_ready_and_reaches_engine_args(env, capsys, monkeypatch):
    from mynah import config
    from mynah.supervisor.instance import fire_extra_args
    from mynah.supervisor.manager import _spawn_signature

    monkeypatch.setattr("mynah.models.status",
                        lambda spec, hf: Namespace(present=True, on_disk_bytes=1))
    from mynah import cli
    # what `mynah instance enable meeting` does
    assert cli.cmd_instance(Namespace(instance_cmd="enable", role="meeting", enable=True)) == 0
    assert config.load().instance_by_role("meeting").enabled
    rc, out = _run(capsys, "qwen3-asr-1.7b")
    assert rc == 0 and out["dictation_fallback"] == "qwen3-asr-1.7b"
    cfg = config.load()
    d = cfg.instance_by_role("dictation")
    d.engine = "fireredasr-mlx"
    args = fire_extra_args(cfg, d)
    assert args[args.index("--fallback") + 1] == "qwen3-asr-1.7b"
    assert args[args.index("--fallback-url") + 1] == "http://127.0.0.1:8766"
    d2 = config.InstanceCfg(**{**d.__dict__, "fallback": "off"})
    assert _spawn_signature(cfg, d) != _spawn_signature(cfg, d2)  # change => engine restart


def test_non_fire_engines_get_no_extra_args(env):
    from mynah import config
    from mynah.supervisor.instance import fire_extra_args

    cfg = config.load()
    assert fire_extra_args(cfg, cfg.instance_by_role("dictation")) == ()


def test_fire_defaults_pass_fallback_flag(env):
    from mynah import config
    from mynah.supervisor.instance import fire_extra_args

    cfg = config.load()
    d = config.InstanceCfg(role="dictation", engine="fireredasr-mlx")
    assert fire_extra_args(cfg, d) == ("--fallback", "qwen3-asr-0.6b")


def test_bad_value_in_config_degrades_to_default():
    from mynah.config import InstanceCfg

    assert InstanceCfg(role="d", fallback="weird").fallback_effective == "qwen3-asr-0.6b"
