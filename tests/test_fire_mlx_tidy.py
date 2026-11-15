"""Second FireRed engine (MLX build) + the text-tidy stage. Fakes only: no weights."""
from __future__ import annotations

import json
import re
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from mynah import tidy as tidy_mod
from mynah._fire_serve import PRIMARY_NAME_MLX, FireService

TERMS = tidy_mod.load_terms(extra_file=Path("/nonexistent/terms.txt"))


def T(s):
    return tidy_mod.tidy(s, TERMS)


# ----------------------------------------------------------------------- tidy
@pytest.mark.parametrize("raw,want", [
    ("TODAY IS TUESDAY THE DAY AFTER TOMORROW IS WEDNESDAY",
     "Today is Tuesday. The day after tomorrow is Wednesday."),
    ("this is a test of the voice input", "This is a test of the voice input."),
    ("WHAT TIME IS IT", "What time is it?"),
    ("我现在用 PYTHON 写一个 API", "我现在用 Python 写一个 API。"),
    ("然后 OK 了", "然后 OK 了。"),
    ("我有 3 个 IPHONE", "我有 3 个 iPhone。"),
    ("打开 GITHUB 看一下 PR", "打开 GitHub 看一下 PR。"),
    ("你好吗", "你好吗？"),
    ("今天天气很好", "今天天气很好。"),
    ("我用 VOICEINK 和 MACWHISPER 做听写", "我用 VoiceInk 和 MacWhisper 做听写。"),
    ("i think the weather is good", "I think the weather is good."),
    ("I'M SURE I'LL GO", "I'm sure I'll go."),
    ("版本 3.5 比 2.1 快 20%", "版本 3.5 比 2.1 快 20%。"),
])
def test_tidy_fixtures(raw, want):
    assert T(raw) == want


@pytest.mark.parametrize("clean", [
    "Hello world.",
    "Hello world. 你好。",
    "升级好了，然后菜单点选是 OK 了。",
    "我在用 iPhone 和 macOS。",
    "Today is Tuesday. The day after tomorrow is Wednesday.",
    "你好！",
    "Is this clean?",
    "",
])
def test_already_clean_passes_through_unchanged(clean):
    assert T(clean) == clean


@pytest.mark.parametrize("raw", [
    "TODAY IS TUESDAY THE DAY AFTER TOMORROW IS WEDNESDAY", "我现在用 PYTHON 写 API 然后 OK",
    "你好吗", "这个 3 号 VERSION 2.0 不对", "i think the weather is good today so we should go outside now",
])
def test_tidy_is_idempotent(raw):
    once = T(raw)
    assert T(once) == once


@pytest.mark.parametrize("raw", [
    "我现在用 PYTHON 写 2 个 API 共 15 行 然后 OK",
    "今天是 2026 年 10 月 18 日 温度 23.5 度",
    "THE 3 CATS AND 12 DOGS 说了 你好",
])
def test_chinese_and_digits_are_never_changed(raw):
    keep = lambda s: re.findall(r"[㐀-鿿]|\d+(?:\.\d+)?", s)  # noqa: E731
    assert keep(T(raw)) == keep(raw)


def test_only_case_and_punctuation_change():
    raw = "我现在用 PYTHON 写一个 API 然后 OK 了"
    strip = lambda s: re.sub(r"[^\w]", "", s).lower()  # noqa: E731
    assert strip(T(raw)) == strip(raw)


def test_user_terms_extend_the_list(tmp_path):
    f = tmp_path / "terms.txt"
    f.write_text("# mine\nNASA\nSwiftUI  # trailing comment\n", encoding="utf-8")
    terms = tidy_mod.load_terms(extra_file=f)
    assert tidy_mod.tidy("我在 NASA 用 SWIFTUI", terms) == "我在 NASA 用 SwiftUI。"
    # a broken / missing file never breaks tidy
    assert tidy_mod.load_terms(extra_file=tmp_path / "nope.txt")["api"] == "API"


def test_ambiguous_common_words_are_not_hijacked():
    assert T("WE MAY GO TO MARCH") == "We may go to march."


def test_lowercase_mlx_style_output():
    assert T("今天 tuesday 然后 ok") == "今天 Tuesday 然后 OK。"


# ------------------------------------------------------------ service wiring
class Spy:
    def __init__(self, text="", raises=False):
        self.text, self.raises, self.calls = text, raises, 0

    def __call__(self, x):
        self.calls += 1
        if self.raises:
            raise RuntimeError("boom")
        return self.text


def _tone(peak):
    t = np.arange(16000, dtype=np.float32) / 16000
    return (peak * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_service_tidies_primary_only():
    svc = FireService(Spy("我用 PYTHON"), None, log=lambda m: None,
                      primary_name=PRIMARY_NAME_MLX, tidy=lambda t: T(t))
    assert svc.transcribe(_tone(0.3)) == ("我用 Python。", PRIMARY_NAME_MLX)


def test_service_fallback_output_is_not_tidied():
    svc = FireService(Spy(""), lambda: Spy("qwen text"), log=lambda m: None,
                      primary_name=PRIMARY_NAME_MLX, tidy=lambda t: T(t))
    text, used = svc.transcribe(_tone(0.3))
    assert (text, used) == ("qwen text", "qwen3-asr-0.6b")


def test_tidy_failure_returns_raw_text():
    def bad(_):
        raise ValueError("x")
    svc = FireService(Spy("RAW"), None, log=lambda m: None, tidy=bad)
    assert svc.transcribe(_tone(0.3))[0] == "RAW"


def test_tidy_off_leaves_text():
    svc = FireService(Spy("RAW TEXT"), None, log=lambda m: None)
    assert svc.transcribe(_tone(0.3))[0] == "RAW TEXT"


def test_mlx_runs_on_one_thread_for_build_and_inference(fire_key):
    """MLX binds GPU streams per thread: the factory and every call must share one."""
    import threading
    from fastapi.testclient import TestClient

    from mynah._fire_serve import create_app

    seen = {}

    class Eng:
        def __call__(self, x):
            seen["call"] = threading.get_ident()
            return "ok"

    def factory():
        seen["build"] = threading.get_ident()
        return FireService(Eng(), None, log=lambda m: None, primary_name=PRIMARY_NAME_MLX)

    app = create_app(factory, api_keys={fire_key}, model_name=PRIMARY_NAME_MLX,
                     loader=lambda p: _tone(0.3))
    with TestClient(app) as c:
        r = c.post("/v1/audio/transcriptions", headers={"Authorization": f"Bearer {fire_key}"},
                   files={"file": ("a.wav", b"RIFFxxxx", "audio/wav")})
        assert r.status_code == 200 and r.json()["engine"] == PRIMARY_NAME_MLX
        m = c.get("/v1/models", headers={"Authorization": f"Bearer {fire_key}"}).json()
        assert m["data"][0]["id"] == PRIMARY_NAME_MLX
    assert seen["build"] == seen["call"]


# -------------------------------------------------------- registry / backends
def test_registry_has_the_mlx_firered_entry():
    from mynah.backends import get_backend
    from mynah.models import registry

    m = registry.get("fireredasr2-aed-mlx")
    assert m.display_name == "FireRed ASR 2 (MLX)"
    assert m.engine == "fireredasr-mlx" and m.advanced and registry.is_selectable(m)
    assert m.hf_repo == "mlx-community/FireRedASR2-AED-mlx"
    assert m.license == "Apache-2.0" and "FireRed" in m.attribution and "mlx-community" in m.attribution
    assert m.approx_bytes >= 4_565_783_672 + 335_000  # measured: weights + small files
    assert get_backend("fireredasr-mlx").id == "fireredasr-mlx"
    with pytest.raises(KeyError):
        get_backend("fireredasr-sherpa")
    with pytest.raises(KeyError):
        registry.get("fireredasr2-aed")
    assert "fireredasr2-aed-mlx" not in [x.id for x in registry.by_role("dictation")]


def test_mlx_not_in_bulk_downloads():
    from mynah import cli

    specs = cli._select_download_specs(Namespace(all=True, role=None, id=None), None)
    assert "fireredasr2-aed-mlx" not in [s.id for s in specs]
    named = cli._select_download_specs(Namespace(all=False, role=None, id="fireredasr2-aed-mlx"), None)
    assert [s.id for s in named] == ["fireredasr2-aed-mlx"]


def test_notices_cover_mlx_build():
    from mynah.models import notices

    text = notices.render_notices()
    assert "fireredasr2-aed-mlx" in text and "mlx-community" in text


def test_mlx_backend_command_line(monkeypatch):
    from mynah.backends import fireredasr_mlx as mod
    from mynah.backends.base import ServeSpec

    got = {}
    monkeypatch.setattr(mod.subprocess, "Popen", lambda cmd, **kw: got.update(cmd=cmd, env=kw["env"]))
    mod.FireRedMlxBackend().serve(
        ServeSpec(model_repo="r/m", port=1, api_key="k", role="dictation", dtype="float16",
                  extra_args=("--tidy", "off")), stdout=None, stderr=None)
    cmd = got["cmd"]
    assert cmd[cmd.index("--runtime") + 1] == "mlx" and cmd[cmd.index("--dtype") + 1] == "float16"
    assert cmd[-2:] == ["--tidy", "off"] and got["env"]["HF_HUB_OFFLINE"] == "1"


def test_sherpa_runtime_is_rejected_by_argparse():
    from mynah._fire_serve import main

    with pytest.raises(SystemExit) as ei:
        main(["--runtime", "sherpa", "--api-key", "k"])
    assert ei.value.code != 0


def test_runtime_missing_message_for_mlx(monkeypatch):
    import importlib.util

    from mynah import cli
    from mynah.models import registry

    monkeypatch.setattr(importlib.util, "find_spec", lambda n: None)
    assert "mlx-audio" in cli._runtime_missing(registry.get("fireredasr2-aed-mlx"))


# ------------------------------------------------ models tidy / models_report
@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    (tmp_path / "hf" / "hub").mkdir(parents=True)
    from mynah import config
    config.init()
    return tmp_path


def _tidy_cmd(capsys, state):
    from mynah import cli
    capsys.readouterr()
    rc = cli.cmd_models(Namespace(models_cmd="tidy", state=state, json=True))
    return rc, json.loads(capsys.readouterr().out)


def test_models_tidy_roundtrip_and_report(env, capsys):
    from mynah import appapi, config

    assert appapi.models_report()["tidy_text"] is False  # Qwen active: nothing to tidy
    before = (env / "home" / "config.toml").read_text()
    rc, out = _tidy_cmd(capsys, "off")
    assert rc == 0 and out["tidy_text"] is False and out["applies_to"] is False
    assert config.load().instance_by_role("dictation").tidy_text is False
    rc, out = _tidy_cmd(capsys, "on")
    assert rc == 0 and out["tidy_text"] is True
    assert config.load().instance_by_role("dictation").tidy_text is True
    assert appapi.models_report()["tidy_text"] is True
    # other lines survive; only the one tidy_text line was added
    after = (env / "home" / "config.toml").read_text()
    assert after.count("\n") == before.count("\n") + 1
    assert after.count("tidy_text") == 1
    rc, out = _tidy_cmd(capsys, "on")
    assert out["changed"] is False


def test_tidy_default_follows_engine():
    from mynah.config import InstanceCfg

    assert InstanceCfg(role="d", engine="fireredasr-mlx").tidy_effective is True
    assert InstanceCfg(role="d", engine="qwen3-mlx").tidy_effective is False
    assert InstanceCfg(role="d", engine="fireredasr-mlx", tidy_text=False).tidy_effective is False


def test_tidy_flag_reaches_engine_args_and_spawn_signature():
    from mynah.config import InstanceCfg
    from mynah.supervisor.manager import _spawn_signature

    class C:
        class server:
            host, api_key = "h", "k"

        @staticmethod
        def hf_home():
            return "/x"

    a = InstanceCfg(role="d", engine="fireredasr-mlx", model="fireredasr2-aed-mlx")
    b = InstanceCfg(role="d", engine="fireredasr-mlx", model="fireredasr2-aed-mlx", tidy_text=False)
    assert _spawn_signature(C, a) != _spawn_signature(C, b)


def test_bad_bool_edit_rejected(env):
    from mynah import config

    with pytest.raises(config.ConfigError):
        config.set_instance_fields("nope", {"tidy_text": True})
