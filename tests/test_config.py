import os

import pytest


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    # reload path-dependent modules is unnecessary: paths.home() reads env live
    yield tmp_path


def test_init_creates_config_with_key(tmp_home):
    from mynah import config, paths

    cfg = config.init()
    assert config.exists()
    assert paths.config_path().exists()
    assert cfg.server.api_key.startswith("sk-mynah-")
    # 0600 perms
    mode = oct(paths.config_path().stat().st_mode)[-3:]
    assert mode == "600"


def test_default_instances(tmp_home):
    from mynah import config

    cfg = config.init()
    roles = {i.role for i in cfg.enabled_instances()}
    # Meetings ship in v2 — a fresh install runs only dictation + enhance.
    assert roles == {"dictation", "enhance"}
    dic = cfg.instance_by_role("dictation")
    meet = cfg.instance_by_role("meeting")
    assert dic.port == 8765 and dic.model == "qwen3-asr-0.6b" and dic.warmup is True
    assert meet.port == 8766 and meet.model == "qwen3-asr-1.7b" and meet.enabled is False


def test_template_matches_default_instances(tmp_home):
    """The TOML template and the code fallback must agree on (role, enabled)."""
    import tomllib

    from mynah import config

    data = tomllib.loads(config.render_default("sk-mynah-test"))
    by_role = {raw["role"]: raw for raw in data["instances"]}
    assert by_role["dictation"]["enabled"] is True
    assert by_role["meeting"]["enabled"] is False  # meetings ship in v2
    assert by_role["enhance"]["enabled"] is True
    template = [(raw["role"], raw.get("enabled", True)) for raw in data["instances"]]
    fallback = [(i.role, i.enabled) for i in config.default_instances()]
    assert template == fallback


def test_render_default_emits_empty_hf_token(tmp_home):
    """The rendered config must ship a blank diarization token, never a real HF token."""
    import tomllib

    from mynah import config

    rendered = config.render_default("sk-mynah-test")
    data = tomllib.loads(rendered)
    assert data["diarization"]["token"] == ""


def test_render_default_has_no_hf_token_literal(tmp_home):
    """No HuggingFace token literal may leak into the rendered config."""
    import re

    from mynah import config

    rendered = config.render_default("sk-mynah-test")
    # Length-bounded match on real HF token shape (hf_ + >=20 chars), NOT a plain
    # "hf_" substring check — the template legitimately contains `hf_home = ""`.
    assert re.search(r"hf_[A-Za-z0-9]{20,}", rendered) is None


def test_load_roundtrip_defaults(tmp_home):
    from mynah import config

    config.init()
    cfg = config.load()
    # Default cleanup migrated from LM Studio to the supervised mlx_lm.server (:8767).
    assert cfg.cleanup.backend == "mlxlm"
    assert cfg.cleanup.endpoint.endswith(":8767/v1")
    # The cleanup model is PINNED to the enhance repo (blank auto-resolve mis-picks
    # an ASR model once the cache holds several models).
    assert cfg.cleanup.model == "lmstudio-community/Qwen3.5-4B-MLX-4bit"
    assert cfg.diarization.enabled is False
    assert cfg.base_url(cfg.instance_by_role("dictation")).endswith(":8765/v1")


def test_idempotent_init(tmp_home):
    from mynah import config

    a = config.init()
    b = config.init()  # should not overwrite
    assert a.server.api_key == b.server.api_key


def _write_cfg(text: str):
    from mynah import paths

    path = paths.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


_ONNX_CFG = """\
[server]
api_key = "sk-mynah-test"

[[instances]]
role = "dictation"
engine = "{engine}"
model = "{model}"
port = 8765

[[instances]]
role = "meeting"
engine = "qwen3-mlx"
model = "qwen3-asr-1.7b"
port = 8766
"""


@pytest.mark.parametrize("engine,model", [
    ("fireredasr-sherpa", "fireredasr2-aed"),
    ("fireredasr-sherpa", "qwen3-asr-0.6b"),
    ("qwen3-mlx", "fireredasr2-aed"),
])
def test_removed_onnx_firered_falls_back_to_qwen(tmp_home, capsys, engine, model):
    import tomllib

    from mynah import config

    path = _write_cfg(_ONNX_CFG.format(engine=engine, model=model))
    cfg = config.load()
    dic = cfg.instance_by_role("dictation")
    assert (dic.engine, dic.model) == ("qwen3-mlx", "qwen3-asr-0.6b")
    assert cfg.instance_by_role("meeting").model == "qwen3-asr-1.7b"
    err = capsys.readouterr().err.strip().splitlines()
    assert err == [
        "the ONNX FireRed engine was removed; dictation fell back to Qwen3-ASR 0.6B"
    ]
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    by_role = {raw["role"]: raw for raw in data["instances"]}
    assert by_role["dictation"]["engine"] == "qwen3-mlx"
    assert by_role["dictation"]["model"] == "qwen3-asr-0.6b"
    assert by_role["dictation"]["port"] == 8765
    assert by_role["meeting"]["model"] == "qwen3-asr-1.7b"
    assert data["server"]["api_key"] == "sk-mynah-test"
    assert config.load().instance_by_role("dictation").model == "qwen3-asr-0.6b"
    assert capsys.readouterr().err == ""


def test_mlx_firered_and_unknown_engines_are_not_rewritten(tmp_home, capsys):
    from mynah import config

    mlx = _ONNX_CFG.format(engine="fireredasr-mlx", model="fireredasr2-aed-mlx")
    path = _write_cfg(mlx)
    cfg = config.load()
    dic = cfg.instance_by_role("dictation")
    assert (dic.engine, dic.model) == ("fireredasr-mlx", "fireredasr2-aed-mlx")
    assert path.read_text(encoding="utf-8") == mlx
    assert capsys.readouterr().err == ""

    unknown = _ONNX_CFG.format(engine="custom-asr", model="qwen3-asr-0.6b")
    path.write_text(unknown, encoding="utf-8")
    cfg = config.load()
    assert cfg.instance_by_role("dictation").engine == "custom-asr"
    assert path.read_text(encoding="utf-8") == unknown
    assert capsys.readouterr().err == ""
