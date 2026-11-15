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
