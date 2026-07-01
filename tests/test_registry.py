import pytest


def test_registry_lookup():
    from mynah.models import registry

    m = registry.get("qwen3-asr-0.6b")
    assert m.hf_repo == "Qwen/Qwen3-ASR-0.6B"
    assert m.role == "dictation"

    with pytest.raises(KeyError):
        registry.get("does-not-exist")


def test_by_role():
    from mynah.models import registry

    meeting = {m.id for m in registry.by_role("meeting")}
    assert "qwen3-asr-1.7b" in meeting


def test_pyannote_is_gated():
    from mynah.models import registry

    p = registry.get("pyannote-diarization")
    assert p.gated is True
    assert p.env_token == "PYANNOTE_AUTH_TOKEN"
