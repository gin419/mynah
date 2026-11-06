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


# --------------------------------------------- companions (TASK-182.09)
def test_required_models_adds_the_aligner_after_the_meeting_model():
    from types import SimpleNamespace as NS

    from mynah.models import registry

    insts = [NS(role="dictation", model="qwen3-asr-0.6b"),
             NS(role="meeting", model="qwen3-asr-1.7b")]
    assert list(registry.required_models(insts)) == [
        "qwen3-asr-0.6b", "qwen3-asr-1.7b", "qwen3-aligner"]
    assert registry.required_models(insts)["qwen3-aligner"] == "meeting"
    assert "qwen3-aligner" not in registry.required_models(insts[:1])
    assert registry.required_models([]) == {}


def test_the_pipelines_aligner_is_the_registry_entry():
    """The engine's missing-aligner check finds the weights through the registry
    entry whose hf_repo is the pipeline's DEFAULT_ALIGNER, and its message names
    the registry id: the two must stay the same model."""
    from mynah import recording_pipeline as rp
    from mynah.models import registry

    spec = registry.get(rp.ALIGNER_MODEL_ID)
    assert spec.id == registry.ALIGNER_MODEL
    assert spec.hf_repo == rp.DEFAULT_ALIGNER
    assert registry.COMPANIONS["meeting"] == (registry.ALIGNER_MODEL,)


def test_default_download_set_includes_the_aligner_with_the_meeting_instance(
        tmp_path, monkeypatch):
    """`mynah models download` with no argument fetches what `required` marks."""
    from argparse import Namespace

    from mynah import cli, config

    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    config.init()
    args = Namespace(all=False, role=None, id=None)
    ids = [s.id for s in cli._select_download_specs(args, config.load())]
    assert "qwen3-aligner" not in ids
    cli.cmd_instance(Namespace(role="meeting", enable=True))
    ids = [s.id for s in cli._select_download_specs(args, config.load())]
    assert ids.index("qwen3-aligner") > ids.index("qwen3-asr-1.7b")
