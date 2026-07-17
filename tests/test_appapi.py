"""The app<->backend JSON contract (mynah … --json). Keep these shapes stable;
bump appapi.BACKEND_API on any breaking change."""
import pytest


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    yield tmp_path


def test_version_info_shape():
    from mynah import appapi

    info = appapi.version_info()
    assert info["name"] == "Mynah"
    assert isinstance(info["version"], str) and info["version"]
    assert isinstance(info["backend_api"], int) and info["backend_api"] >= 1
    assert isinstance(info["min_app_api"], int)
    assert "home" in info


def test_models_report_shape(tmp_home):
    from mynah import appapi, config

    config.init()
    rep = appapi.models_report()
    assert "hf_home" in rep and "free_gb" in rep
    assert isinstance(rep["models"], list) and rep["models"], "registry should not be empty"
    m = rep["models"][0]
    for key in ("id", "role", "engine", "hf_repo", "quant", "approx_gb",
                "approx_bytes", "present", "on_disk_gb", "on_disk_bytes",
                "gated", "required"):
        assert key in m, f"missing key {key}"
    assert isinstance(m["on_disk_bytes"], int)
    assert isinstance(m["approx_bytes"], int)
    # the dictation model is referenced by a default enabled instance
    dictation = next(x for x in rep["models"] if x["id"] == "qwen3-asr-0.6b")
    assert dictation["required"] is True


def test_models_report_meeting_not_required_by_default(tmp_home):
    """Meetings ship in v2 — the default config disables the meeting instance,
    so its 1.7B model must not be marked required (the app skips it on first run)."""
    from mynah import appapi, config

    config.init()
    by_id = {m["id"]: m for m in appapi.models_report()["models"]}
    assert by_id["qwen3-asr-1.7b"]["required"] is False
    assert by_id["qwen3-asr-0.6b"]["required"] is True
    assert by_id["qwen3.5-4b"]["required"] is True  # enhance still ships enabled


def test_doctor_report_shape(tmp_home):
    from mynah import appapi

    rep = appapi.doctor_report()
    assert rep["overall"] in ("PASS", "WARN", "FAIL")
    assert isinstance(rep["checks"], list) and rep["checks"]
    c = rep["checks"][0]
    assert set(c.keys()) == {"level", "name", "detail"}
