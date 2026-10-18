"""BE-R2-020 / BE-R2-021 + X — golden shapes for the app fixtures."""
from __future__ import annotations

import json


def test_version_info_shape_stable(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah import appapi

    info = appapi.version_info()
    for key in ("name", "version", "backend_api", "min_app_api", "home"):
        assert key in info
    assert isinstance(info["backend_api"], int)
    assert info["backend_api"] >= 1
    assert isinstance(info["min_app_api"], int)


def test_models_report_required_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah import appapi, config

    config.init()
    rep = appapi.models_report()
    assert "models" in rep and "free_gb" in rep and "hf_home" in rep
    m = rep["models"][0]
    for key in ("id", "role", "engine", "hf_repo", "quant", "approx_gb",
                "approx_bytes", "present", "on_disk_gb", "on_disk_bytes",
                "gated", "required"):
        assert key in m, key


def test_write_fixture_bundle_for_app(tmp_path, monkeypatch):
    """Export a fixture set the app's Tests/Fixtures/contract can mirror."""
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah import appapi, config

    config.init()
    out = tmp_path / "contract"
    out.mkdir()
    (out / "version.json").write_text(json.dumps(appapi.version_info(), indent=2),
                                      encoding="utf-8")
    (out / "models_report.json").write_text(
        json.dumps(appapi.models_report(), indent=2), encoding="utf-8")
    # doctor may need more deps; only assert version+models always export
    assert (out / "version.json").stat().st_size > 20
    assert json.loads((out / "models_report.json").read_text())["models"]


def test_models_report_hides_engine_without_runtime(tmp_path, monkeypatch):
    """A model whose runtime is not installed must not be offered for download."""
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    import importlib.util
    from mynah import appapi, config

    config.init()
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda n, *a, **k: None if n == "mlx_audio" else real(n, *a, **k))
    ids = {m["id"] for m in appapi.models_report()["models"]}
    assert "fireredasr2-aed-mlx" not in ids
    assert "qwen3-asr-0.6b" in ids
