"""The --json degrade wrappers and the combined download-failure message.

Round 1 wrapped the app-facing CLI surfaces so they can never emit a traceback
where the Swift side expects JSON; these tests pin the wrappers themselves:
  1. `mynah models list --json` degrades to a valid {"error": …} object, rc!=0;
  2. `mynah doctor --json` degrades to the {checks: [FAIL row], overall: FAIL}
     shape the app already decodes;
  3. a mirror+HF double failure names BOTH sources (mirror URL + HF error),
     while GatedModelError still propagates as itself;
  4. doctor's disk check WARNs instead of PASSing against a partial
     missing-models total when the models check crashed partway.
"""
from __future__ import annotations

import json
import types

import pytest


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("MYNAH_MODEL_SOURCE", raising=False)
    monkeypatch.delenv("MYNAH_MODEL_MIRROR", raising=False)
    return tmp_path


def test_models_list_json_degrades_to_error_object(isolated_home, monkeypatch, capsys):
    from mynah import appapi, cli

    def boom():
        raise RuntimeError("cache exploded")
    monkeypatch.setattr(appapi, "models_report", boom)

    rc = cli.cmd_models(types.SimpleNamespace(models_cmd="list", json=True))
    out = capsys.readouterr().out
    data = json.loads(out)                      # must be JSON — never a traceback
    assert rc != 0
    assert data == {"error": "RuntimeError: cache exploded"}


def test_doctor_json_degrades_to_fail_report(isolated_home, monkeypatch, capsys):
    from mynah import appapi, cli, doctor

    def boom():
        raise OSError("statvfs blew up")
    monkeypatch.setattr(appapi, "doctor_report", boom)

    rc = cli.cmd_doctor(types.SimpleNamespace(json=True))
    data = json.loads(capsys.readouterr().out)  # must be JSON — never a traceback
    assert rc == 1
    assert data["overall"] == doctor.FAIL
    assert len(data["checks"]) == 1
    row = data["checks"][0]
    assert row["level"] == doctor.FAIL and row["name"] == "doctor"
    assert "doctor crashed" in row["detail"] and "statvfs blew up" in row["detail"]


def _download_args(model_id: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(models_cmd="download", id=model_id,
                                 role=None, all=False)


def test_combined_mirror_and_hf_failure_names_both(isolated_home, monkeypatch, capsys):
    from mynah import cli, models

    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "mirror")
    monkeypatch.setenv("MYNAH_MODEL_MIRROR", "https://mirror.test")

    def mirror_fail(*_a, **_k):
        raise models.MirrorError("manifest fetch failed")

    def hf_fail(*_a, **_k):
        raise TimeoutError("HF read timed out")
    monkeypatch.setattr(models, "download_from_mirror", mirror_fail)
    monkeypatch.setattr(models, "download", hf_fail)

    rc = cli.cmd_models(_download_args("qwen3-asr-0.6b"))
    err = capsys.readouterr().err
    assert rc == 1
    assert "both download sources failed" in err
    assert "https://mirror.test" in err            # names the mirror URL
    assert "manifest fetch failed" in err          # …and its error
    assert "HF read timed out" in err              # …and the HF error
    assert "Qwen/Qwen3-ASR-0.6B" in err            # …and which repo it was


def test_no_fallback_does_not_try_huggingface(isolated_home, monkeypatch, capsys):
    from mynah import cli, models

    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "mirror")
    monkeypatch.setenv("MYNAH_MODEL_MIRROR", "https://mirror.test")

    def mirror_fail(*_a, **_k):
        raise models.MirrorError("mirror is down")

    hf_calls = {"n": 0}

    def hf(*_a, **_k):
        hf_calls["n"] += 1
        return "/should/not/be/reached"
    monkeypatch.setattr(models, "download_from_mirror", mirror_fail)
    monkeypatch.setattr(models, "download", hf)

    args = types.SimpleNamespace(models_cmd="download", id="qwen3-asr-0.6b",
                                 role=None, all=False, no_fallback=True)
    rc = cli.cmd_models(args)
    err = capsys.readouterr().err
    assert rc == 1
    assert hf_calls["n"] == 0                       # HF never auto-attempted
    assert "both download sources failed" not in err  # no confusing double-fail msg
    assert "mirror is down" in err                  # the real mirror error survives


def test_gated_error_propagates_as_itself(isolated_home, monkeypatch, capsys):
    from mynah import cli, models

    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "mirror")
    monkeypatch.setenv("MYNAH_MODEL_MIRROR", "https://mirror.test")

    def mirror_fail(*_a, **_k):
        raise models.MirrorError("mirror is down")

    def hf_gated(*_a, **_k):
        raise models.GatedModelError("accept the license at hf.co and set a token")
    monkeypatch.setattr(models, "download_from_mirror", mirror_fail)
    monkeypatch.setattr(models, "download", hf_gated)

    rc = cli.cmd_models(_download_args("pyannote-diarization"))
    err = capsys.readouterr().err
    assert rc == 1
    # the gate guidance must survive untouched, NOT be wrapped into the
    # combined two-source message (its fix is a token, not the network)
    assert "accept the license at hf.co and set a token" in err
    assert "both download sources failed" not in err


def test_doctor_disk_warns_when_models_check_crashed(isolated_home, monkeypatch):
    from mynah import config, doctor

    config.init()  # config present → models/disk checks actually run
    def boom(*_a, **_k):
        raise RuntimeError("registry lookup exploded")
    monkeypatch.setattr(doctor, "model_status", boom)

    checks = doctor.run_checks()
    models_row = next(c for c in checks if c.name == "models")
    assert models_row.level == doctor.FAIL and "check crashed" in models_row.detail
    disk_row = next(c for c in checks if c.name == "disk")
    # a partial (here: zero) missing-total must NOT produce a PASS
    assert disk_row.level == doctor.WARN
    assert "cannot size missing models — models check failed" in disk_row.detail
