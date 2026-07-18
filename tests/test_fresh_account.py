"""Fresh-account regressions — the China tester's all-5-wizard-steps failure.

On a never-touched macOS account ~/.cache/huggingface does not exist; the
app-facing `--json` commands used to traceback there (free_disk_bytes →
shutil.disk_usage on a missing path), which greyed out the wizard's Download
button and deadlocked first run. These tests pin the fixes:
  1. free_disk_bytes walks up to the nearest existing ancestor;
  2. models_report() / doctor.run_checks() never raise on a fresh account;
  3. `mynah models list --json` / `mynah doctor --json` always print valid JSON;
  4. `mynah init` renders the China-friendly mirror as the download default.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest


@pytest.fixture
def fresh_env(tmp_path, monkeypatch):
    """A never-touched account: no HF cache, isolated MYNAH_HOME, no app env."""
    hf = tmp_path / "no" / "such" / "hf-cache"   # deliberately NOT created
    monkeypatch.setenv("HF_HOME", str(hf))
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("MYNAH_MODEL_SOURCE", raising=False)
    monkeypatch.delenv("MYNAH_MODEL_MIRROR", raising=False)
    return hf


def test_free_disk_bytes_on_nonexistent_nested_path(tmp_path):
    from mynah.models import free_disk_bytes

    free = free_disk_bytes(tmp_path / "a" / "b" / "c")
    assert isinstance(free, int) and free > 0


def test_models_report_does_not_raise(fresh_env):
    from mynah import appapi

    rep = appapi.models_report()
    assert rep["hf_home"] == str(fresh_env)
    assert isinstance(rep["free_gb"], float) and rep["free_gb"] > 0
    assert rep["models"] and all(m["present"] is False for m in rep["models"])


def test_doctor_run_checks_does_not_raise(fresh_env):
    from mynah import config, doctor

    config.init()  # config present → the models/disk checks actually run
    checks = doctor.run_checks()
    assert any(c.name == "disk" for c in checks)   # reached check #9 uncrashed
    assert not any("check crashed" in c.detail for c in checks)


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    # os.environ carries the fresh_env overrides (monkeypatch mutates it)
    return subprocess.run([sys.executable, "-m", "mynah.cli", *args],
                          capture_output=True, text=True,
                          env=dict(os.environ), timeout=120)


def test_cli_models_list_json_is_parseable(fresh_env):
    res = _run_cli(["models", "list", "--json"])
    rep = json.loads(res.stdout)   # must be JSON — never a traceback
    assert res.returncode == 0
    assert "models" in rep and "free_gb" in rep


def test_cli_doctor_json_is_parseable(fresh_env):
    assert _run_cli(["init"]).returncode == 0
    res = _run_cli(["doctor", "--json"])
    rep = json.loads(res.stdout)   # must be JSON — never a traceback
    assert rep["overall"] in ("PASS", "WARN", "FAIL")
    assert isinstance(rep["checks"], list) and rep["checks"]


def test_init_renders_mirror_as_default_source(fresh_env):
    from mynah import config
    from mynah.models import resolve_source

    cfg = config.init()
    assert resolve_source(cfg) == ("mirror", "https://dl.mynah.ginslife.uk")
    # existing configs are NOT migrated: the dataclass defaults (what a config
    # with no [models] section resolves to) deliberately stay "official"
    assert config.ModelsCfg().source == "official"
