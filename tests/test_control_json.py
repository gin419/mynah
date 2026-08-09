"""BE-R2-001 / BE-R2-002 — control.json disabled + retry consume."""
from __future__ import annotations

import json


def test_set_disabled_and_read(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah import paths
    from mynah.supervisor import control

    paths.run_dir().mkdir(parents=True, exist_ok=True)
    control.set_disabled("enhance", True)
    assert "enhance" in control.read_disabled()
    control.set_disabled("enhance", False)
    assert "enhance" not in control.read_disabled()


def test_consume_retry_removes_key_preserves_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    from mynah import paths
    from mynah.supervisor import control

    run = paths.run_dir()
    run.mkdir(parents=True, exist_ok=True)
    p = run / "control.json"
    p.write_text(json.dumps({"disabled": ["meeting"], "retry": ["dictation", "enhance"]}),
                 encoding="utf-8")
    roles = control.consume_retry()
    assert roles == {"dictation", "enhance"}
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data.get("disabled") == ["meeting"]
    assert "retry" not in data
    assert control.consume_retry() == set()
