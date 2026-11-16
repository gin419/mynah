"""TASK-210 auto-upgrade: supervisor.json says which weights each engine runs.

After the 8-bit Accurate download lands, the meeting engine keeps the fp16
build it was started on until its next start. The app tells that apart by the
per-instance `model_repo` the supervisor records at each start, and asks for
one restart through control.json {"retry": ["meeting"]} once Mynah is idle.
These tests pin both halves of that contract on the backend side.
"""
from __future__ import annotations

import hashlib
import json
import types
from dataclasses import replace
from pathlib import Path

import pytest

from mynah import paths
from mynah.config import Config, InstanceCfg
from mynah.models import mark_proven, registry
from mynah.models.download import COMPLETE_MARKER, _repo_cache_dir
from mynah.supervisor import control, manager, state as state_mod
from mynah.supervisor.instance import ServeInstance
from mynah.supervisor.manager import Supervisor
from mynah.supervisor.state import InstanceState, SupervisorState

REAL = registry.get("qwen3-asr-1.7b")
CUR, OLD = REAL.hf_repo, REAL.legacy_repos[0].hf_repo


def _cache(hf: Path, repo: str, size: int = 2_000_000) -> None:
    cdir = _repo_cache_dir(hf, repo)
    blob = cdir / "blobs" / hashlib.sha256(repo.encode()).hexdigest()
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"\0" * size)
    snap = cdir / "snapshots" / "rev1"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "model.safetensors").symlink_to(Path("..", "..", "blobs", blob.name))
    (cdir / "refs").mkdir(exist_ok=True)
    (cdir / "refs" / "main").write_text("rev1")
    (cdir / COMPLETE_MARKER).write_text("")


class _FakeProc:
    pid = 4242

    def poll(self):
        return None


def _started_meeting(monkeypatch, tmp_path) -> ServeInstance:
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    hf = tmp_path / "hf"
    cfg = Config(instances=[InstanceCfg(role="meeting", port=8766, model=REAL.id)])
    monkeypatch.setattr(cfg, "hf_home", lambda: hf)
    # Tiny test weights: status() checks size against approx_bytes.
    small = replace(REAL, approx_bytes=2_000_000,
                    legacy_repos=(replace(REAL.legacy_repos[0], approx_bytes=2_000_000),))
    si = ServeInstance(cfg, cfg.instances[0])
    si.spec_model = small
    monkeypatch.setattr(si.backend, "serve", lambda spec, **kw: _FakeProc())
    return si


def test_an_engine_started_on_the_fp16_build_records_it(monkeypatch, tmp_path):
    si = _started_meeting(monkeypatch, tmp_path)
    _cache(tmp_path / "hf", OLD)
    si.start()
    si._log_fh.close()
    assert si.state.model_repo == OLD


def test_an_engine_started_after_the_upgrade_records_the_8bit_build(monkeypatch, tmp_path):
    si = _started_meeting(monkeypatch, tmp_path)
    _cache(tmp_path / "hf", OLD)
    _cache(tmp_path / "hf", CUR)
    # Whole but never tested on this Mac: the engine stays on fp16 (TASK-210 F1).
    si.start()
    si._log_fh.close()
    assert si.state.model_repo == OLD
    mark_proven(si.spec_model, tmp_path / "hf")
    si.start()
    si._log_fh.close()
    assert si.state.model_repo == CUR


def test_model_repo_round_trips_through_supervisor_json(monkeypatch, tmp_path):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    paths.ensure_dirs()
    inst = InstanceState(role="meeting", port=8766, model=REAL.id, model_repo=OLD)
    state_mod.write(SupervisorState(pid=1, started_at=0.0, instances=[inst]))
    raw = json.loads(paths.state_file().read_text(encoding="utf-8"))
    assert raw["instances"][0]["model_repo"] == OLD
    assert state_mod.read().instances[0].model_repo == OLD


def test_load_ignores_instance_keys_it_does_not_know(monkeypatch, tmp_path):
    """A newer supervisor's extra per-instance key must not break `status`."""
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    paths.ensure_dirs()
    paths.state_file().write_text(json.dumps({
        "pid": 1, "started_at": 0.0,
        "instances": [{"role": "meeting", "port": 8766, "model": REAL.id,
                       "status": "ready", "ready": True, "restarts": 0,
                       "last_error": "", "some_future_key": 1}],
    }), encoding="utf-8")
    got = state_mod.read()
    assert got.instances[0].role == "meeting" and got.instances[0].model_repo == ""


class _AliveInstance:
    def __init__(self, role: str):
        self.inst = types.SimpleNamespace(role=role, model=REAL.id, port=1, warmup=False)
        self.state = InstanceState(role=role, port=1, model=REAL.id, model_repo=OLD,
                                   status="ready", ready=True)
        self._alive = True
        self.stopped = 0

    def is_alive(self) -> bool:
        return self._alive

    def health(self) -> bool:
        return True

    def stop(self, timeout_s: float = 0.0) -> None:
        self.stopped += 1
        self._alive = False


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(manager.time, "sleep", lambda *_a, **_k: None)


def test_a_retry_restarts_a_healthy_engine_once(monkeypatch, tmp_path):
    """The app's engine switch after the upgrade: {"retry": ["meeting"]} on a
    running, healthy engine stops it and boots it fresh (on the 8-bit build,
    which `engine_model_repo` now picks), exactly once."""
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    paths.ensure_dirs()
    si = _AliveInstance("meeting")
    sup = Supervisor.__new__(Supervisor)
    sup._stop = False
    sup._backoff_idx, sup._unhealthy_count, sup._consec_fail, sup._healthy_ticks = {}, {}, {}, {}
    sup._broken, sup._awaiting_model, sup._port_conflict, sup._auth_drift = set(), set(), set(), set()
    sup.instances = [si]
    sup._persist = lambda: None
    booted = []
    sup._boot = lambda s: booted.append(s)

    (paths.run_dir() / "control.json").write_text(json.dumps({"retry": ["meeting"]}),
                                                  encoding="utf-8")
    assert sup._tick(si, control.read_disabled(), control.consume_retry()) is True
    assert (si.stopped, booted) == (1, [si])
    # One-shot: the next tick does not restart it again.
    si._alive = True
    assert sup._tick(si, control.read_disabled(), control.consume_retry()) is False
    assert (si.stopped, booted) == (1, [si])
