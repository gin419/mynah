"""The fp16 Accurate build goes only once the 8-bit build has RUN on this Mac
(TASK-210 review F1).

Passing sha256 and unpacking is not enough: right after the download the 8-bit
build is loaded the way the engine loads it, in a fresh process, and made to
transcribe a bundled clip (models/smoke.py). Only a pass, recorded in the
build's cache dir, lets the fp16 build be deleted or the engine switch. A
failure, a crash or a hang keeps fp16 serving, removes the 8-bit build, tells
the app (`outcome: upgrade-failed-on-this-mac`) and leaves the next try to the
app's backoff.

The runner is exercised with fake child processes; the download flow with the
runner stubbed (tests/conftest.py passes it by default). No weights, no network.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import types
import wave
from pathlib import Path

import pytest

from mynah import config as config_mod
from mynah.models import (build_fingerprint, is_proven, mark_proven, registry,
                          remove_legacy, remove_partial, serving_repo, smoke, status)
from mynah.models.download import (_MARKERS, COMPLETE_MARKER, PROVEN_MARKER, MirrorError,
                                   _repo_cache_dir)

DEFAULT = config_mod.DEFAULT_MIRROR_BASE_URL
ACC = registry.get("qwen3-asr-1.7b")
Q8_REPO, FP16_REPO = ACC.hf_repo, ACC.legacy_repos[0].hf_repo
Q8_BYTES, FP16_BYTES = ACC.approx_bytes, ACC.legacy_repos[0].approx_bytes


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "mirror")
    monkeypatch.setenv("MYNAH_MODEL_MIRROR", DEFAULT)
    return tmp_path / "hf"


def _cache(hf: Path, repo: str, size: int, rev: str = "rev1") -> Path:
    cdir = _repo_cache_dir(hf, repo)
    blob = cdir / "blobs" / hashlib.sha256(repo.encode()).hexdigest()
    blob.parent.mkdir(parents=True, exist_ok=True)
    with open(blob, "wb") as f:
        f.truncate(size)
    snap = cdir / "snapshots" / rev
    snap.mkdir(parents=True, exist_ok=True)
    if not (snap / "model.safetensors").is_symlink():
        (snap / "model.safetensors").symlink_to(Path("..", "..", "blobs", blob.name))
    (cdir / "refs").mkdir(exist_ok=True)
    (cdir / "refs" / "main").write_text(rev)
    (cdir / COMPLETE_MARKER).write_text("")
    return cdir


class Mirror:
    """Mynah's mirror: the 8-bit build lands whole; fp16 likewise."""

    def __init__(self, monkeypatch, hf: Path, *, q8_fails: bool = False):
        from mynah import models

        self.calls: list[str] = []
        self.q8_fails = q8_fails
        monkeypatch.setattr(models, "download_from_mirror", self.mirror)
        monkeypatch.setattr(models, "download", self.hub)

    def mirror(self, spec, base, hf, **_kw):
        self.calls.append(spec.hf_repo)
        if spec.hf_repo == Q8_REPO:
            if self.q8_fails:
                raise MirrorError("mirror down")
            return str(_cache(hf, Q8_REPO, Q8_BYTES))
        return str(_cache(hf, spec.hf_repo, FP16_BYTES))

    def hub(self, spec, hf, token=None):
        self.calls.append("hf:" + spec.hf_repo)
        return str(_cache(hf, spec.hf_repo, FP16_BYTES))


class Smoke:
    """Stand-in for smoke.run: records calls, answers `result`."""

    def __init__(self, monkeypatch, result: smoke.SmokeResult):
        self.calls: list[str] = []
        self.result = result
        monkeypatch.setattr(smoke, "run", self)

    def __call__(self, spec, hf_home, **_kw):
        self.calls.append(spec.hf_repo)
        # The build under test is whole on disk when it runs.
        assert (_repo_cache_dir(hf_home, spec.hf_repo) / "refs" / "main").exists()
        return self.result


FAIL = smoke.SmokeResult(False, "test process exited with status 1: ValueError: boom")
CRASH = smoke.SmokeResult(False, "test process exited with status -11: no output")
HANG = smoke.SmokeResult(False, "timed out after 240 s")


def _download(**kw) -> int:
    from mynah import cli

    return cli.cmd_models(types.SimpleNamespace(
        models_cmd="download", id="qwen3-asr-1.7b", role=None, all=False,
        no_fallback=kw.get("no_fallback", False), legacy_build=kw.get("legacy_build", False)))


def _log(hf: Path) -> str:
    p = hf.parent / "home" / "logs" / "models-download.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _row() -> dict:
    from mynah import appapi

    return next(m for m in appapi.models_report()["models"] if m["id"] == "qwen3-asr-1.7b")


# --------------------------------------------------------------- download flow
def test_a_pass_records_the_proof_then_deletes_fp16(home, monkeypatch, capsys):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    Mirror(monkeypatch, home)
    s = Smoke(monkeypatch, smoke.SmokeResult(True, "transcribed the test clip in 1.3 s",
                                             text=smoke.EXPECTED_TEXT, similarity=1.0))
    assert _download() == 0
    assert s.calls == [Q8_REPO], "one smoke test, right after the download"
    assert not fp16.exists()
    assert is_proven(ACC, home)
    record = json.loads((_repo_cache_dir(home, Q8_REPO) / PROVEN_MARKER).read_text())
    assert record["build"] == build_fingerprint(ACC, home)
    assert record["test"]["text"] == smoke.EXPECTED_TEXT
    assert status(ACC, home).serving_repo == Q8_REPO
    out = capsys.readouterr().out
    assert "works on this Mac" in out and "outcome:" not in out
    assert "smoke test PASSED" in _log(home)


@pytest.mark.parametrize("result", [FAIL, CRASH, HANG], ids=["fails", "crashes", "hangs"])
def test_a_failed_test_keeps_fp16_serving_and_tells_the_app(home, monkeypatch, capsys, result):
    from mynah.supervisor.instance import engine_model_repo

    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    m = Mirror(monkeypatch, home)
    s = Smoke(monkeypatch, result)
    rc = _download()
    assert rc == 0, "the model works (on fp16): the report, not the exit status, says no"
    assert s.calls == [Q8_REPO], "tested once, no retry loop inside one run"
    assert m.calls == [Q8_REPO], "fp16 was here: nothing else fetched"
    assert fp16.exists(), "fp16 is never deleted for a build that did not run here"
    assert not _repo_cache_dir(home, Q8_REPO).exists(), "the broken 8-bit build is removed"
    assert serving_repo(ACC, home) == FP16_REPO
    assert engine_model_repo(ACC, home) == (FP16_REPO, False), "the engine serves fp16 again"
    row = _row()
    assert row["present"] is True and row["upgrade_available"] is True, "not a success"
    cap = capsys.readouterr()
    assert "outcome: upgrade-failed-on-this-mac" in cap.out
    assert "did not work on this Mac" in cap.err and result.detail in cap.err
    assert f"smoke test FAILED: {Q8_REPO}: {result.detail}" in _log(home)


def test_a_failed_test_on_a_fresh_install_fetches_fp16_instead(home, monkeypatch, capsys):
    m = Mirror(monkeypatch, home)
    Smoke(monkeypatch, FAIL)
    assert _download() == 0
    assert m.calls == [Q8_REPO, FP16_REPO], "fp16 fetched as for any 8-bit failure"
    assert not _repo_cache_dir(home, Q8_REPO).exists()
    assert serving_repo(ACC, home) == FP16_REPO
    assert "outcome: upgrade-failed-on-this-mac" in capsys.readouterr().out


def test_an_interrupted_test_leaves_fp16_serving_and_the_next_run_tests_without_fetching(
        home, monkeypatch, capsys):
    # The run was killed after unpacking, before the smoke test finished.
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    _cache(home, Q8_REPO, Q8_BYTES)
    assert serving_repo(ACC, home) == FP16_REPO, "unproven: fp16 keeps serving"
    assert _row()["upgrade_available"] is True, "the app will try again"
    assert remove_legacy(ACC, home).removed is False and fp16.exists()
    m = Mirror(monkeypatch, home)
    s = Smoke(monkeypatch, smoke.SmokeResult(True, "ok", text=smoke.EXPECTED_TEXT,
                                             similarity=1.0))
    assert _download() == 0
    assert m.calls == [], "the 2 GB already here are tested, not fetched again"
    assert s.calls == [Q8_REPO]
    assert not fp16.exists() and serving_repo(ACC, home) == Q8_REPO


def test_an_interrupted_test_that_then_fails_keeps_fp16(home, monkeypatch, capsys):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    _cache(home, Q8_REPO, Q8_BYTES)
    m = Mirror(monkeypatch, home)
    Smoke(monkeypatch, HANG)
    assert _download() == 0
    assert m.calls == [] and fp16.exists()
    assert not _repo_cache_dir(home, Q8_REPO).exists()
    assert "outcome: upgrade-failed-on-this-mac" in capsys.readouterr().out


def test_a_proof_that_cannot_be_written_is_a_failure(home, monkeypatch, capsys):
    from mynah import models

    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    Mirror(monkeypatch, home)
    Smoke(monkeypatch, smoke.SmokeResult(True, "ok", text=smoke.EXPECTED_TEXT, similarity=1.0))

    def readonly(spec, hf, *, detail=None):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(models, "mark_proven", readonly)
    assert _download() == 0
    assert fp16.exists() and serving_repo(ACC, home) == FP16_REPO
    assert "outcome: upgrade-failed-on-this-mac" in capsys.readouterr().out


def test_a_proven_build_is_not_tested_again(home, monkeypatch):
    # "Download again" with the mirror down: the proven build is kept, no test.
    _cache(home, Q8_REPO, Q8_BYTES)
    mark_proven(ACC, home)
    Mirror(monkeypatch, home, q8_fails=True)
    s = Smoke(monkeypatch, FAIL)
    assert _download() == 0
    assert s.calls == []
    assert serving_repo(ACC, home) == Q8_REPO


def test_other_models_are_never_smoke_tested(home, monkeypatch):
    from mynah import cli, models

    monkeypatch.setattr(models, "download", lambda spec, hf, token=None: "x")
    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "official")
    s = Smoke(monkeypatch, FAIL)
    assert cli.cmd_models(types.SimpleNamespace(
        models_cmd="download", id="qwen3-asr-0.6b", role=None, all=False,
        no_fallback=False, legacy_build=False)) == 0
    assert s.calls == []


# ---------------------------------------------------------------- the sweep
def _sweep(home) -> int:
    from mynah import cli

    return cli._sweep_earlier_builds(home, log=lambda _m: None)


def test_the_sweep_keeps_fp16_beside_an_unproven_8bit(home):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    _cache(home, Q8_REPO, Q8_BYTES)
    assert _sweep(home) == 0
    assert fp16.exists()


def test_the_sweep_deletes_fp16_once_the_proof_is_recorded(home):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    _cache(home, Q8_REPO, Q8_BYTES)
    mark_proven(ACC, home)
    assert _sweep(home) > 0
    assert not fp16.exists()


def test_a_proof_names_the_build_it_proved(home):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    q8 = _cache(home, Q8_REPO, Q8_BYTES)
    mark_proven(ACC, home)
    assert is_proven(ACC, home)
    (q8 / "refs" / "main").write_text("rev2")   # other weights now
    (q8 / "snapshots" / "rev2").mkdir()
    (q8 / "snapshots" / "rev2" / "model.safetensors").symlink_to(
        next((q8 / "snapshots" / "rev1").iterdir()).readlink())
    assert not is_proven(ACC, home)
    assert _sweep(home) == 0 and fp16.exists()
    (q8 / PROVEN_MARKER).write_text("not json")
    assert not is_proven(ACC, home)


def test_remove_partial_gives_back_an_unproven_8bit_and_keeps_fp16(home):
    fp16 = _cache(home, FP16_REPO, FP16_BYTES)
    q8 = _cache(home, Q8_REPO, Q8_BYTES)
    res = remove_partial(ACC, home)
    assert res.removed and not q8.exists() and fp16.exists()


def test_an_unproven_8bit_with_nothing_else_still_serves(home):
    # A fresh install: nothing to fall back on, so the build on disk serves.
    _cache(home, Q8_REPO, Q8_BYTES)
    st = status(ACC, home)
    assert (st.present, st.serving_repo, st.legacy_repo) == (True, Q8_REPO, None)


def test_a_tarball_never_carries_a_proof_in():
    assert PROVEN_MARKER in _MARKERS


# ---------------------------------------------------------------- the runner
def _fake_child(monkeypatch, body: str) -> None:
    """Make smoke.run start `python -c body` instead of the real child."""
    monkeypatch.setattr(smoke, "_child_cmd", lambda repo, clip: [sys.executable, "-c", body])


def _say(payload: dict, rc: int = 0) -> str:
    return (f"import json,sys; print({smoke.RESULT_PREFIX!r} + json.dumps({payload!r})); "
            f"sys.exit({rc})")


@pytest.mark.real_smoke
def test_runner_passes_on_the_clips_own_words(tmp_path, monkeypatch):
    _fake_child(monkeypatch, _say({"text": smoke.EXPECTED_TEXT}))
    res = smoke.run(ACC, tmp_path)
    assert res.ok and res.similarity == 1.0 and res.text == smoke.EXPECTED_TEXT


@pytest.mark.real_smoke
def test_runner_accepts_small_differences(tmp_path, monkeypatch):
    _fake_child(monkeypatch, _say({"text": "This is a LibriVox recording, all LibriVox "
                                           "recordings are in the public domain"}))
    assert smoke.run(ACC, tmp_path).ok


@pytest.mark.real_smoke
@pytest.mark.parametrize("text", ["", "   ", "!!!!!!!!", "Thank you for watching.",
                                  "的的的的的的的的的的的的"])
def test_runner_fails_on_empty_or_unrelated_text(tmp_path, monkeypatch, text):
    _fake_child(monkeypatch, _say({"text": text}))
    res = smoke.run(ACC, tmp_path)
    assert not res.ok
    assert "no text" in res.detail or "does not match" in res.detail


@pytest.mark.real_smoke
def test_runner_fails_on_an_exception_in_the_child(tmp_path, monkeypatch):
    _fake_child(monkeypatch, _say({"error": "ValueError: [quantize] bad group size"}, rc=1))
    res = smoke.run(ACC, tmp_path)
    assert not res.ok and "status 1" in res.detail and "bad group size" in res.detail


@pytest.mark.real_smoke
def test_runner_fails_when_the_child_crashes(tmp_path, monkeypatch):
    # SIGKILL, not os.abort(): an abort() makes macOS ReportCrash write a .ips
    # report and pop a "Python quit unexpectedly" dialog on the CI Mac on every
    # run. A signal death is all this test needs; SIGKILL leaves no report.
    _fake_child(monkeypatch, "import os, signal, sys; sys.stderr.write('Metal: device lost\\n'); "
                             "sys.stderr.flush(); os.kill(os.getpid(), signal.SIGKILL)")
    logged: list[str] = []
    res = smoke.run(ACC, tmp_path, log=logged.append)
    assert not res.ok and "exited with status -9" in res.detail
    assert any("Metal: device lost" in ln for ln in logged), "the child's stderr is logged"


@pytest.mark.real_smoke
def test_runner_fails_when_the_child_says_nothing(tmp_path, monkeypatch):
    _fake_child(monkeypatch, "print('loading...')")
    res = smoke.run(ACC, tmp_path)
    assert not res.ok and "no result" in res.detail


@pytest.mark.real_smoke
def test_runner_kills_a_hung_child(tmp_path, monkeypatch):
    _fake_child(monkeypatch, "import time; time.sleep(60)")
    t0 = time.monotonic()
    res = smoke.run(ACC, tmp_path, timeout=1.0)
    assert not res.ok and "timed out after 1 s" in res.detail
    assert time.monotonic() - t0 < 10, "killed, not waited for"


@pytest.mark.real_smoke
def test_runner_gives_the_child_the_engines_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_FP16_DECODE", "0")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    _fake_child(monkeypatch, (
        "import json, os; print(" + repr(smoke.RESULT_PREFIX) + " + json.dumps({'text': "
        "json.dumps([os.environ.get('HF_HOME'), os.environ.get('HF_HUB_OFFLINE'), "
        "os.environ.get('MYNAH_FP16_DECODE')])}))"))
    monkeypatch.setattr(smoke, "MIN_SIMILARITY", 0.0)
    res = smoke.run(ACC, tmp_path / "hf")
    assert json.loads(res.text) == [str(tmp_path / "hf"), "1", None]


@pytest.mark.real_smoke
def test_runner_without_the_clip_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "clip_path", lambda: None)
    res = smoke.run(ACC, tmp_path)
    assert not res.ok and "missing" in res.detail


@pytest.mark.real_smoke
def test_runner_starts_the_real_child_with_the_model_and_clip(tmp_path):
    cmd = smoke._child_cmd(Q8_REPO, Path("/x/clip.wav"))
    assert cmd[1:3] == ["-m", "mynah._smoke_asr"]
    assert cmd[cmd.index("--model") + 1] == Q8_REPO
    assert cmd[cmd.index("--dtype") + 1] == "float16"


def test_the_bundled_clip_ships_and_is_what_the_child_reads():
    clip = smoke.clip_path()
    assert clip is not None and clip.name == smoke.CLIP_NAME
    with wave.open(str(clip), "rb") as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2)
        assert 3.0 <= w.getnframes() / 16000 <= 6.0
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"src/mynah/data/{smoke.CLIP_NAME}" = "mynah/data/{smoke.CLIP_NAME}"' in pyproject


def test_the_child_reads_the_clip_without_ffmpeg():
    from mynah import _smoke_asr

    samples = _smoke_asr._read_wav(str(smoke.clip_path()))
    assert samples.dtype.name == "float32" and len(samples) > 3 * 16000
    assert 0.05 < float(abs(samples).max()) <= 1.0, "speech, not silence"


def _child_with_session(monkeypatch, session_cls):
    import mlx_qwen3_asr

    from mynah import _smoke_asr

    monkeypatch.setattr(mlx_qwen3_asr, "Session", session_cls)
    return _smoke_asr


def _last_result(capsys) -> dict:
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith(smoke.RESULT_PREFIX)
    return json.loads(line[len(smoke.RESULT_PREFIX):])


def test_the_child_loads_float16_with_the_engine_patches_and_prints_the_text(
        monkeypatch, capsys):
    from mynah import fp16_decode, silence_guard

    seen = {}

    class Session:
        def __init__(self, model, dtype):
            import mlx.core as mx
            seen["model"], seen["fp16"] = model, dtype == mx.float16

        def transcribe(self, audio):
            seen["samples"] = len(audio)
            return types.SimpleNamespace(text=smoke.EXPECTED_TEXT)

    installed = []
    monkeypatch.setattr(fp16_decode, "install", lambda: installed.append("fp16") or True)
    monkeypatch.setattr(silence_guard, "install", lambda: installed.append("guard") or True)
    child = _child_with_session(monkeypatch, Session)
    assert child.main(["--model", Q8_REPO, "--audio", str(smoke.clip_path())]) == 0
    assert _last_result(capsys)["text"] == smoke.EXPECTED_TEXT
    assert seen["model"] == Q8_REPO and seen["fp16"] and seen["samples"] > 3 * 16000
    assert sorted(installed) == ["fp16", "guard"]


def test_the_child_reports_a_load_failure_as_data(monkeypatch, capsys):
    class Session:
        def __init__(self, model, dtype):
            raise RuntimeError("[quantize] unsupported bits")

    child = _child_with_session(monkeypatch, Session)
    assert child.main(["--model", Q8_REPO, "--audio", str(smoke.clip_path())]) == 1
    assert "unsupported bits" in _last_result(capsys)["error"]
