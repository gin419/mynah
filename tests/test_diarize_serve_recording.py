"""Recording mode on the Accurate (meeting) endpoint — TASK-182.07, zero model weights.

`mode=recording` on /v1/audio/transcriptions runs TASK-182.04's pipeline. The
seam is the one test_recording_pipeline uses: the REAL upstream chunk loop and
the REAL RecordingPipeline, with only the model scripted (FakeEngine), plus the
real FastAPI app through a TestClient. One TestClient context (one event loop)
serves concurrent requests from threads, so a cancel can arrive mid-run.
"""
from __future__ import annotations

import asyncio
import sys
import threading
import types
from contextlib import asynccontextmanager

import pytest
from starlette.testclient import TestClient

pytest.importorskip("mlx.core")
tr = pytest.importorskip("mlx_qwen3_asr.transcribe")

import mynah.diarize_serve as ds  # noqa: E402
from mynah import recording_pipeline as rp  # noqa: E402
from test_recording_pipeline import (  # noqa: E402
    TURNS, TWO_SPEAKERS, FakeAligner, FakeEngine, FakePyannote, HookedPyannote)

PROMPT = "塞尔网络, Kubernetes, 三清单一方案"


@pytest.fixture
def no_aligner_extra(monkeypatch):
    """The .pkg's install: no nagisa, no soynlp (as in test_recording_pipeline)."""
    from mlx_qwen3_asr.forced_aligner import ForcedAlignTextProcessor

    for mod in ("nagisa", "soynlp", "soynlp.tokenizer"):
        monkeypatch.setitem(sys.modules, mod, None)
    monkeypatch.setattr(ForcedAlignTextProcessor, "_nagisa", None)
    monkeypatch.setattr(ForcedAlignTextProcessor, "_ko_tokenizer", None)
    monkeypatch.setattr(ForcedAlignTextProcessor, "_ko_tokenizer_error", None)


class DictationSession:
    """STATE["session"] for the dictation / diarized-default paths."""

    def __init__(self):
        self.calls: list[dict] = []

    def transcribe(self, path, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(text="hello world", language="English",
                                     segments=[], speaker_segments=[])


@pytest.fixture
def server(monkeypatch):
    """-> (client, build). build(chunks, turns=None, loader=None) installs a real
    RecordingPipeline over a scripted engine and returns (engine, pyannote, runs),
    where runs records the keyword arguments of every pipeline run."""
    monkeypatch.setenv("MYNAH_SILENCE_GUARD", "0")
    monkeypatch.setitem(ds.STATE, "lock", asyncio.Lock())
    # No main() here, so install the key it would have (an empty key set
    # rejects every request, TASK-068); the client sends it by default.
    monkeypatch.setitem(ds.STATE, "api_keys", {"server-key"})
    monkeypatch.setitem(ds.STATE, "jobs", {})
    monkeypatch.setitem(ds.STATE, "session", DictationSession())
    monkeypatch.setitem(ds.STATE, "recording", None)

    @asynccontextmanager
    async def no_lifespan(app):  # the real one loads the 1.7B
        yield

    monkeypatch.setattr(ds.app.router, "lifespan_context", no_lifespan)

    def build(chunks, turns=None, loader=None):
        eng = FakeEngine(chunks)
        monkeypatch.setattr(tr, "split_audio_into_chunks", eng.split)
        monkeypatch.setattr(tr, "compute_features", eng.features)
        monkeypatch.setattr(tr, "generate", eng.generate)
        monkeypatch.setattr(rp, "_load_audio", lambda audio: eng.audio())
        pya = FakePyannote(turns or [])
        pipe = rp.RecordingPipeline(eng.session(), FakeAligner(eng),
                                    load_speaker_pipeline=loader or (lambda: pya))
        runs: list[dict] = []
        real_run = pipe.run

        def spy(audio, **kwargs):
            runs.append(kwargs)
            return real_run(audio, **kwargs)

        pipe.run = spy
        ds.STATE["recording"] = pipe
        return eng, pya, runs

    with TestClient(ds.app, headers={"Authorization": "Bearer server-key"}) as client:
        yield client, build


def post(client, **fields):
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("meeting.wav", b"RIFF0000WAVE", "audio/wav")},
        data={"model": "m", **fields})


def record(client, **fields):
    return post(client, mode="recording", **fields)


def in_thread(fn):
    """Run fn() on a thread; returns (thread, box) with box["r"] = its result."""
    box: dict = {}
    t = threading.Thread(target=lambda: box.update(r=fn()), daemon=True)
    t.start()
    return t, box


def gate_chunk(monkeypatch, eng, chunk: int):
    """Block the engine inside chunk `chunk` until the returned `release` is set."""
    started, release = threading.Event(), threading.Event()

    def generate(*args, **kwargs):
        out = eng.generate(*args, **kwargs)
        if eng.generated == chunk:
            started.set()
            assert release.wait(10), "test never released the engine"
        return out

    monkeypatch.setattr(tr, "generate", generate)
    return started, release


# ------------------------------------------------------------------ AC 1: the JSON
def test_recording_returns_language_speakers_request_id_and_timed_segments(server):
    client, build = server
    build(TWO_SPEAKERS, TURNS)
    r = record(client, request_id="rec-0001")
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "recording" and body["request_id"] == "rec-0001"
    assert body["language"] == "Chinese"
    assert body["speakers"] is True and body["speakers_note"] is None
    assert body["duration"] == 20.0
    assert body["segments"] == [
        {"start": 0.0, "end": 3.4, "speaker": "SPEAKER_00", "text": "好的，我们开始吧。"},
        {"start": 3.5, "end": 11.4, "speaker": "SPEAKER_01",
         "text": "今天先看预算，然后看进度和风险。"},
        {"start": 11.5, "end": 12.9, "speaker": "SPEAKER_00", "text": "我同意。"},
    ]
    for seg in body["segments"]:
        assert set(seg) == {"start", "end", "speaker", "text"}
    assert body["text"] == "好的，我们开始吧。今天先看预算，然后看进度和风险。我同意。"
    assert ds.STATE["jobs"] == {} and not ds.STATE["lock"].locked()


def test_request_id_is_generated_when_the_client_sends_none(server):
    client, build = server
    build(TWO_SPEAKERS, TURNS)
    rid = record(client).json()["request_id"]
    assert len(rid) == 32 and int(rid, 16) >= 0


# ------------------------------------------------------------------ AC 2: hints
def test_a_prompt_sent_with_a_recording_never_reaches_the_pipeline(server):
    client, build = server
    eng, _, runs = build(TWO_SPEAKERS, TURNS)
    r = record(client, prompt=PROMPT, language="Chinese")
    assert r.status_code == 200
    (kwargs,) = runs
    assert set(kwargs) == {"language", "min_speakers", "max_speakers", "cancel",
                           "on_progress"}
    assert PROMPT not in repr(kwargs)
    assert eng.contexts == ["", ""]  # every ASR call of the recording had no context
    assert ds.STATE["session"].calls == []  # nor did it go down the dictation path


def test_a_diarize_false_dictation_request_still_passes_its_prompt_unchanged(server):
    client, build = server
    eng, _, runs = build(TWO_SPEAKERS, TURNS)
    r = post(client, diarize="false", prompt=PROMPT, response_format="json")
    assert r.status_code == 200 and r.json()["text"] == "hello world"
    assert ds.STATE["session"].calls[-1] == {"context": PROMPT}
    assert runs == [] and eng.generated == 0  # the recording pipeline never ran


def test_an_unknown_mode_keeps_todays_behavior(server):
    client, build = server
    _, _, runs = build(TWO_SPEAKERS, TURNS)
    r = post(client, mode="something-else", diarize="false", prompt=PROMPT)
    assert r.status_code == 200 and runs == []
    assert ds.STATE["session"].calls[-1] == {"context": PROMPT}


# ------------------------------------------------- AC 4: language, counts, unavailable
@pytest.mark.usefixtures("no_aligner_extra")
def test_language_and_speaker_counts_reach_the_pipeline(server):
    client, build = server
    # chunk 2 would be detected as Japanese; the sheet's language holds for every chunk
    eng, pya, runs = build([(10.0, "Chinese", "好的，我们开始吧。"),
                            (10.0, "Japanese", "我同意。")], [("a", 0.0, 20.0)])
    r = record(client, language="Chinese", min_speakers="7", max_speakers="9")
    assert r.status_code == 200
    assert runs[0]["language"] == "Chinese"
    assert (runs[0]["min_speakers"], runs[0]["max_speakers"]) == (7, 9)
    assert [lang for _, lang in eng.align_calls] == ["Chinese", "Chinese"]
    (call,) = pya.calls
    assert {k: v for k, v in call.items() if k != "hook"} == {"min_speakers": 7,
                                                              "max_speakers": 9}
    assert callable(call["hook"])  # pyannote's cancel hook (AC 6)


@pytest.mark.parametrize("language", [None, "", "auto", "Auto"])
def test_no_language_means_detect(server, language):
    client, build = server
    _, pya, runs = build(TWO_SPEAKERS, TURNS)
    fields = {} if language is None else {"language": language}
    assert record(client, **fields).status_code == 200
    assert runs[0]["language"] is None
    assert (runs[0]["min_speakers"], runs[0]["max_speakers"]) == (1, 8)  # upstream's


@pytest.mark.parametrize("fields, name, value", [
    ({"min_speakers": "0"}, "min_speakers", 0),
    ({"min_speakers": "-2", "max_speakers": "3"}, "min_speakers", -2),
    ({"min_speakers": "5", "max_speakers": "3"}, "max_speakers", 3),
    ({"max_speakers": "abc"}, "max_speakers", "abc"),
    ({"min_speakers": "2.5"}, "min_speakers", "2.5"),
    ({"max_speakers": "500"}, "max_speakers", 500),
    # only one count sent: the 400 names it, never the default it collides with
    ({"min_speakers": "9"}, "min_speakers", 9),
    ({"max_speakers": "0"}, "max_speakers", 0),
])
def test_an_invalid_speaker_count_is_a_400_naming_it(server, fields, name, value):
    client, build = server
    eng, pya, runs = build(TWO_SPEAKERS, TURNS)
    r = record(client, **fields)
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request"
    assert err["field"] == name and err["value"] == value
    assert f"{name}={value}" in err["message"]
    assert runs == [] and eng.generated == 0 and ds.STATE["jobs"] == {}


@pytest.mark.parametrize("fields, name", [
    ({"language": "Klingon"}, "language"),
    ({"request_id": "has spaces/and slashes"}, "request_id"),
    ({"request_id": "x" * 129}, "request_id"),
])
def test_other_invalid_fields_are_a_400_naming_them(server, fields, name):
    client, build = server
    _, _, runs = build(TWO_SPEAKERS, TURNS)
    r = record(client, **fields)
    assert r.status_code == 400
    assert r.json()["error"]["field"] == name and runs == []


@pytest.mark.parametrize("language, text, fields", [
    ("Japanese", "こんにちは。", {}),                     # detected from the audio
    ("Japanese", "こんにちは。", {"language": "Japanese"}),  # chosen on the sheet
    ("Korean", "안녕하세요.", {}),
])
@pytest.mark.usefixtures("no_aligner_extra")
def test_recording_unavailable_is_a_422_naming_the_reason_never_500(
        server, language, text, fields):
    client, build = server
    eng, _, _ = build([(10.0, language, text), (10.0, language, text)])
    r = record(client, request_id="ja-1", **fields)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["type"] == "recording_unavailable" and err["reason"] == "language"
    assert err["language"] == language and language in err["message"]
    assert err["request_id"] == "ja-1"
    assert eng.generated == 1  # refused at the first chunk, not after the whole file
    assert not ds.STATE["lock"].locked() and ds.STATE["jobs"] == {}


def test_the_422_reason_is_the_pipelines_own_code_not_always_language(server):
    """TASK-182.09 raises RecordingUnavailable for a missing aligner: the 422 must
    say so, not claim the language is unsupported."""
    client, build = server
    eng, _, _ = build(TWO_SPEAKERS, TURNS)

    def no_aligner(audio, **kwargs):
        raise rp.RecordingUnavailable(
            None, code="aligner_missing",
            message="Recordings need the timestamp aligner (qwen3-aligner).")

    ds.STATE["recording"].run = no_aligner
    r = record(client, request_id="al-1", language="Chinese")
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["type"] == "recording_unavailable"
    assert err["reason"] == "aligner_missing" and err["language"] is None
    assert "qwen3-aligner" in err["message"] and err["request_id"] == "al-1"
    assert not ds.STATE["lock"].locked() and ds.STATE["jobs"] == {}


def test_an_unexpected_failure_is_still_the_typed_error_shape(server):
    client, build = server
    build(TWO_SPEAKERS, TURNS)

    def boom(audio, **kwargs):
        raise OSError("offline cache miss")

    ds.STATE["recording"].run = boom
    r = record(client, request_id="boom-1")
    assert r.status_code == 500
    err = r.json()["error"]
    assert err["type"] == "internal_error" and err["request_id"] == "boom-1"
    assert "offline cache miss" in err["message"]
    assert not ds.STATE["lock"].locked() and ds.STATE["jobs"] == {}


# -------------------------------------------- DECISIONS §26: errors are always typed
def test_a_recording_without_a_file_is_a_typed_400(server):
    client, build = server
    _, _, runs = build(TWO_SPEAKERS, TURNS)
    r = client.post("/v1/audio/transcriptions", data={"mode": "recording"})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request" and err["field"] == "file"
    assert runs == []
    # every other caller keeps FastAPI's shape, unchanged
    r = client.post("/v1/audio/transcriptions", data={"diarize": "false"})
    assert r.status_code == 400 and r.json() == {"detail": "missing 'file' field"}


def test_a_wrong_key_is_a_typed_401_that_keeps_detail(server, monkeypatch):
    client, build = server
    _, _, runs = build(TWO_SPEAKERS, TURNS)
    monkeypatch.setitem(ds.STATE, "api_keys", {"k"})
    bad = {"Authorization": "Bearer nope"}
    for r in (client.post("/v1/audio/transcriptions", headers=bad, data={"mode": "recording"},
                          files={"file": ("m.wav", b"RIFF0000WAVE", "audio/wav")}),
              client.post("/v1/recordings/x/cancel", headers=bad)):
        assert r.status_code == 401
        assert r.json() == {"detail": "invalid api key",
                            "error": {"type": "unauthorized", "message": "invalid api key"}}
    assert runs == []


# ------------------------------------------------------- AC 5: no Speaker labels weights
def test_without_speaker_weights_a_recording_is_200_with_timed_segments(
        server, monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    class Pipeline:  # what pyannote raises offline without the gated weights
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            raise LocalEntryNotFoundError("cannot find the requested files in the local cache")

    fake = types.ModuleType("pyannote.audio")
    fake.Pipeline = Pipeline
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake)
    monkeypatch.setenv("PYANNOTE_MODEL_ID", "mynah-test/no-such-diarization-model")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client, build = server
    build(TWO_SPEAKERS, TURNS, loader=rp._default_speaker_pipeline)  # the real loader
    r = record(client, min_speakers="2", max_speakers="12")
    assert r.status_code == 200
    body = r.json()
    assert body["speakers"] is False
    assert body["speakers_note"] == rp.NOTE_NO_WEIGHTS == "speaker_model_unavailable"
    assert [(s["start"], s["end"], s["speaker"], s["text"]) for s in body["segments"]] == [
        (0.0, 3.4, None, "好的，我们开始吧。"),
        (3.5, 11.4, None, "今天先看预算，然后看进度和风险。"),
        (11.5, 12.9, None, "我同意。"),
    ]


# ------------------------------------------------------------------ AC 6: cancel
FOUR_CHUNKS = [(10.0, "Chinese", f"第{i}句。") for i in range(1, 5)]


def test_cancel_frees_the_lock_at_the_next_chunk_boundary_and_answers_cancelled(
        server, monkeypatch):
    client, build = server
    eng, pya, _ = build(FOUR_CHUNKS, [("a", 0.0, 40.0)])
    started, release = gate_chunk(monkeypatch, eng, chunk=2)
    t, box = in_thread(lambda: record(client, request_id="rec-7"))
    assert started.wait(10)
    assert ds.STATE["lock"].locked()  # chunk 2 is decoding, under the engine's lock

    r = client.post("/v1/recordings/rec-7/cancel")
    assert r.status_code == 202
    assert r.json() == {"request_id": "rec-7", "state": "stopping", "stage": "listening"}
    release.set()  # chunk 2 finishes; the boundary after it is where the cancel lands
    t.join(10)
    assert not t.is_alive()

    resp = box["r"]
    assert resp.status_code == 499
    assert resp.json()["error"]["type"] == "cancelled"
    assert resp.json()["error"]["request_id"] == "rec-7"
    assert eng.generated == 2   # chunk 3 was never decoded
    assert pya.calls == []      # nor did the speaker step start
    assert not ds.STATE["lock"].locked() and ds.STATE["jobs"] == {}
    # the engine is free: the next request runs at once
    assert post(client, diarize="false").status_code == 200
    assert client.post("/v1/recordings/rec-7/cancel").status_code == 404  # it is over


def test_cancel_during_the_speaker_step_frees_the_engine_within_a_pyannote_batch(
        server, monkeypatch):
    client, build = server
    started, release = threading.Event(), threading.Event()

    def on_batch(i):
        if i == 2:
            started.set()
            assert release.wait(10)

    pya = HookedPyannote(batches=50, on_batch=on_batch)
    eng, _, _ = build(TWO_SPEAKERS, loader=lambda: pya)
    t, box = in_thread(lambda: record(client, request_id="rec-spk"))
    assert started.wait(10)
    r = client.post("/v1/recordings/rec-spk/cancel")
    assert r.status_code == 202 and r.json()["stage"] == "speakers"
    release.set()
    t.join(10)
    assert box["r"].status_code == 499
    assert box["r"].json()["error"]["type"] == "cancelled"
    assert pya.done == 3        # batch 3 ran; the hook before batch 4 stopped pyannote
    assert not ds.STATE["lock"].locked()


def test_a_queued_recording_cancelled_while_waiting_never_runs(server, monkeypatch):
    client, build = server
    eng, _, runs = build(FOUR_CHUNKS, [("a", 0.0, 40.0)])
    started, release = gate_chunk(monkeypatch, eng, chunk=1)
    t1, box1 = in_thread(lambda: record(client, request_id="first"))
    assert started.wait(10)
    t2, box2 = in_thread(lambda: record(client, request_id="second"))
    for _ in range(200):  # until "second" is registered and waiting for the lock
        if "second" in ds.STATE["jobs"]:
            break
        threading.Event().wait(0.01)
    r = client.post("/v1/recordings/second/cancel")
    assert r.status_code == 202 and r.json()["stage"] == "queued"
    t2.join(10)
    assert box2["r"].status_code == 499  # answered while "first" still holds the engine
    assert ds.STATE["lock"].locked() and t1.is_alive()

    # same id twice while it runs: refused, the running one is untouched
    dup = record(client, request_id="first")
    assert dup.status_code == 409
    assert dup.json()["error"]["type"] == "duplicate_request_id"
    release.set()
    t1.join(10)
    assert box1["r"].status_code == 200 and box1["r"].json()["request_id"] == "first"
    assert len(runs) == 1  # "second" never reached the pipeline


def test_cancelling_an_unknown_request_is_a_typed_404(server):
    client, _ = server
    r = client.post("/v1/recordings/never-started/cancel")
    assert r.status_code == 404
    assert r.json()["error"] == {
        "type": "not_found", "request_id": "never-started",
        "message": "no recording with request_id='never-started' is queued or running."}


def test_the_cancel_route_needs_the_api_key(server, monkeypatch):
    client, _ = server
    monkeypatch.setitem(ds.STATE, "api_keys", {"k"})
    del client.headers["Authorization"]  # the fixture's default key
    assert client.post("/v1/recordings/x/cancel").status_code == 401
    assert client.post("/v1/recordings/x/cancel",
                       headers={"Authorization": "Bearer k"}).status_code == 404


# ------------------------------------------------------- a client that goes away
class _Request:
    def __init__(self, gone_after: int):
        self.polls = 0
        self.gone_after = gone_after

    async def is_disconnected(self) -> bool:
        self.polls += 1
        return self.polls > self.gone_after


def test_a_client_that_goes_away_cancels_its_recording(monkeypatch):
    monkeypatch.setattr(ds, "DISCONNECT_POLL_SEC", 0.001)

    async def go():
        job = ds._Job("gone")
        await asyncio.wait_for(ds._cancel_on_disconnect(_Request(gone_after=3), job), 5)
        return job

    job = asyncio.run(go())
    assert job.cancel.is_set() and job.stopped.is_set()


def test_a_connected_client_is_never_cancelled_by_the_watch(monkeypatch):
    monkeypatch.setattr(ds, "DISCONNECT_POLL_SEC", 0.001)

    async def go():
        job, req = ds._Job("here"), _Request(gone_after=10**9)
        task = asyncio.create_task(ds._cancel_on_disconnect(req, job))
        await asyncio.sleep(0.05)
        task.cancel()
        return job, req

    job, req = asyncio.run(go())
    assert req.polls > 3 and not job.cancel.is_set()


def test_a_waiting_handler_that_is_itself_cancelled_never_leaves_the_lock_held():
    async def go():
        lock = asyncio.Lock()
        ds.STATE["lock"] = lock
        await lock.acquire()  # someone else is running
        job = ds._Job("w")
        waiter = asyncio.create_task(ds._wait_turn(job))
        await asyncio.sleep(0.01)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        lock.release()
        await asyncio.sleep(0.01)
        return lock.locked()

    saved = ds.STATE["lock"]
    try:
        assert asyncio.run(go()) is False
    finally:
        ds.STATE["lock"] = saved


def test_missing_aligner_weights_answer_422_before_any_work(server, tmp_path, monkeypatch):
    """TASK-182.09 AC2 through the endpoint: the real pipeline with upstream's
    real (unloaded) ForcedAligner and an empty offline HF cache gives the typed
    422 naming qwen3-aligner, never the offline-cache 500, and the engine is
    free again at once."""
    from mlx_qwen3_asr.forced_aligner import ForcedAligner

    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client, build = server
    eng, pya, runs = build(TWO_SPEAKERS, TURNS)
    ds.STATE["recording"].aligner = ForcedAligner(model_path=rp.DEFAULT_ALIGNER,
                                                  backend="mlx")
    r = record(client, request_id="no-aligner-1")
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["type"] == "recording_unavailable"
    assert err["reason"] == "aligner_missing" and err["language"] is None
    assert "qwen3-aligner" in err["message"] and err["request_id"] == "no-aligner-1"
    assert runs == [] and eng.generated == 0 and pya.calls == []
    assert not ds.STATE["lock"].locked() and ds.STATE["jobs"] == {}
