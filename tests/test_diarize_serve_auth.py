"""diarize_serve's second lock (TASK-068): an empty key set is a closed door.

`_check_auth` used to read an empty key set as "auth disabled": a meeting engine
that ever came up without a key would have served anyone who reached its port.
main() refuses to start keyless (test_engine_key_guard.py), so that hole was
reachable only by building the app some other way, which is exactly what these
tests (and test_diarize_serve_field.py) do: they drive the module-level app
through TestClient without main(). Now an empty key set rejects every request,
the same as the ASR engine. Zero model weights; nothing loads.
"""
from __future__ import annotations

import asyncio

import pytest
from starlette.testclient import TestClient

import mynah.diarize_serve as ds

WAV = {"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")}


class _NeverCalled:
    """STATE["session"] / STATE["recording"]: any use means auth let a request in."""

    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        self.calls += 1
        raise AssertionError(f"auth let a request reach the engine ({name})")


@pytest.fixture()
def engine(monkeypatch):
    """-> (TestClient with no default headers, the never-called session)."""
    session = _NeverCalled()
    monkeypatch.setitem(ds.STATE, "session", session)
    monkeypatch.setitem(ds.STATE, "recording", None)
    monkeypatch.setitem(ds.STATE, "lock", asyncio.Lock())
    monkeypatch.setitem(ds.STATE, "jobs", {})
    # Bypass the real lifespan (it loads the 1.7B); routes are module-level.
    monkeypatch.setattr(ds.app.router, "lifespan_context", None)
    return TestClient(ds.app), session


def _every_route(client: TestClient, headers: dict[str, str]):
    """One request to each route behind _check_auth."""
    return {
        "models": client.get("/v1/models", headers=headers),
        "dictation": client.post("/v1/audio/transcriptions", headers=headers,
                                 files=WAV, data={"diarize": "false"}),
        "diarized": client.post("/v1/audio/transcriptions", headers=headers, files=WAV),
        "recording": client.post("/v1/audio/transcriptions", headers=headers,
                                 files=WAV, data={"mode": "recording"}),
        "cancel": client.post("/v1/recordings/x/cancel", headers=headers),
    }


ANY_CALLER = {
    "no header": {},
    "a key": {"Authorization": "Bearer some-key"},
    "a bare key": {"Authorization": "some-key"},
    "an empty bearer": {"Authorization": "Bearer "},
    "an empty header": {"Authorization": ""},
}


# ------------------------------------------------------- AC 1: empty key set rejects
@pytest.mark.parametrize("caller", ANY_CALLER, ids=list(ANY_CALLER))
def test_an_empty_key_set_rejects_every_request(engine, monkeypatch, caller):
    client, session = engine
    monkeypatch.setitem(ds.STATE, "api_keys", set())
    for route, r in _every_route(client, ANY_CALLER[caller]).items():
        assert r.status_code == 401, (route, r.status_code, r.text)
        assert r.json() == {"detail": "invalid api key",
                            "error": {"type": "unauthorized", "message": "invalid api key"}}
    assert session.calls == 0


def test_check_auth_itself_raises_on_an_empty_key_set(monkeypatch):
    """The unit, without HTTP: no header and any token both raise 401."""
    from fastapi import HTTPException

    monkeypatch.setitem(ds.STATE, "api_keys", set())
    for header in (None, "", "Bearer ", "Bearer anything", "anything"):
        with pytest.raises(HTTPException) as ei:
            ds._check_auth(header)
        assert ei.value.status_code == 401, header


def test_a_blank_key_in_the_set_never_matches(engine, monkeypatch):
    """main() rejects a blank --api-key; if a blank key ever got into the set some
    other way, a missing or empty header must still not match it."""
    client, session = engine
    monkeypatch.setitem(ds.STATE, "api_keys", {""})
    for caller in ({}, {"Authorization": ""}, {"Authorization": "Bearer "}):
        for route, r in _every_route(client, caller).items():
            assert r.status_code == 401, (route, caller)
    assert session.calls == 0


def test_health_stays_open_on_an_empty_key_set(engine, monkeypatch):
    """The supervisor's probe needs no key, on this engine as on the ASR one."""
    client, _ = engine
    monkeypatch.setitem(ds.STATE, "api_keys", set())
    assert client.get("/health").status_code == 200


def test_with_a_key_installed_only_that_key_gets_in(engine, monkeypatch):
    client, _ = engine
    monkeypatch.setitem(ds.STATE, "api_keys", {"k"})
    monkeypatch.setitem(ds.STATE, "model", "Qwen/Qwen3-ASR-1.7B")
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer nope"}).status_code == 401
    ok = client.get("/v1/models", headers={"Authorization": "Bearer k"})
    assert ok.status_code == 200
    assert ok.json()["data"][0]["id"] == "Qwen/Qwen3-ASR-1.7B"


# ------------------------------------------------------- AC 3: main() still refuses
@pytest.mark.parametrize("argv", [[], ["--api-key", ""], ["--api-key", "  "]])
def test_main_still_refuses_to_start_without_a_key(monkeypatch, argv):
    """The first lock is unchanged: main() dies before uvicorn and before it
    touches STATE, so the closed-door set is never even served."""
    import sys
    import types

    def no_serving(*a, **k):
        raise AssertionError("main() started serving without a key")

    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=no_serving))
    monkeypatch.setitem(ds.STATE, "api_keys", set())
    with pytest.raises(SystemExit) as ei:
        ds.main([*argv, "--port", "18997"])
    assert "mynah.diarize_serve" in str(ei.value.code)
    assert "api_key" in str(ei.value.code)
    assert ds.STATE["api_keys"] == set()


def test_main_stores_the_key_stripped_so_a_padded_key_still_matches(monkeypatch, engine):
    """_check_auth strips the token it compares, so main() must store the key
    stripped too: a padded `--api-key " k "` used to install {" k "}, which no
    request could ever match (401 to everything while /health stays green)."""
    import sys
    import types

    client, _ = engine
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda *a, **k: None))
    monkeypatch.setattr(ds, "_watch_parent", lambda: None)
    monkeypatch.setitem(ds.STATE, "api_keys", set())
    monkeypatch.setitem(ds.STATE, "model", ds.STATE.get("model"))
    monkeypatch.setitem(ds.STATE, "dtype", ds.STATE.get("dtype"))
    assert ds.main(["--api-key", "  k  ", "--port", "18997"]) == 0
    assert ds.STATE["api_keys"] == {"k"}
    assert client.get("/v1/models", headers={"Authorization": "Bearer k"}).status_code == 200
    assert client.get("/v1/models", headers={"Authorization": "Bearer  k "}).status_code == 200


def test_the_no_key_error_does_not_blame_the_meeting_engine_for_08_18():
    """The 2026-08-18 outage was the dictation engine (403 to every key); the
    meeting engine's startup error must not read as if it was the one that broke."""
    assert "dictation engine" in ds._NO_KEY_ERROR
    assert "401" in ds._NO_KEY_ERROR


# ------------------------------------------------------- AC 4: same door as the ASR engine
def test_an_empty_key_set_is_a_closed_door_on_both_engines(engine, monkeypatch):
    """The ASR engine (upstream mlx_qwen3_asr app, which _engine_serve runs) and
    the meeting engine both refuse every keyed route on an empty key set, while
    both keep /health open. Status codes differ by design (upstream answers 403
    for a key it does not know; diarize keeps its typed 401, DECISIONS §26), so
    the parity checked here is the one that matters: nobody gets in."""
    from mlx_qwen3_asr.server import ServerConfig, create_app

    asr = TestClient(create_app(ServerConfig(api_keys=[])))  # no lifespan: no model
    diarize, _ = engine
    monkeypatch.setitem(ds.STATE, "api_keys", set())
    for caller in ({}, {"Authorization": "Bearer some-key"}):
        a = asr.get("/v1/models", headers=caller).status_code
        d = diarize.get("/v1/models", headers=caller).status_code
        assert a in (401, 403) and d == 401, (caller, a, d)
    assert asr.get("/health").status_code == diarize.get("/health").status_code == 200
