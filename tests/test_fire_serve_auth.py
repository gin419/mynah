"""_fire_serve's second lock (TASK-189): an empty key set is a closed door.

`create_app.check_auth` used to read an empty key set as "auth disabled": a
FireRed engine that ever came up without a key would have served anyone who
reached its port. main() refuses to start keyless, so that hole was reachable
only by building the app some other way, which is exactly what these tests (and
the FireRed HTTP tests, through the `fire_key` fixture) do: they call create_app()
without main(). Now an empty key set rejects every request, the same as the ASR
engine and the meeting engine (TASK-068). Zero model weights; nothing loads.

The last test drives all three engines with an empty key set.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from starlette.testclient import TestClient

import mynah._fire_serve as fs

WAV = {"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")}


class _NeverCalled:
    """The FireService and the audio loader: any use means auth let a request in."""

    def __init__(self):
        self.calls = 0

    def __call__(self, *a, **k):
        self.calls += 1
        raise AssertionError("auth let a request reach the engine")

    def __getattr__(self, name):
        self.calls += 1
        raise AssertionError(f"auth let a request reach the engine ({name})")


def _fire(api_keys: set[str]):
    """-> (TestClient with no default headers, the never-called engine).

    The client is not entered as a context manager, so the lifespan (which
    builds the engine) never runs: nothing loads, and nothing should be needed.
    """
    engine = _NeverCalled()
    app = fs.create_app(engine, api_keys=api_keys, loader=engine)
    return TestClient(app), engine


def _every_route(client: TestClient, headers: dict[str, str]):
    """One request to each route behind check_auth."""
    return {
        "models": client.get("/v1/models", headers=headers),
        "transcriptions": client.post("/v1/audio/transcriptions", headers=headers, files=WAV),
        "transcriptions/text": client.post("/v1/audio/transcriptions", headers=headers,
                                           files=WAV, data={"response_format": "text"}),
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
def test_an_empty_key_set_rejects_every_request(caller):
    client, engine = _fire(set())
    for route, r in _every_route(client, ANY_CALLER[caller]).items():
        assert r.status_code == 401, (route, r.status_code, r.text)
        assert r.json() == {"detail": "invalid api key"}
    assert engine.calls == 0


def test_a_blank_key_in_the_set_never_matches():
    """main() rejects a blank --api-key; if a blank key ever got into the set some
    other way, a missing or empty header must still not match it."""
    client, engine = _fire({""})
    for caller in ({}, {"Authorization": ""}, {"Authorization": "Bearer "}):
        for route, r in _every_route(client, caller).items():
            assert r.status_code == 401, (route, caller)
    assert engine.calls == 0


def test_health_and_env_stay_open_on_an_empty_key_set():
    """The supervisor's probe needs no key, on this engine as on the others; the
    read-only /mynah/env report is unauthenticated by design (_add_env_route)."""
    client, engine = _fire(set())
    assert client.get("/health").status_code == 200
    assert client.get("/mynah/env").status_code == 200
    assert engine.calls == 0


def test_with_a_key_installed_only_that_key_gets_in(fire_key):
    service = fs.FireService(lambda x: "你好", None, log=lambda m: None)
    app = fs.create_app(lambda: service, api_keys={fire_key},
                        loader=lambda p: np.full(16000, 0.3, np.float32))
    with TestClient(app) as c:
        assert c.get("/v1/models").status_code == 401
        assert c.get("/v1/models", headers={"Authorization": "Bearer nope"}).status_code == 401
        ok = c.get("/v1/models", headers={"Authorization": f"Bearer {fire_key}"})
        assert ok.status_code == 200
        assert ok.json()["data"][0]["id"] == fs.PRIMARY_NAME
        r = c.post("/v1/audio/transcriptions", files=WAV,
                   headers={"Authorization": f"Bearer {fire_key}"})
        assert r.status_code == 200 and r.json()["text"] == "你好"


# ------------------------------------------------------- the first lock: main()
@pytest.fixture()
def no_serving(monkeypatch):
    """main() without uvicorn or the orphan watcher; records what it would serve."""
    seen: dict = {}

    def run(app, **kw):
        seen["app"] = app

    def create_app(factory, *, api_keys, model_name=fs.PRIMARY_NAME, **kw):
        seen["api_keys"] = api_keys
        return object()

    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=run))
    monkeypatch.setattr(fs, "_watch_parent", lambda: None)
    monkeypatch.setattr(fs, "create_app", create_app)
    return seen


@pytest.mark.parametrize("argv", [[], ["--api-key", ""], ["--api-key", "  "]])
def test_main_still_refuses_to_start_without_a_key(no_serving, argv):
    """main() dies before it builds or serves an app, so the closed-door set is
    never even served."""
    with pytest.raises(SystemExit) as ei:
        fs.main([*argv, "--port", "18996"])
    assert "mynah._fire_serve" in str(ei.value.code)
    assert "api_key" in str(ei.value.code)
    assert no_serving == {}


def test_main_stores_the_key_stripped(no_serving):
    """check_auth strips the token it compares, so a padded --api-key stored as
    given could never match: 401 to everything while /health stays green."""
    assert fs.main(["--api-key", "  padded-key \n", "--port", "18996"]) == 0
    assert no_serving["api_keys"] == {"padded-key"}


# ------------------------------------------------------- AC 3: all three engines
def test_an_empty_key_set_is_a_closed_door_on_all_three_engines(monkeypatch):
    """The ASR engine (_engine_serve._build_app, the app the supervisor serves:
    upstream's mlx_qwen3_asr app plus Mynah's routes and lifespan), the
    meeting engine (diarize_serve) and the FireRed engine (_fire_serve) all refuse
    every keyed route on an empty key set, while all keep /health open. Status
    codes differ by design (upstream answers 401 without a header and 403 for a
    key it does not know; ours answer a typed 401), so the parity checked here
    is the one that matters: nobody gets in."""
    import asyncio

    from mlx_qwen3_asr.server import ServerConfig

    import mynah._engine_serve as es
    import mynah.diarize_serve as ds
    import mynah.fp16_decode as fp16
    import mynah.silence_guard as sg

    # The served app, not bare upstream: a later change to _build_app that adds a
    # route or middleware in front of upstream's _check_auth is caught here.
    # silence_guard.install and fp16_decode.install patch upstream process-wide;
    # they have no say in auth, so they are stubbed out rather than left
    # installed for later tests.
    monkeypatch.setattr(sg, "install", lambda: None)
    monkeypatch.setattr(fp16, "install", lambda: None)
    asr = TestClient(es._build_app(ServerConfig(api_keys=[])))  # no lifespan: no model
    assert asr.get("/mynah/env").status_code == 200  # it is Mynah's app

    monkeypatch.setitem(ds.STATE, "api_keys", set())
    monkeypatch.setitem(ds.STATE, "session", _NeverCalled())
    monkeypatch.setitem(ds.STATE, "recording", None)
    monkeypatch.setitem(ds.STATE, "lock", asyncio.Lock())
    monkeypatch.setitem(ds.STATE, "jobs", {})
    monkeypatch.setattr(ds.app.router, "lifespan_context", None)  # it loads the 1.7B
    diarize = TestClient(ds.app)

    fire, fire_engine = _fire(set())

    engines = {"asr": asr, "diarize": diarize, "fire": fire}
    for caller in ANY_CALLER.values():
        for name, client in engines.items():
            for route in ("models", "transcriptions"):
                r = (client.get("/v1/models", headers=caller) if route == "models" else
                     client.post("/v1/audio/transcriptions", headers=caller, files=WAV))
                assert r.status_code in (401, 403), (name, route, caller, r.status_code)
                if name != "asr":
                    assert r.status_code == 401, (name, route, caller)
    for name, client in engines.items():
        assert client.get("/health").status_code == 200, name
    assert ds.STATE["session"].calls == 0 and fire_engine.calls == 0
