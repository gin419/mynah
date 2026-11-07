"""The diarize endpoint's `diarize` form field — zero model weights.

Mynah.app sends `diarize=false` for dictation clips routed to the 1.7B (and
Sharpen): plain accurate ASR, no pyannote, no 〔发言人N〕 labels landing at the
cursor. Clients that omit the field (MacWhisper) must keep the labeled
behavior byte-for-byte. Stubs STATE["session"] so no model loads.

The app is driven through TestClient without main(), so main() never installs a
key: the `client` fixture installs one and sends it on every request, because an
empty key set rejects everything (TASK-068).
"""
import asyncio

import pytest
from starlette.testclient import TestClient

import mynah.diarize_serve as ds


class _FakeResult:
    def __init__(self, diarized: bool):
        self.text = "hello world"
        self.language = "en"
        self.segments = []
        self.speaker_segments = (
            [{"speaker": "SPEAKER_00", "text": "hello world", "start": 0.0, "end": 1.0}]
            if diarized else []
        )


class _FakeSession:
    def __init__(self):
        self.calls = []

    def transcribe(self, path, **kwargs):
        self.calls.append(kwargs)
        return _FakeResult(diarized=kwargs.get("diarize", False))


KEY = "test-diarize-key"


@pytest.fixture()
def api_key(monkeypatch):
    """What main() would install from --api-key."""
    monkeypatch.setitem(ds.STATE, "api_keys", {KEY})
    return KEY


@pytest.fixture()
def client(monkeypatch, api_key):
    fake = _FakeSession()
    monkeypatch.setitem(ds.STATE, "session", fake)
    monkeypatch.setitem(ds.STATE, "lock", asyncio.Lock())
    # Bypass the real lifespan (it loads the 1.7B); routes are module-level.
    app = ds.app
    saved = app.router.lifespan_context
    app.router.lifespan_context = None
    yield TestClient(app, headers={"Authorization": f"Bearer {api_key}"}), fake
    app.router.lifespan_context = saved


def _post(client, **extra):
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")},
        data={"model": "m", "response_format": "json", **extra},
    )


def test_omitted_field_keeps_diarizing_default(client):
    c, fake = client
    r = _post(c)
    assert r.status_code == 200
    assert fake.calls[-1].get("diarize") is True
    assert "〔发言人1〕" in r.json()["text"]


def test_diarize_false_serves_plain_asr(client):
    c, fake = client
    r = _post(c, diarize="false")
    assert r.status_code == 200
    assert "diarize" not in fake.calls[-1]          # plain transcribe path
    assert r.json()["text"] == "hello world"        # no labels
    assert r.json()["segments"] == []


def test_diarize_true_explicit(client):
    c, fake = client
    r = _post(c, diarize="true")
    assert r.status_code == 200
    assert fake.calls[-1].get("diarize") is True
