"""GET /mynah/env — the engine answering about its OWN environment.

The point of the route is that nobody else gets to answer for the engine, so
these tests assert it reports *this* process (pid, PATH) rather than anything
the caller supplied.
"""
from __future__ import annotations

import os

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mynah._engine_serve import _add_env_route  # noqa: E402


@pytest.fixture()
def client() -> TestClient:
    app = fastapi.FastAPI()
    _add_env_route(app)
    return TestClient(app)


def test_route_reports_this_process(client):
    body = client.get("/mynah/env").json()
    assert body["pid"] == os.getpid()
    assert body["path"] == os.environ.get("PATH", "")
    assert body["executable"]
    assert body["python"].count(".") >= 1


def test_route_carries_a_verified_ffmpeg_probe(client):
    ff = client.get("/mynah/env").json()["tools"]["ffmpeg"]
    assert set(ff) == {"name", "ok", "path", "version", "detail"}
    assert ff["name"] == "ffmpeg"
    assert isinstance(ff["ok"], bool)
    # ok ⇒ the binary actually ran, so a path must be there too.
    assert not ff["ok"] or ff["path"]


def test_route_sees_a_path_the_caller_cannot_fake(client, monkeypatch):
    """The whole reason the route exists: it reports the ENGINE's PATH.

    A GUI-spawned `mynah doctor` inherits launchd's bare PATH and reports that;
    this route reports whatever the serving process actually has.
    """
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert client.get("/mynah/env").json()["path"] == "/usr/bin:/bin"


def test_route_is_read_only_and_needs_no_api_key(client):
    # No Authorization header supplied — the health panel must reach it even
    # when the app's stored key has drifted from the running engine's.
    assert client.get("/mynah/env").status_code == 200
