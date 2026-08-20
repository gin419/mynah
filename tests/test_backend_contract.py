"""Validate the OpenAI ASR HTTP contract with a mock server — zero model weights.

Stands up a tiny http.server implementing GET /v1/models and
POST /v1/audio/transcriptions, then exercises Qwen3MlxBackend.health / transcribe.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _auth_ok(self) -> bool:
        return self.headers.get("Authorization") == "Bearer testkey"

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            if not self._auth_ok():
                self.send_response(401); self.end_headers(); return
            body = json.dumps({"object": "list", "data": [{"id": "Qwen/Qwen3-ASR-0.6B"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        if self.path == "/v1/audio/transcriptions":
            if not self._auth_ok():
                self.send_response(401); self.end_headers(); return
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)  # drain multipart body
            body = json.dumps({"text": "hello world", "segments": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()


@pytest.fixture
def mock_server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}/v1"
    srv.shutdown()


def test_health(mock_server):
    from mynah.backends.qwen3_mlx import Qwen3MlxBackend

    be = Qwen3MlxBackend()
    # health() returns a bool-ish Health, so truthiness keeps its old meaning…
    ok = be.health(mock_server, "testkey")
    assert ok and ok.status == 200 and not ok.auth_failed
    # …while a rejected key is now distinguishable from "no answer": the
    # supervisor must not restart an engine that is up and refusing our key.
    bad = be.health(mock_server, "wrongkey")
    assert not bad and bad.status == 401 and bad.auth_failed


def test_transcribe(mock_server, tmp_path):
    from mynah.backends.qwen3_mlx import Qwen3MlxBackend

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF....WAVEfmt ")  # content irrelevant to the mock
    be = Qwen3MlxBackend()
    t = be.transcribe(mock_server, "testkey", str(wav), context="foo bar")
    assert t.text == "hello world"
    assert t.segments == []


def test_supports():
    from mynah.backends.qwen3_mlx import Qwen3MlxBackend

    be = Qwen3MlxBackend()
    assert be.supports("http") is True
    assert be.supports("context") is True
    assert be.supports("diarize") is False  # not over HTTP


class _LLMHandler(BaseHTTPRequestHandler):
    """Mimics mlx_lm.server: GET /v1/models → 200 (loopback, no auth), 404 else —
    so a doubled-/v1 URL (/v1/v1/models) 404s exactly like the real server does."""

    def log_message(self, *a):  # silence
        pass

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "qwen3.5-4b"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()


@pytest.fixture
def mock_llm_server():
    srv = HTTPServer(("127.0.0.1", 0), _LLMHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}/v1"   # base already carries /v1, like Config.base_url()
    srv.shutdown()


def test_mlxlm_health_appends_single_v1(mock_llm_server):
    """Regression: Config.base_url() already ends in /v1, so the mlxlm health check
    must request /v1/models — NOT /v1/v1/models. The doubled prefix 404s, which made
    the supervisor mark the enhance instance unhealthy and restart-loop it (~59×/
    afternoon), cold-reloading the 4B and freezing app-side dictation."""
    from mynah.backends.mlxlm import MlxLmBackend

    be = MlxLmBackend()
    # Correct: base(/v1) + /models = /v1/models → 200.
    assert be.health(mock_llm_server, "")
    # Proof of the bug's shape: an extra /v1 in the base yields /v1/v1/models → 404.
    doubled = be.health(mock_llm_server.rstrip("/") + "/v1", "")
    assert not doubled and doubled.status == 404
    assert not doubled.auth_failed  # a 404 IS restartable — don't confuse the two
