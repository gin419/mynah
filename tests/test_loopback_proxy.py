"""Loopback requests must bypass every proxy source; others must not.

Root cause pinned here (incident 2026-08-09): launchd children have no proxy
env vars, but on macOS `urllib.request.getproxies()` falls back to _scproxy
(the system proxy) and returns ONLY proxy addresses — never the ExceptionsList
where 127.0.0.1 lives. httpx (trust_env=True) consumes that map and never
calls proxy_bypass(), so health checks / POSTs to http://127.0.0.1:876x were
handed to the system proxy (Surge), whose remote hop can't reach OUR loopback
→ constant ~0.6s proxy 503s → the supervisor kill-looped healthy engines.

The _scproxy layer itself cannot be exercised from a unit test (it reads the
live System Configuration of the machine). These tests poison the ENV VAR
source instead; that is a fair proxy for both, because the fix is a single
switch upstream of both sources — `trust_env=False` (httpx) stops env reading
AND the getproxies() call that pulls in _scproxy; `ProxyHandler({})` (urllib)
pins "no proxies" before getproxies() could ever run.
"""
from __future__ import annotations

import json
import socket
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mynah import netutil
from mynah.backends import openai_asr
from mynah.backends.mlxlm import MlxLmBackend
from mynah.cleanup.openai_chat import OpenAIChatCleaner
from mynah.config import CleanupCfg


# --- helpers -----------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    """Answers every GET with 200 {"data": []}; records request lines.

    Doubles as a recording HTTP proxy: a proxied plain-http GET arrives as an
    absolute-form request line ("GET http://host/path HTTP/1.1"), which lands
    in the same do_GET with self.path = the absolute URL.
    """
    requests: list[str] = []  # overridden per served instance

    def do_GET(self):  # noqa: N802 — BaseHTTPRequestHandler API
        self.requests.append(self.path)
        body = json.dumps({"data": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep pytest output clean
        pass


@pytest.fixture()
def http_200_server():
    """A live loopback server: (port, recorded request paths)."""
    handler = type("H", (_Handler,), {"requests": []})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv.server_address[1], handler.requests
    finally:
        srv.shutdown()
        srv.server_close()


def _dead_port() -> int:
    """A loopback port that refuses connections (grabbed, then released)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _poison_proxy_env(monkeypatch, proxy_url: str) -> None:
    """Point every proxy env var at `proxy_url`; kill NO_PROXY escape hatches
    so the test discriminates (an unfixed client MUST fail through the proxy).
    """
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(var, proxy_url)
        monkeypatch.setenv(var.lower(), proxy_url)
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)


# --- is_loopback_url ----------------------------------------------------------

@pytest.mark.parametrize("url,loopback", [
    ("http://127.0.0.1:8765/v1", True),
    ("http://127.99.3.4:1234", True),          # whole 127.0.0.0/8
    ("http://localhost:1234/v1", True),
    ("http://LOCALHOST:1234/v1", True),         # urlsplit lowercases
    ("http://engine.localhost:8765/v1", True),  # RFC 6761 *.localhost
    ("http://[::1]:8766/v1", True),
    ("http://192.168.1.50:1234/v1", False),     # LAN LM Studio stays proxied
    ("http://10.0.0.2:1234/v1", False),
    ("http://lan-box:1234/v1", False),          # names are NOT resolved
    ("http://huggingface.co/api/models/x", False),
    ("", False),
    ("not a url", False),
])
def test_is_loopback_url(url, loopback):
    assert netutil.is_loopback_url(url) is loopback


# --- loopback targets ignore proxies (the 2026-08-09 fix) ---------------------

def test_asr_health_ignores_proxy_env_for_loopback(http_200_server, monkeypatch):
    """openai_asr.health to 127.0.0.1 succeeds although every proxy env var
    points at a dead port — unfixed httpx would hand the request to the dead
    proxy and report the healthy engine as down."""
    port, _ = http_200_server
    _poison_proxy_env(monkeypatch, f"http://127.0.0.1:{_dead_port()}")
    assert openai_asr.health(f"http://127.0.0.1:{port}/v1", "sk-test") is True


def test_asr_list_models_ignores_proxy_env_for_loopback(http_200_server, monkeypatch):
    port, _ = http_200_server
    _poison_proxy_env(monkeypatch, f"http://127.0.0.1:{_dead_port()}")
    assert openai_asr.list_models(f"http://127.0.0.1:{port}/v1", "sk-test") == []


def test_cleanup_available_ignores_proxy_env_for_loopback(http_200_server, monkeypatch):
    port, _ = http_200_server
    _poison_proxy_env(monkeypatch, f"http://127.0.0.1:{_dead_port()}")
    cleaner = OpenAIChatCleaner(CleanupCfg(endpoint=f"http://127.0.0.1:{port}/v1"))
    assert cleaner.available() is True


def test_mlxlm_health_ignores_proxy_env_for_loopback(http_200_server, monkeypatch):
    """The urllib path: ProxyHandler({}) must shield loopback from env proxies
    (urllib's default opener would only survive via the user's ExceptionsList)."""
    port, _ = http_200_server
    _poison_proxy_env(monkeypatch, f"http://127.0.0.1:{_dead_port()}")
    assert MlxLmBackend().health(f"http://127.0.0.1:{port}/v1", "") is True


# --- non-loopback targets still honor proxies (must not regress) --------------

def test_asr_health_to_non_loopback_goes_through_proxy(http_200_server, monkeypatch):
    """Reverse control: with a NON-loopback host, httpx must still read the
    proxy env — the request must arrive AT the recording proxy (absolute-form
    URI). `.invalid` (RFC 2606) can never resolve, so a pass proves the
    request went to the proxy rather than to the host."""
    port, requests = http_200_server
    _poison_proxy_env(monkeypatch, f"http://127.0.0.1:{port}")
    assert openai_asr.health("http://asr-canary.invalid/v1", "sk-test") is True
    assert requests == ["http://asr-canary.invalid/v1/models"]


def test_cleanup_available_non_loopback_goes_through_proxy(http_200_server, monkeypatch):
    """A LAN/remote cleanup endpoint (user-configurable, e.g. LM Studio on
    another box) keeps its proxy-aware behavior byte-for-byte."""
    port, requests = http_200_server
    _poison_proxy_env(monkeypatch, f"http://127.0.0.1:{port}")
    cleaner = OpenAIChatCleaner(CleanupCfg(endpoint="http://cleanup-canary.invalid/v1"))
    assert cleaner.available() is True
    assert requests == ["http://cleanup-canary.invalid/v1/models"]


# --- netutil.urlopen dispatch seam (deterministic, no sockets) -----------------

def test_urlopen_loopback_uses_no_proxy_opener(monkeypatch):
    opened, sentinel = [], object()
    monkeypatch.setattr(netutil._NO_PROXY_OPENER, "open",
                        lambda req, timeout: opened.append(req) or sentinel)
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: pytest.fail("loopback must not use stock urlopen"))
    req = urllib.request.Request("http://127.0.0.1:8767/v1/models")
    assert netutil.urlopen(req, timeout=1.0) is sentinel
    assert opened == [req]


def test_urlopen_non_loopback_uses_stock_urlopen(monkeypatch):
    opened, sentinel = [], object()
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout: opened.append(req) or sentinel)
    monkeypatch.setattr(netutil._NO_PROXY_OPENER, "open",
                        lambda *a, **k: pytest.fail("non-loopback must keep stock urlopen"))
    req = urllib.request.Request("http://lan-box:8767/v1/models")
    assert netutil.urlopen(req, timeout=1.0) is sentinel
    assert opened == [req]
