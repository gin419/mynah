"""`mynah models probe-hf` — HuggingFace reachability from the backend's own env.

The app must gate its HF fallback on THIS probe (run in the download subprocess's
no-proxy launchd env), not on its own system-proxy-aware network stack — else it
would offer an HF download that the actual download then can't reach. "reachable"
means the host answered with any HTTP status (even 404/401); only a
connection/DNS/timeout failure is unreachable.
"""
import http.server
import socketserver
import threading

from mynah import cli


def _serve(status: int):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(status)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    httpd = socketserver.TCPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def test_probe_reachable_when_host_answers_200(monkeypatch):
    httpd, base = _serve(200)
    try:
        monkeypatch.setenv("HF_ENDPOINT", base)
        result = cli._probe_hf("acme/x")
        assert result["reachable"] is True
        assert result["endpoint"] == base
        assert result["status"] == 200
    finally:
        httpd.shutdown()


def test_probe_reachable_when_host_answers_404(monkeypatch):
    # A 404 (or 401 for a gated repo) still means we connected → reachable.
    httpd, base = _serve(404)
    try:
        monkeypatch.setenv("HF_ENDPOINT", base)
        result = cli._probe_hf("acme/does-not-exist")
        assert result["reachable"] is True
        assert result["status"] == 404
    finally:
        httpd.shutdown()


def test_probe_unreachable_on_dead_port(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:1")
    result = cli._probe_hf("acme/x", timeout=2)
    assert result["reachable"] is False
    assert result["endpoint"] == "http://127.0.0.1:1"
    assert result["detail"]                          # carries the failure reason


def test_probe_defaults_to_real_hf_endpoint(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    # No network here — just assert the endpoint/URL wiring, timeout fast.
    result = cli._probe_hf("acme/x", timeout=0.001)
    assert result["endpoint"] == "https://huggingface.co"
    assert result["url"] == "https://huggingface.co/api/models/acme/x"
