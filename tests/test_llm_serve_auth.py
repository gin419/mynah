"""The Enhance LLM server requires the API key and serves only its own model (TASK-257).

Until backend 0.4.2 `mynah._llm_serve` (the launcher around `mlx_lm server`)
had no authentication at all: any local process, under any account, could use
the model, keep the GPU busy, or make it load another model by naming one.

Covered here:
  AC#1  every route except `GET /health` answers 401 without the key (and with
        a wrong one); with the key the same routes reach mlx_lm and work;
  AC#2  every internal caller sends the key and keeps working end to end
        against a real server process: the supervisor's health probe
        (MlxLmBackend.health), the text cleanup client (`mynah clean`, the
        meeting flow), `mynah status` and `mynah doctor`; the key goes only to
        an endpoint Mynah serves, never to LM Studio or another machine;
  AC#3  the key is not on the server's command line (`ps -axww -o args`);
  AC#4  a request naming a model that is neither the started model nor a
        registered alias (or a request-chosen adapter / draft model) loads
        nothing: the started model stays, and no load is attempted.

The real server runs the shipped launcher and the shipped mlx_lm HTTP server on
a random free port under a throwaway MYNAH_HOME. Only two mlx_lm internals are
faked so no weights are needed: `ModelProvider._load` (records each load
instead of reading weights) and `ResponseGenerator._serve_single` (answers
"ECHO: <last message>" instead of running the model). The request parsing, the
generation thread, ModelProvider.load and the HTTP handler are mlx_lm's own.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import textwrap
import time
import types

import httpx
import pytest

KEY = "sk-mynah-test-llm-auth-key"
STARTED = "mynah-test/enhance-started"
ALIAS = "mynah-test/enhance-alias"
OTHER = "someone/else-entirely"

# The child: the shipped launcher, with the two fakes described above.
_FAKE_LLM = textwrap.dedent("""
    import json, os, sys
    from mlx_lm import server

    LOG = os.environ["MYNAH_TEST_LOAD_LOG"]

    def _load(self, model_path, adapter_path=None, draft_model_path=None):
        with open(LOG, "a") as fh:
            fh.write(json.dumps([model_path, adapter_path, draft_model_path]) + "\\n")
        self.model_key = (model_path, adapter_path, draft_model_path)
        self.model = self.tokenizer = object()
        self.draft_model = None
        self.is_batchable = False

    def _serve_single(self, item):
        rqueue, request, args = item
        rqueue.put(server.GenerationContext(
            has_tool_calling=False, has_thinking=False, tool_parser=None,
            sequences={(-1,): ""}, prompt=[0]))
        text = "ECHO: " + (request.messages[-1]["content"] if request.messages
                           else request.prompt)
        rqueue.put(server.Response(text=text, token=1, state="normal", match=None,
                                   logprob=0.0, finish_reason="stop", top_tokens=()))
        rqueue.put(None)

    server.ModelProvider._load = _load
    server.ResponseGenerator._serve_single = _serve_single

    from mynah import _llm_serve
    _llm_serve.main()
""")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _config(port: int, cleanup_endpoint: str | None = None) -> str:
    endpoint = cleanup_endpoint or f"http://127.0.0.1:{port}/v1"
    return textwrap.dedent(f'''\
        [server]
        host = "127.0.0.1"
        api_key = "{KEY}"

        [[instances]]
        role = "enhance"
        engine = "mlxlm"
        model = "qwen3.5-4b"
        port = {port}

        [cleanup]
        backend = "mlxlm"
        endpoint = "{endpoint}"
        model = "{ALIAS}"
        ''')


@pytest.fixture(scope="module")
def llm(tmp_path_factory):
    """A real Enhance server, spawned with exactly the argv + env MlxLmBackend
    builds (the supervisor's ServeSpec), on a random port under a temp home."""
    from mynah import engine_key
    from mynah.backends import mlxlm
    from mynah.backends.base import ServeSpec

    tmp = tmp_path_factory.mktemp("llm")
    port = _free_port()
    built = {}

    def capture(cmd, **kw):
        built.update(cmd=list(cmd), env=dict(kw["env"]))
        return None

    (tmp / "hf" / "hub").mkdir(parents=True)  # /v1/models scans this cache
    real_popen = mlxlm.subprocess.Popen
    mlxlm.subprocess.Popen = capture
    try:
        mlxlm.MlxLmBackend().serve(
            ServeSpec(model_repo=STARTED, port=port, api_key=KEY, role="enhance",
                      env={"HF_HOME": str(tmp / "hf"),
                           "MYNAH_LLM_MODEL_ALIASES": ALIAS,
                           "MYNAH_HOME": str(tmp / "home")}),
            stdout=None, stderr=None)
    finally:
        mlxlm.subprocess.Popen = real_popen
    cmd, env = built["cmd"], built["env"]
    assert cmd[1:3] == ["-m", "mynah._llm_serve"]
    assert env[engine_key.ENV_VAR] == KEY
    load_log = tmp / "loads.jsonl"
    env["MYNAH_TEST_LOAD_LOG"] = str(load_log)
    # Same interpreter and argv; `-c` stands in for `-m` only to add the fakes.
    # PYTHONPATH keeps the child on this checkout's sources.
    src = os.path.dirname(os.path.dirname(os.path.abspath(engine_key.__file__)))
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    log = (tmp / "engine.log").open("wb")
    proc = subprocess.Popen([cmd[0], "-c", _FAKE_LLM, *cmd[3:]], env=env,
                            stdout=log, stderr=log, start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 90
    while True:
        try:
            if httpx.get(f"{base}/health", timeout=1, trust_env=False).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            pytest.fail(f"LLM server did not come up (exit {proc.poll()}): "
                        f"{(tmp / 'engine.log').read_text(errors='replace')[-2000:]}")
        time.sleep(0.2)
    yield types.SimpleNamespace(proc=proc, base=base, port=port, cmd=cmd, load_log=load_log)
    proc.kill()
    proc.wait()
    log.close()


def _loads(llm) -> list[list]:
    if not llm.load_log.exists():
        return []
    return [json.loads(line) for line in llm.load_log.read_text().splitlines() if line]


def _chat(llm, model, headers=None, **extra):
    body = {"model": model, "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8, **extra}
    return httpx.post(f"{llm.base}/v1/chat/completions", json=body, headers=headers,
                      timeout=30, trust_env=False)


AUTH = {"Authorization": f"Bearer {KEY}"}

# Every route mlx_lm serves, plus ones it does not: none may answer without the key.
ROUTES = [
    ("GET", "/v1/models"),
    ("GET", f"/v1/models/{STARTED}"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/chat/completions"),
    ("POST", "/v1/completions"),
    ("OPTIONS", "/v1/chat/completions"),
    ("GET", "/no/such/route"),
    ("PUT", "/v1/models"),
    ("DELETE", "/v1/models"),
    ("GET", "/health?verbose=1"),   # only the exact /health is open
    ("POST", "/health"),
]


# ------------------------------------------------------------------ AC#1
@pytest.mark.parametrize("method,path", ROUTES)
def test_every_route_but_health_refuses_a_missing_or_wrong_key(llm, method, path):
    for headers in (None, {"Authorization": "Bearer sk-mynah-test-wrong"},
                    {"Authorization": "Bearer"}, {"Authorization": KEY},  # no scheme
                    {"Authorization": f"Basic {KEY}"}):
        r = httpx.request(method, f"{llm.base}{path}", headers=headers,
                          json={"model": STARTED, "prompt": "x",
                                "messages": [{"role": "user", "content": "x"}]}
                          if method == "POST" else None,
                          timeout=10, trust_env=False)
        assert r.status_code == 401, (method, path, headers, r.status_code, r.text)
        assert r.json()["error"]["type"] == "unauthorized"
        assert r.headers.get("www-authenticate") == "Bearer"


def test_health_stays_open(llm):
    r = httpx.get(f"{llm.base}/health", timeout=5, trust_env=False)
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_with_the_key_the_routes_work(llm):
    r = httpx.get(f"{llm.base}/v1/models", headers=AUTH, timeout=10, trust_env=False)
    assert r.status_code == 200 and r.json()["object"] == "list"
    # A padded token and a lower-case scheme are accepted, like the ASR engines.
    r = httpx.get(f"{llm.base}/v1/models", headers={"Authorization": f"bearer  {KEY}"},
                  timeout=10, trust_env=False)
    assert r.status_code == 200
    r = _chat(llm, STARTED, AUTH)
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "ECHO: hello"
    r = httpx.post(f"{llm.base}/v1/completions", headers=AUTH, timeout=30, trust_env=False,
                   json={"model": "default_model", "prompt": "hi", "max_tokens": 4})
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["text"] == "ECHO: hi"
    r = httpx.options(f"{llm.base}/v1/chat/completions", headers=AUTH, timeout=10,
                      trust_env=False)
    assert r.status_code == 204


def test_a_refused_request_body_is_not_read_as_a_second_request(llm):
    """401 closes the connection: the unread POST body must not be parsed as
    the next request on a kept-alive connection."""
    with httpx.Client(trust_env=False, timeout=10) as c:
        r = c.post(f"{llm.base}/v1/chat/completions",
                   content=b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n",
                   headers={"Content-Type": "application/json"})
        assert r.status_code == 401
        assert r.headers.get("connection") == "close"
        assert c.get(f"{llm.base}/v1/models", headers=AUTH).status_code == 200


# ------------------------------------------------------------------ AC#3
def test_the_key_is_not_on_the_servers_command_line(llm):
    ps = "/bin/ps" if os.path.exists("/bin/ps") else "ps"
    one = subprocess.run([ps, "-ww", "-o", "args=", "-p", str(llm.proc.pid)],
                         capture_output=True, text=True, check=True).stdout
    assert "--port" in one and str(llm.port) in one  # it IS the server
    assert KEY not in one and "--api-key" not in one
    every = subprocess.run([ps, "-axww", "-o", "args"], capture_output=True, text=True,
                           check=True).stdout
    assert KEY not in every
    assert KEY not in " ".join(llm.cmd)


# ------------------------------------------------------------------ AC#4
def test_a_request_for_another_model_loads_nothing(llm):
    # The started model, its alias and "default_model" are all served by the
    # model already loaded: no second load.
    for name in (STARTED, ALIAS, "default_model"):
        assert _chat(llm, name, AUTH).status_code == 200, name
    before = _loads(llm)
    assert before and all(entry[0] == STARTED for entry in before)

    r = _chat(llm, OTHER, AUTH)
    assert r.status_code == 404
    assert "not served here" in r.json()["error"]
    # A request-chosen adapter or draft model is refused the same way.
    assert _chat(llm, STARTED, AUTH, adapters="/tmp/evil-adapter").status_code == 404
    assert _chat(llm, STARTED, AUTH, draft_model=OTHER).status_code == 404
    assert _loads(llm) == before, "no load was attempted"
    # And the started model is still the one serving.
    r = _chat(llm, ALIAS, AUTH)
    assert r.status_code == 200
    assert _loads(llm) == before


def test_the_guard_refuses_before_upstream_drops_the_model(monkeypatch):
    """Unit level, on mlx_lm's real ModelProvider.load: an unknown name raises
    ModelNotServed and `_load` (which clears the current model first) never runs."""
    from mlx_lm import server

    from mynah import _llm_serve

    # Registered first so monkeypatch restores the real methods afterwards.
    monkeypatch.setattr(server.ModelProvider, "__init__", server.ModelProvider.__init__)
    monkeypatch.setattr(server.ModelProvider, "load", server.ModelProvider.load)
    loads = []

    def fake_init(self, cli_args):
        self.cli_args, self.model_key = cli_args, None
        self.model = self.tokenizer = None
        self._model_map = {"default_model": cli_args.model}
        self._adapter_map = {"default_model": None}
        self._draft_model_map = {"default_model": None}

    monkeypatch.setattr(server.ModelProvider, "__init__", fake_init)
    monkeypatch.setattr(server.ModelProvider, "_load",
                        lambda self, *key: (loads.append(key), setattr(self, "model_key", key)))
    assert _llm_serve.install_model_aliases([ALIAS])
    assert _llm_serve.install_model_guard()
    p = server.ModelProvider(types.SimpleNamespace(model=STARTED))
    p.load("default_model", None, "default_model")
    p.load(ALIAS, None, "default_model")
    p.load(STARTED, None, "default_model")
    assert loads == [(STARTED, None, None)]
    for args in ((OTHER, None, "default_model"),
                 ("default_model", "/tmp/adapter", "default_model"),
                 ("default_model", None, OTHER)):
        with pytest.raises(_llm_serve.ModelNotServed):
            p.load(*args)
    assert loads == [(STARTED, None, None)] and p.model_key == (STARTED, None, None)


# ------------------------------------------------------------------ AC#2
@pytest.fixture
def home(tmp_path, monkeypatch, llm):
    """A throwaway MYNAH_HOME whose config points at the test server's port.
    No supervisor runs; nothing here touches the default ports."""
    from mynah import paths

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / ".mynah"))
    paths.ensure_dirs()
    paths.atomic_write_text(paths.config_path(), _config(llm.port), mode=0o600)
    return tmp_path


def test_the_supervisor_health_probe_sends_the_key(llm):
    from mynah.backends.mlxlm import MlxLmBackend

    be = MlxLmBackend()
    ok = be.health(f"{llm.base}/v1", KEY)
    assert ok and ok.status == 200
    keyless = be.health(f"{llm.base}/v1", "")
    assert not keyless and keyless.auth_failed and keyless.status == 401
    wrong = be.health(f"{llm.base}/v1", "sk-mynah-test-wrong")
    assert not wrong and wrong.auth_failed


def test_text_cleanup_works_with_the_key(home, llm):
    from mynah import config
    from mynah.cleanup import cleaner_for, cleanup_api_key, get_cleaner

    cfg = config.load()
    assert cleanup_api_key(cfg) == KEY  # the endpoint is our own instance
    cleaner = cleaner_for(cfg)
    assert cleaner.available()
    assert cleaner.clean("hello world") == "ECHO: hello world"
    assert cleaner.clean("hello", mode="summary") == "ECHO: hello"
    # The same client without the key is refused: the key is what lets it in.
    assert not get_cleaner(cfg.cleanup).available()


def test_mynah_clean_and_the_meeting_flow_send_the_key(home, llm, monkeypatch, capsys,
                                                       tmp_path):
    from mynah import cli
    from mynah.meetings import flow

    src = tmp_path / "in.txt"
    src.write_text("hello from mynah clean", encoding="utf-8")
    assert cli.main(["clean", str(src)]) == 0
    assert capsys.readouterr().out.strip() == "ECHO: hello from mynah clean"

    # transcribe --clean: the cleanup step of the meeting flow (ASR stubbed).
    monkeypatch.setattr(flow, "_http_transcribe", lambda *a, **k: "spoken words")
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    from mynah import config
    res = flow.transcribe_file(config.load(), str(audio), role="enhance", clean=True)
    assert res.cleaned and res.text == "ECHO: spoken words"


def test_mynah_status_shows_enhance_up(home, llm, capsys):
    from mynah import cli

    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if "enhance" in ln and "/v1" in ln)
    assert "[UP  ]" in line, out


def test_mynah_doctor_passes_enhance_and_cleanup(home, llm):
    from mynah import doctor

    checks = {c.name: c for c in doctor.run_checks()}
    port_row = checks[f"port {llm.port} (enhance)"]
    assert port_row.level == doctor.PASS and "healthy" in port_row.detail, port_row
    cleanup_row = checks["cleanup (mlxlm)"]
    assert cleanup_row.level == doctor.PASS and "reachable" in cleanup_row.detail, cleanup_row


@pytest.mark.parametrize("endpoint", [
    "http://127.0.0.1:1234/v1",             # LM Studio
    "http://192.168.1.20:8767/v1",          # another machine, same port number
    "http://cleanup-canary.invalid/v1",
])
def test_the_key_never_goes_to_an_endpoint_mynah_does_not_serve(tmp_path, monkeypatch,
                                                                 endpoint):
    from mynah import config, paths
    from mynah.cleanup import cleaner_for, cleanup_api_key

    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / ".mynah"))
    paths.ensure_dirs()
    paths.atomic_write_text(paths.config_path(), _config(8767, endpoint), mode=0o600)
    cfg = config.load()
    assert cleanup_api_key(cfg) == ""
    cleaner = cleaner_for(cfg)
    assert cleaner.api_key == ""
    assert "Authorization" not in cleaner._headers()


# ------------------------------------------------------------- the launcher itself
def test_token_matching():
    from mynah._llm_serve import token_matches

    assert token_matches(f"Bearer {KEY}", KEY)
    assert token_matches(f"  bearer   {KEY}  ", KEY)
    assert token_matches(f"BEARER {KEY}", KEY)
    for bad in (None, "", "Bearer", "Bearer ", KEY, f"Basic {KEY}", f"Bearer {KEY}x",
                f"Bearer {KEY[:-1]}", "Bearer sk-mynah-other"):
        assert not token_matches(bad, KEY), bad
    assert not token_matches("Bearer ", "")
    assert not token_matches("Bearer x", "")  # a blank key never matches


def test_the_launcher_refuses_to_start_without_a_key(monkeypatch):
    from mynah import _llm_serve, engine_key

    monkeypatch.delenv(engine_key.ENV_VAR, raising=False)
    monkeypatch.setattr(_llm_serve.runpy, "run_module",
                        lambda *a, **k: pytest.fail("must not reach mlx_lm"))
    with pytest.raises(SystemExit) as ei:
        _llm_serve.main(["--model", STARTED, "--port", "1"])
    assert "MYNAH_API_KEY" in str(ei.value.code)


@pytest.mark.parametrize("argv,env_key", [
    (["--model", STARTED, "--port", "1"], KEY),                      # the supervisor's way
    (["--api-key", KEY, "--model", STARTED, "--port", "1"], ""),     # a hand run
    ([f"--api-key={KEY}", "--model", STARTED, "--port", "1"], ""),
])
def test_the_launcher_installs_the_key_and_hands_mlx_lm_the_rest(monkeypatch, argv, env_key):
    from mynah import _llm_serve, engine_key

    if env_key:
        monkeypatch.setenv(engine_key.ENV_VAR, env_key)
    else:
        monkeypatch.delenv(engine_key.ENV_VAR, raising=False)
    seen = {}
    monkeypatch.setattr(sys, "argv", ["x"])
    monkeypatch.setattr(_llm_serve, "_watch_parent", lambda: None)
    monkeypatch.setattr(_llm_serve, "install_bearer_check", lambda k: seen.setdefault("key", k))
    monkeypatch.setattr(_llm_serve, "install_model_guard", lambda: seen.setdefault("guard", True))
    monkeypatch.setattr(_llm_serve.runpy, "run_module",
                        lambda *a, **k: seen.setdefault("argv", list(sys.argv)))
    _llm_serve.main(argv)
    assert seen["key"] == KEY and seen["guard"]
    assert seen["argv"] == ["mlx_lm", "server", "--model", STARTED, "--port", "1"]
