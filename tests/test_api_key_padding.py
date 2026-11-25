"""A [server].api_key padded with whitespace works the same everywhere (TASK-192).

Origin: the TASK-189 review. `_fire_serve` and `diarize_serve` stored the key
trimmed and compared a trimmed token; `_engine_serve` (dictation) handed the key
to upstream as given, and upstream compares everything after `Bearer ` verbatim.
A key pasted into config.toml with a stray space therefore worked on two engines
and 403'd on the third.

The fix trims the key ONCE, in config.load(), so the supervisor's probe and the
key every engine is spawned with ($MYNAH_API_KEY since TASK-256, `--api-key`
argv before) carry the same string; each engine's main() keeps
its own trim for a hand-run engine; and the dictation app compares the bearer
token trimmed (as the other two do, though not byte-for-byte: it keeps
upstream's case-insensitive scheme), because Mynah.app sends the config value as
it reads it from the file, untrimmed. config.load() trims ASCII whitespace only,
the same set HTTP trims, and refuses a non-string or non-ASCII key outright, so
the probe can never pass on a key the app's requests would fail with.

The end-to-end test runs the real path with a temp config: config.load() ->
ServeInstance.start() builds each engine's argv and environment (Popen
captured) -> that argv, with that environment, goes through the engine's own main() (uvicorn captured, so the served app is
the real one) -> ServeInstance.health(), the supervisor's probe, reaches each app
over the shared openai_asr client. No model weights load; no port is bound.
"""
from __future__ import annotations

import asyncio
import sys
import types
from urllib.parse import urlsplit

import pytest
from starlette.testclient import TestClient

PADDED = "  padded-key \t"
KEY = "padded-key"

CONFIG = f'''\
[server]
host = "127.0.0.1"
api_key = "{PADDED}"

[[instances]]
role = "dictation"
engine = "qwen3-mlx"
model = "qwen3-asr-0.6b"
port = 18765

[[instances]]
role = "meeting"
engine = "qwen3-mlx"
model = "qwen3-asr-1.7b"
port = 18766
diarize = true

[[instances]]
role = "fire"
engine = "fireredasr-sherpa"
model = "fireredasr2-aed"
port = 18768
fallback = "off"
'''


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    from mynah import paths

    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    paths.ensure_dirs()
    yield tmp_path


def _write(text: str) -> None:
    from mynah import paths

    paths.config_path().write_text(text, encoding="utf-8")


# ------------------------------------------------------------- config.load trims
def test_load_trims_the_key(tmp_home):
    from mynah import config

    _write(CONFIG)
    assert config.load().server.api_key == KEY


@pytest.mark.parametrize("blank", ["", "   ", " \t "])
def test_a_blank_key_is_still_a_config_error(tmp_home, blank):
    """Trimming never turns a blank key into a usable one (TASK-189 behaviour)."""
    from mynah import config

    _write(f'[server]\napi_key = "{blank}"\n')
    with pytest.raises(config.ConfigError):
        config.load()


@pytest.mark.parametrize("value", ["12345", "true", '["a"]'])
def test_a_key_that_is_not_a_string_is_a_config_error(tmp_home, value):
    """No silent str() coercion: the app's parser only reads a quoted key."""
    from mynah import config

    _write(f"[server]\napi_key = {value}\n")
    with pytest.raises(config.ConfigError, match="quoted string"):
        config.load()


@pytest.mark.parametrize("key", [
    "\\u3000padded-key",   # full-width space (CJK IME), leading
    "padded-key\\u00a0",   # no-break space, trailing
    "padded\\u3000key",    # inside
    "padded-k\\u00e9y",    # any other non-ASCII
    "padded\\tkey",        # a control character inside
])
def test_a_non_ascii_or_control_char_in_the_key_is_a_config_error(tmp_home, key):
    """str.strip() would eat U+3000/U+00A0 and green the probe while the app,
    which sends the key untrimmed, 403s on every engine (HTTP trims ASCII only).
    Such a key could never match anywhere, so refuse it loudly at load."""
    from mynah import config

    _write(f'[server]\napi_key = "{key}"\n')
    with pytest.raises(config.ConfigError, match="non-ASCII or control"):
        config.load()


def test_only_ascii_whitespace_is_trimmed(tmp_home):
    from mynah import config

    _write('[server]\napi_key = " \\t\\r\\n padded key \\n"\n')
    assert config.load().server.api_key == "padded key"  # an inner space is kept


# ------------------------------------------------- _engine_serve.main stores trimmed
def test_engine_serve_main_stores_the_key_trimmed(monkeypatch):
    """Like _fire_serve and diarize_serve: a hand-run engine never saw config.load."""
    seen = _capture_engine_serve(monkeypatch)
    from mynah import _engine_serve

    assert _engine_serve.main(["--api-key", PADDED, "--port", "18995"]) == 0
    assert seen["app"].state.server.api_keys_set == {KEY}


# ------------------------------------------------- the dictation app trims the token
@pytest.mark.parametrize("header", [
    f"Bearer {KEY}", f"Bearer {PADDED}", f"bearer   {KEY}", f"  Bearer {KEY}  ",
])
def test_the_dictation_app_compares_the_token_trimmed(monkeypatch, header):
    asr = _asr_app(monkeypatch, KEY)
    assert asr.get("/v1/models", headers={"Authorization": header}).status_code == 200


@pytest.mark.parametrize("header", ["Bearer ", "Bearer    ", "Bearer nope", "Bearer padded-key2",
                                    KEY, f"Basic {KEY}"])
def test_the_trim_lets_no_other_token_in(monkeypatch, header):
    asr = _asr_app(monkeypatch, KEY)
    assert asr.get("/v1/models", headers={"Authorization": header}).status_code in (401, 403)
    assert asr.get("/v1/models").status_code == 401


# ------------------------------------------------- AC: end to end, three engines + probe
def test_a_padded_key_authenticates_the_same_on_all_three_engines_and_the_probe(
        tmp_home, monkeypatch):
    from mynah import config, engine_key
    from mynah import _engine_serve as es
    from mynah import _fire_serve as fs
    from mynah import diarize_serve as ds
    from mynah.backends import openai_asr
    from mynah.supervisor.instance import ServeInstance

    _write(CONFIG)
    cfg = config.load()
    assert cfg.server.api_key == KEY

    # 1. The supervisor spawns each engine: capture argv + env instead of a process.
    spawned: list[list[str]] = []
    envs: dict[str, dict] = {}

    class _Proc:
        pid = 4242

        def __init__(self, cmd, **kw):
            spawned.append(list(cmd))
            envs[cmd[2]] = kw["env"]

    monkeypatch.setattr("subprocess.Popen", _Proc)
    instances = {i.role: ServeInstance(cfg, i) for i in cfg.instances}
    for si in instances.values():
        si.start()
    argv = {cmd[2]: cmd[3:] for cmd in spawned}  # [python, -m, module, *args]
    assert set(argv) == {"mynah._engine_serve", "mynah.diarize_serve", "mynah._fire_serve"}
    for module, args in argv.items():
        assert "--api-key" not in args, module  # TASK-256: never on the command line
        assert envs[module][engine_key.ENV_VAR] == KEY, module
    # Every engine below reads the key from the environment the supervisor gave it.
    monkeypatch.setenv(engine_key.ENV_VAR, envs["mynah._engine_serve"][engine_key.ENV_VAR])

    # 2. Each engine's own main() builds the app it would serve.
    served = _capture_engine_serve(monkeypatch)
    assert es.main(argv["mynah._engine_serve"]) == 0
    asr = TestClient(served["app"])

    monkeypatch.setitem(ds.STATE, "api_keys", set())
    monkeypatch.setitem(ds.STATE, "model", ds.STATE["model"])
    monkeypatch.setitem(ds.STATE, "dtype", ds.STATE["dtype"])
    monkeypatch.setitem(ds.STATE, "lock", asyncio.Lock())
    monkeypatch.setitem(ds.STATE, "jobs", {})
    monkeypatch.setattr(ds.app.router, "lifespan_context", None)  # it loads the 1.7B
    monkeypatch.setattr(ds, "_watch_parent", lambda: None)
    assert ds.main(argv["mynah.diarize_serve"]) == 0
    assert served["app"] is ds.app and ds.STATE["api_keys"] == {KEY}
    diarize = TestClient(ds.app)

    monkeypatch.setattr(fs, "_watch_parent", lambda: None)
    assert fs.main(argv["mynah._fire_serve"]) == 0
    assert served["app"] is not ds.app  # else the "fire" rows re-test diarize
    fire = TestClient(served["app"])  # not entered: the lifespan (engine load) never runs

    by_port = {
        instances["dictation"].inst.engine_port: asr,
        instances["meeting"].inst.engine_port: diarize,
        instances["fire"].inst.engine_port: fire,
    }

    # 3. The supervisor's probe reaches each engine with cfg.server.api_key.
    def get(url, headers=None, **kw):
        u = urlsplit(url)
        return by_port[u.port].get(u.path, headers=headers)

    monkeypatch.setattr(openai_asr.httpx, "get", get)
    for role, si in instances.items():
        h = si.health()
        assert h.ok and h.status == 200, (role, h)

    # 4. A client that sends the key as written in the file (Mynah.app does not
    #    trim it) gets in on every engine too; a wrong key gets in nowhere.
    for name, client in {"asr": asr, "diarize": diarize, "fire": fire}.items():
        for token in (KEY, PADDED):
            r = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
            assert r.status_code == 200, (name, repr(token), r.status_code)
        r = client.get("/v1/models", headers={"Authorization": "Bearer padded-key-x"})
        assert r.status_code in (401, 403), name


# ------------------------------------------------------------------ helpers
def _capture_engine_serve(monkeypatch) -> dict:
    """Stub uvicorn and the orphan watcher; record the app main() would serve."""
    import mynah._engine_serve as es
    import mynah.silence_guard as sg

    seen: dict = {}
    monkeypatch.setitem(sys.modules, "uvicorn",
                        types.SimpleNamespace(run=lambda app, **kw: seen.__setitem__("app", app)))
    monkeypatch.setattr(es, "_watch_parent", lambda: None)
    # silence_guard patches upstream process-wide and has no say in auth.
    monkeypatch.setattr(sg, "install", lambda: None)
    return seen


def _asr_app(monkeypatch, key: str) -> TestClient:
    from mlx_qwen3_asr.server import ServerConfig

    import mynah._engine_serve as es
    import mynah.silence_guard as sg

    monkeypatch.setattr(sg, "install", lambda: None)
    return TestClient(es._build_app(ServerConfig(api_keys=[key])))  # no lifespan: no model
