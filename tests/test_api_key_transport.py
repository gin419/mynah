"""The API key never reaches an engine's command line (TASK-256).

Until backend 0.4.2 the supervisor started every ASR engine with
`--api-key <key>`. /bin/ps is setuid root on macOS and prints every account's
argv, so the key that config.toml guards with mode 0600 was readable by every
local account and copied into sysdiagnose / crash reports / MDM inventories.
The key now travels in the child's environment ($MYNAH_API_KEY), which macOS
shows only to the same user (mynah.engine_key).

Covered here:
  AC#1  no argv the supervisor builds (every engine kind, relays included)
        carries the key — and a REAL engine process, started with the exact
        argv + environment a backend builds, does not show it in
        `ps -axww -o args` either;
  AC#2  that real engine still serves the configured key (200) and refuses a
        missing (401) or wrong key;
  AC#4  a backend update (install-launchd + the new supervisor generation)
        keeps config.toml and the key byte-for-byte, puts no key in the
        LaunchAgent, and the respawned engines serve that same key — so no
        client needs the key pasted again.
AC#3 (config repair through the new transport) lives in test_config_repair.py.

No model weights load: the real engine runs with its model-loading lifespan
replaced by a no-op; its auth, routing and uvicorn are the shipped ones.
"""
from __future__ import annotations

import os
import plistlib
import socket
import subprocess
import sys
import textwrap
import time

import httpx
import pytest
from starlette.testclient import TestClient

KEY = "sk-mynah-test-transport-key"

# Every engine kind the supervisor can spawn, plus a relayed instance and the
# Enhance LLM: none may carry the key in argv.
CONFIG = f'''\
[server]
host = "127.0.0.1"
api_key = "{KEY}"

[[instances]]
role = "dictation"
engine = "qwen3-mlx"
model = "qwen3-asr-0.6b"
port = 28765

[[instances]]
role = "meeting"
engine = "qwen3-mlx"
model = "qwen3-asr-1.7b"
port = 28766
diarize = true
relay = true

[[instances]]
role = "fire"
engine = "fireredasr-sherpa"
model = "fireredasr2-aed"
port = 28768
fallback = "off"

[[instances]]
role = "enhance"
engine = "mlxlm"
model = "qwen3.5-4b"
port = 28767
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
    os.chmod(paths.config_path(), 0o600)


def _spawn_all(monkeypatch, cfg) -> list[tuple[list[str], dict]]:
    """Start every enabled instance with Popen captured: [(argv, env), ...]."""
    from mynah.supervisor.instance import ServeInstance

    spawned: list[tuple[list[str], dict]] = []

    class _Proc:
        pid = 4242

        def __init__(self, cmd, **kw):
            spawned.append((list(cmd), dict(kw.get("env") or os.environ)))

        def poll(self):
            return None

    monkeypatch.setattr("subprocess.Popen", _Proc)
    for inst in cfg.instances:
        if inst.enabled:
            ServeInstance(cfg, inst).start()
    return spawned


def _assert_no_key_in(argv: list[str], key: str, what: str) -> None:
    joined = " ".join(argv)
    assert key not in joined, f"{what}: key on the command line: {argv}"
    assert "--api-key" not in argv and not any(a.startswith("--api-key=") for a in argv), what


# ------------------------------------------------------------- AC#1 (unit)
def test_no_spawned_argv_carries_the_key_and_every_asr_engine_gets_it_in_env(
        tmp_home, monkeypatch):
    from mynah import config, engine_key

    _write(CONFIG)
    cfg = config.load()
    spawned = _spawn_all(monkeypatch, cfg)

    modules = {}
    for argv, env in spawned:
        _assert_no_key_in(argv, KEY, argv[2] if len(argv) > 2 else argv[0])
        if len(argv) > 2 and argv[1] == "-m":
            modules[argv[2]] = env
    # The three ASR engine modules were all spawned, each with the key in env.
    for module in ("mynah._engine_serve", "mynah.diarize_serve", "mynah._fire_serve"):
        assert modules[module][engine_key.ENV_VAR] == KEY, module
    # The Enhance LLM server too (TASK-257): scanned, and keyed through its env.
    assert modules["mynah._llm_serve"][engine_key.ENV_VAR] == KEY
    assert any("mynah.relay" in " ".join(a) for a, _ in spawned)  # and the relay


def test_the_fire_mlx_backend_keeps_the_key_off_argv_too(tmp_home):
    """fireredasr-mlx builds its own argv (not via the sherpa backend's)."""
    from mynah import engine_key
    from mynah.backends.base import ServeSpec
    from mynah.backends.fireredasr_mlx import FireRedMlxBackend

    seen = {}

    def fake_popen(cmd, **kw):
        seen.update(cmd=list(cmd), env=kw["env"])
        return None

    import mynah.backends.fireredasr_mlx as mod
    with pytest.MonkeyPatch.context() as m:
        m.setattr(mod.subprocess, "Popen", fake_popen)
        FireRedMlxBackend().serve(ServeSpec(model_repo="m", port=1, api_key=KEY, role="r"),
                                  stdout=None, stderr=None)
    _assert_no_key_in(seen["cmd"], KEY, "fireredasr-mlx")
    assert seen["env"][engine_key.ENV_VAR] == KEY


def test_the_supervisor_key_overrides_a_stale_inherited_one(tmp_home, monkeypatch):
    """A MYNAH_API_KEY left in the supervisor's own environment never wins."""
    from mynah import config, engine_key

    monkeypatch.setenv(engine_key.ENV_VAR, "sk-mynah-test-stale")
    _write(CONFIG)
    spawned = _spawn_all(monkeypatch, config.load())
    envs = [env for argv, env in spawned if "mynah._engine_serve" in argv]
    assert envs and envs[0][engine_key.ENV_VAR] == KEY


# ------------------------------------------------------------- engine side
def test_engine_key_resolution_order():
    from mynah import engine_key

    env = {engine_key.ENV_VAR: "  from-env \n"}
    assert engine_key.resolve(None, env) == "from-env"
    assert engine_key.resolve("", env) == "from-env"
    assert engine_key.resolve("   ", env) == "from-env"
    assert engine_key.resolve(" from-flag ", env) == "from-flag"  # explicit flag wins
    assert engine_key.resolve(None, {}) == ""
    assert engine_key.resolve(None, {engine_key.ENV_VAR: "  "}) == ""


@pytest.mark.parametrize("module", ["mynah._engine_serve", "mynah.diarize_serve",
                                    "mynah._fire_serve"])
def test_every_engine_still_refuses_to_start_with_no_key_anywhere(module):
    import importlib

    mod = importlib.import_module(module)
    with pytest.raises(SystemExit) as ei:
        mod.main(["--port", "18990"])
    assert "MYNAH_API_KEY" in str(ei.value.code)


def test_every_engine_serves_the_env_key(monkeypatch):
    """main() of each engine installs the key from $MYNAH_API_KEY (no flag)."""
    import asyncio
    import types

    from mynah import _engine_serve as es
    from mynah import _fire_serve as fs
    from mynah import diarize_serve as ds
    from mynah import engine_key, silence_guard

    monkeypatch.setenv(engine_key.ENV_VAR, KEY)
    served: dict = {}
    monkeypatch.setitem(sys.modules, "uvicorn",
                        types.SimpleNamespace(run=lambda app, **kw: served.__setitem__("app", app)))
    monkeypatch.setattr(silence_guard, "install", lambda: None)
    for mod in (es, fs, ds):
        monkeypatch.setattr(mod, "_watch_parent", lambda: None)

    assert es.main(["--port", "18991"]) == 0
    assert served["app"].state.server.api_keys_set == {KEY}

    monkeypatch.setitem(ds.STATE, "api_keys", set())
    monkeypatch.setitem(ds.STATE, "model", ds.STATE["model"])
    monkeypatch.setitem(ds.STATE, "dtype", ds.STATE["dtype"])
    monkeypatch.setitem(ds.STATE, "lock", asyncio.Lock())
    monkeypatch.setitem(ds.STATE, "jobs", {})
    monkeypatch.setattr(ds.app.router, "lifespan_context", None)
    assert ds.main(["--port", "18992"]) == 0
    assert ds.STATE["api_keys"] == {KEY}

    assert fs.main(["--port", "18993", "--fallback", "off"]) == 0
    fire = TestClient(served["app"])  # not entered: no engine load
    assert fire.get("/v1/models", headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
    assert fire.get("/v1/models").status_code == 401


def test_the_deprecated_flag_still_works_for_older_supervisors(monkeypatch):
    """Compatibility window: an older supervisor still passes --api-key."""
    import types

    from mynah import _fire_serve as fs

    served: dict = {}
    monkeypatch.setitem(sys.modules, "uvicorn",
                        types.SimpleNamespace(run=lambda app, **kw: served.__setitem__("app", app)))
    monkeypatch.setattr(fs, "_watch_parent", lambda: None)
    assert fs.main(["--api-key", KEY, "--port", "18994", "--fallback", "off"]) == 0
    fire = TestClient(served["app"])
    assert fire.get("/v1/models", headers={"Authorization": f"Bearer {KEY}"}).status_code == 200


# ------------------------------------------------------------- AC#1 + AC#2: a real process
# The real meeting engine module, its model-loading lifespan swapped for a
# no-op so no weights are needed. Everything else — argv parsing, the key
# resolution, the bearer check, uvicorn on a real socket — is the shipped code.
_REAL_ENGINE = textwrap.dedent("""
    import asyncio, contextlib, sys
    import mynah.diarize_serve as ds

    @contextlib.asynccontextmanager
    async def _no_model(app):
        ds.STATE["lock"] = asyncio.Lock()
        yield

    ds.app.router.lifespan_context = _no_model
    raise SystemExit(ds.main(sys.argv[1:]))
""")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def real_engine(tmp_home, monkeypatch):
    """Spawn a real engine with the argv + env Qwen3MlxBackend builds for it."""
    from mynah import engine_key
    from mynah.backends.base import ServeSpec
    from mynah.backends.qwen3_mlx import Qwen3MlxBackend

    port = _free_port()
    built = {}

    def capture(cmd, **kw):
        built.update(cmd=list(cmd), env=dict(kw["env"]))
        return None

    import mynah.backends.qwen3_mlx as mod
    with monkeypatch.context() as m:  # the real Popen again after this block
        m.setattr(mod.subprocess, "Popen", capture)
        Qwen3MlxBackend().serve(ServeSpec(model_repo="none/none", port=port, api_key=KEY,
                                          role="meeting", diarize=True),
                                stdout=None, stderr=None)
    cmd, env = built["cmd"], built["env"]
    assert cmd[1:3] == ["-m", "mynah.diarize_serve"]
    assert env[engine_key.ENV_VAR] == KEY
    # Same interpreter, same engine argv; `-c` stands in for `-m` only to swap
    # the lifespan. PYTHONPATH keeps the child on this checkout's sources.
    src = os.path.dirname(os.path.dirname(os.path.abspath(engine_key.__file__)))
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    argv = [cmd[0], "-c", _REAL_ENGINE, *cmd[3:]]
    proc = subprocess.Popen(argv, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 60
    while True:
        try:
            if httpx.get(f"{base}/health", timeout=1, trust_env=False).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            pytest.fail(f"engine did not come up (exit {proc.poll()})")
        time.sleep(0.2)
    yield proc, base
    proc.kill()
    proc.wait()


def test_a_real_engine_hides_the_key_from_ps_and_still_authenticates(real_engine):
    proc, base = real_engine

    # AC#1: what any local account sees. /bin/ps is setuid root and prints
    # every account's argv; the environment is not part of `-o args`.
    ps = "/bin/ps" if os.path.exists("/bin/ps") else "ps"
    one = subprocess.run([ps, "-ww", "-o", "args=", "-p", str(proc.pid)],
                         capture_output=True, text=True, check=True).stdout
    assert "diarize_serve" in one and "--port" in one  # it IS the engine
    assert KEY not in one
    every = subprocess.run([ps, "-axww", "-o", "args"], capture_output=True, text=True,
                           check=True).stdout
    assert KEY not in every

    # AC#2: the configured key gets in; no key / a wrong key does not.
    def get(headers=None):
        return httpx.get(f"{base}/v1/models", headers=headers, timeout=5, trust_env=False)

    assert get({"Authorization": f"Bearer {KEY}"}).status_code == 200
    assert get().status_code == 401
    assert get({"Authorization": "Bearer sk-mynah-test-wrong"}).status_code in (401, 403)
    assert httpx.get(f"{base}/health", timeout=5, trust_env=False).status_code == 200


def test_a_real_engine_key_is_readable_back_by_its_own_user(real_engine):
    """The same-user read config repair relies on (KERN_PROCARGS2 / /proc)."""
    from mynah import config_repair, engine_key

    proc, _ = real_engine
    got = config_repair.proc_args(proc.pid)
    assert got is not None
    argv, env = got
    assert KEY not in " ".join(argv)
    assert env.get(engine_key.ENV_VAR) == KEY


# ------------------------------------------------------------- AC#4: the update path
def test_a_backend_update_keeps_the_key_and_moves_it_off_argv(tmp_path, monkeypatch):
    """An install from 0.4.2 (key in config.toml, engines on `--api-key`) takes
    the next backend update: the app runs `mynah install-launchd`, which
    rewrites the LaunchAgent and restarts the supervisor; the new supervisor
    respawns every engine. The key must not change and must not move anywhere
    world-readable, so VoiceInk / MacWhisper keep working untouched."""
    from mynah import config, engine_key, paths
    from mynah.launchd import plist

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / ".mynah"))
    paths.ensure_dirs()

    # The existing install: a config.toml exactly as `mynah init` writes it.
    paths.atomic_write_text(paths.config_path(), config.render_default(KEY), mode=0o600)
    before = paths.config_path().read_bytes()

    # The update's install-launchd, with launchctl recorded instead of run.
    class _Done:
        returncode, stdout, stderr = 0, "", ""

    launchctl: list[str] = []
    monkeypatch.setattr(plist.subprocess, "run",
                        lambda args, **kw: (launchctl.append(args[1]), _Done())[1])
    monkeypatch.setattr(plist, "start_btm_refile", lambda: None)
    plist.install()
    assert "bootout" in launchctl and "bootstrap" in launchctl  # the supervisor restarts

    # The key is untouched, and the LaunchAgent (world-readable) never carries it.
    assert paths.config_path().read_bytes() == before
    assert config.load().server.api_key == KEY
    agent = plist.plist_path().read_bytes()
    assert KEY.encode() not in agent
    data = plistlib.loads(agent)
    assert engine_key.ENV_VAR not in data.get("EnvironmentVariables", {})
    assert not any("--api-key" in a for a in data["ProgramArguments"])

    # The new supervisor generation respawns the engines: key in env, not argv.
    cfg = config.load()
    spawned = _spawn_all(monkeypatch, cfg)
    asr = [(a, e) for a, e in spawned
           if any(m in a for m in ("mynah._engine_serve", "mynah.diarize_serve",
                                   "mynah._fire_serve"))]
    assert asr, "the default config spawns at least one ASR engine"
    for argv, env in asr:
        _assert_no_key_in(argv, KEY, argv[2])
        assert env[engine_key.ENV_VAR] == KEY
    for argv, _ in spawned:
        _assert_no_key_in(argv, KEY, argv[2] if len(argv) > 2 else argv[0])
