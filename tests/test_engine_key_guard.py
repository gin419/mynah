"""An engine spawned without an API key must refuse to start.

Fourth link in the 2026-08-18 chain. `_engine_serve.main()` builds its own
`ServerConfig` and calls `uvicorn.run` directly — it never goes through
upstream's `run_server`, so upstream's `_validate_config` ("at least one API key
is required") never ran. The result was a process that bound its port, answered
health checks, and rejected 100% of traffic: "started successfully" by every
signal the supervisor could see, unusable by every signal that mattered.

`diarize_serve` had the mirror-image bug: its `_check_auth` treated an empty key
set as "auth disabled", so a keyless meeting engine served everyone. Since
TASK-068 an empty set rejects everyone there too (test_diarize_serve_auth.py);
the guard in main() stays the first lock.

Both `main()`s now fail fast, BEFORE the heavy MLX imports — which is also why
these tests run in milliseconds and need no model weights.
"""
from __future__ import annotations

import pytest


@pytest.mark.parametrize("key", ["", "   "])
def test_engine_serve_refuses_an_empty_key(key):
    from mynah import _engine_serve

    with pytest.raises(SystemExit) as ei:
        _engine_serve.main(["--api-key", key, "--port", "18999"])
    msg = str(ei.value.code)
    assert "mynah._engine_serve" in msg
    assert "api_key" in msg  # points at the config field to fix


def test_engine_serve_refuses_when_the_flag_is_absent():
    """The argparse default is "" — the exact argv a keyless config produced."""
    from mynah import _engine_serve

    with pytest.raises(SystemExit):
        _engine_serve.main(["--port", "18999"])


@pytest.mark.parametrize("key", ["", "   "])
def test_diarize_serve_refuses_an_empty_key(key):
    from mynah import diarize_serve

    with pytest.raises(SystemExit) as ei:
        diarize_serve.main(["--api-key", key, "--port", "18998"])
    assert "mynah.diarize_serve" in str(ei.value.code)


def test_diarize_serve_never_leaves_an_empty_key_set():
    """main() never starts with an empty key set. (`_check_auth` would now refuse
    every request on one anyway, TASK-068 — but an engine that starts and
    refuses everything is its own outage, so main() must still die first.)"""
    from mynah import diarize_serve

    with pytest.raises(SystemExit):
        diarize_serve.main(["--api-key", "", "--port", "18998"])
    assert diarize_serve.STATE["api_keys"] == set()  # never populated, never served


def test_guard_fires_before_any_heavy_import(monkeypatch):
    """The check must not depend on mlx / uvicorn being importable — a keyless
    engine has to die instantly and loudly even on a broken install."""
    import builtins

    from mynah import _engine_serve

    real_import = builtins.__import__

    def no_engine_imports(name, *a, **k):
        if name.startswith(("mlx", "uvicorn")):
            raise AssertionError(f"imported {name} before rejecting the empty key")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_engine_imports)
    with pytest.raises(SystemExit):
        _engine_serve.main(["--api-key", ""])


def test_upstream_validator_is_called_as_hardening():
    """We call upstream's private `_validate_config` too — but only as a second
    layer. If upstream ever renames it, our own check still stands (above)."""
    import inspect

    from mynah import _engine_serve

    src = inspect.getsource(_engine_serve.main)
    ours = src.index("raise SystemExit(f\"mynah._engine_serve:")
    upstream = src.index("import _validate_config")
    assert ours < upstream, "our explicit check must come first"
    assert "except ImportError" in src, "the upstream call must be optional"
    assert "_validate_config(config)" in src, "…but it must actually be called"
