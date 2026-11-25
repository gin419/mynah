"""Engine-serve shim — wraps `mlx_qwen3_asr`'s FastAPI server with a main-thread warmup.

Why this exists:
    Upstream's `mlx-qwen3-asr serve` loads the model on the main thread but runs
    every transcription via `asyncio.to_thread` (a worker thread). MLX 0.31.x binds
    GPU streams per-thread, so the model's FIRST inference on a worker thread throws
    `RuntimeError: There is no Stream(gpu, 1) in current thread.` (at
    generate._sample -> mx.argmax(logits).item()), and the endpoint 500s forever.

    Empirically, once ONE inference has run on the main thread, all subsequent
    worker-thread inferences succeed. So we reuse upstream's `create_app` unchanged
    and only wrap its lifespan: after the model is loaded, we run a single blocking
    warmup transcription on the main thread (the event-loop thread) before the server
    starts accepting requests. The health endpoint therefore only goes green once the
    engine is genuinely usable.

This keeps upstream untouched (no site-packages patching) and is fully distributable.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path

from . import engine_key


def _watch_parent() -> None:
    """Exit if orphaned (supervisor died) so we don't hold the port as a zombie.

    When our parent supervisor dies, macOS reparents us to launchd (pid 1). If we
    kept running we'd block the relaunched supervisor from binding our port.
    """
    while True:
        time.sleep(3)
        if os.getppid() == 1:
            os._exit(0)


def _warmup_audio_path() -> str | None:
    try:
        with resources.as_file(resources.files("mynah") / "data" / "warmup_1s.wav") as p:
            path = Path(p)
            return str(path) if path.exists() else None
    except (FileNotFoundError, ModuleNotFoundError):
        return None


def _main_thread_warmup(session) -> None:
    """Run one inference on the MAIN thread to initialise MLX stream state."""
    wav = _warmup_audio_path()
    try:
        if wav:
            session.transcribe(wav)
        else:
            import numpy as np
            session.transcribe(np.zeros(16000, dtype=np.float32))
        print("[mynah] main-thread warmup complete — engine ready", flush=True)
    except Exception as exc:  # noqa: BLE001 — warmup must never crash startup
        print(f"[mynah] main-thread warmup failed (continuing): {exc}", flush=True)


def _add_env_route(app) -> None:
    """Expose the ENGINE's own environment at GET /mynah/env.

    Why: the health panel used to shell out `mynah doctor` from the GUI and
    then label the result as the *engine's* capability — two independently
    constructed environments that agree only by luck. A Finder-launched app
    hands its children launchd's bare PATH (/usr/bin:/bin:/usr/sbin:/sbin), so
    /opt/homebrew/bin vanishes and ffmpeg reads as missing on a machine where
    this process can see it perfectly well. Every exported diagnostics bundle
    then carried that false reading.

    The durable fix is not another patch to the GUI's env construction: it is
    to stop asking a different process. Transcoding actually happens HERE
    (mlx_qwen3_asr's audio.py shells out to ffmpeg from this process), so this
    is the only process whose answer is authoritative.

    Deliberately read-only and unauthenticated: it reports, never acts, and the
    health panel must reach it even when the app's stored api_key has drifted
    from the running engine's.
    """
    import os
    import sys

    from .toolprobe import probe_ffmpeg

    @app.get("/mynah/env")
    def mynah_env() -> dict:
        return {
            "pid": os.getpid(),
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "path": os.environ.get("PATH", ""),
            "tools": {"ffmpeg": probe_ffmpeg().as_dict()},
        }


def _trim_bearer(value: bytes) -> bytes:
    """`Bearer <token>` with the whitespace around the token removed."""
    value = value.strip()
    scheme, sep, token = value.partition(b" ")
    if sep and scheme.lower() == b"bearer":
        return scheme + b" " + token.strip()
    return value


class _TrimBearer:
    """Compare the bearer token trimmed, as the other two engines also do.

    Upstream's `_check_auth` takes everything after the first space as the key,
    so `Bearer  key` (or a key the client read with a stray space) is a 403
    here while `_fire_serve` and `diarize_serve` strip the token and accept it.
    Not an exact copy of theirs: those match a case-sensitive `Bearer ` prefix,
    while this keeps upstream's case-insensitive scheme (`bearer key` was already
    accepted here) and trims the header ends too. Over real HTTP the ends are
    already trimmed by h11, so the only remaining difference is that scheme case,
    which predates TASK-192. ASCII whitespace only (bytes.strip()); config.load()
    trims the same set, so the probe and the app see the same key.
    The app sends the [server].api_key string as it reads it from config.toml,
    untrimmed, so a padded key in the file would still have failed dictation
    alone after config.load() started trimming its side (TASK-192). Pure ASGI:
    it rewrites only the Authorization header and leaves the rest untouched.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope = {**scope, "headers": [
                (k, _trim_bearer(v) if k == b"authorization" else v)
                for k, v in scope["headers"]
            ]}
        await self.app(scope, receive, send)


def _build_app(config):
    from mlx_qwen3_asr.server import create_app

    from .fp16_decode import install as _fp16_decode
    from .silence_guard import install as _silence_guard

    _silence_guard()  # no context-hint text out of silent chunks (TASK-177)
    _fp16_decode()  # decoder in fp16, not float32 (TASK-212)
    app = create_app(config)
    _add_env_route(app)
    app.add_middleware(_TrimBearer)
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def warm_lifespan(app_):
        # original_lifespan loads the model into app.state.server.session (main thread)
        async with original_lifespan(app_):
            state = app_.state.server
            if getattr(state, "session", None) is not None:
                _main_thread_warmup(state.session)
            yield

    app.router.lifespan_context = warm_lifespan
    return app


_NO_KEY_ERROR = (
    "refusing to start without an API key ($MYNAH_API_KEY, or the deprecated\n"
    "--api-key).\n"
    "An engine with an empty key set does not mean 'auth disabled' — it rejects\n"
    "EVERY request (401 without a header, 403 with any key) while still binding\n"
    "its port and answering health checks, so its supervisor sees a 'started'\n"
    "engine that is 100% unusable. That is exactly how 2026-08-18 stayed broken\n"
    "for 39 hours. Fix [server].api_key in ~/.mynah/config.toml (or run\n"
    "`mynah rotate-key`) and restart the service."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mynah._engine_serve")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    # Deprecated (TASK-256): the supervisor passes the key in $MYNAH_API_KEY,
    # because argv is world-readable. Still honoured for older supervisors and
    # hand runs; see mynah.engine_key.
    parser.add_argument("--api-key", dest="api_key", default="")
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-0.6B")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--rate-limit", dest="rate_limit", type=int, default=60)
    parser.add_argument("--max-queue-depth", dest="max_queue_depth", type=int, default=10)
    parser.add_argument("--job-ttl", dest="job_ttl", type=int, default=3600)
    args = parser.parse_args(argv)

    # OUR OWN check, first and unconditional. Upstream's `_validate_config` says
    # the same thing, but it is private (a leading underscore is a promise to
    # nobody) AND we never called it: main() builds a ServerConfig and hands it
    # straight to uvicorn.run, bypassing upstream's run_server entirely. Check
    # here, before the heavy MLX imports, so the failure is instant and loud.
    # Stored trimmed, like _fire_serve and diarize_serve (TASK-192). The
    # supervisor already passes config.load()'s trimmed key; this covers a
    # hand-run engine, whose key never went through config.load().
    api_key = engine_key.resolve(args.api_key)
    if not api_key:
        raise SystemExit(f"mynah._engine_serve: {_NO_KEY_ERROR}")

    from mlx_qwen3_asr.server import ServerConfig
    import uvicorn

    config = ServerConfig(
        host=args.host,
        port=args.port,
        api_keys=[api_key],
        model=args.model,
        dtype=args.dtype,
        rate_limit=args.rate_limit,
        max_queue_depth=args.max_queue_depth,
        job_ttl_sec=args.job_ttl,
    )
    # Belt and braces: also run upstream's own validator when it is importable
    # (it additionally range-checks rate-limit / queue-depth / port). Guarded
    # because it is a private symbol that may be renamed or removed upstream —
    # the real guarantee is the explicit check above, not this.
    try:
        from mlx_qwen3_asr.server import _validate_config
    except ImportError:
        pass
    else:
        _validate_config(config)

    threading.Thread(target=_watch_parent, daemon=True).start()
    app = _build_app(config)
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
