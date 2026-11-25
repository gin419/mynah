"""Headless mlx_lm.server backend — serves the Enhance LLM (e.g. Qwen3.5-4B)
on Apple Silicon with no external app (LM Studio), so the whole stack ships as
one supervised service.

Unlike the ASR backends this serves an OpenAI-compatible /v1/chat/completions
LLM, not transcription — so `transcribe`/`supports` are inert; the supervisor
only calls `serve`/`health`, and the app's EnhanceService talks to it over HTTP.
Every caller sends the [server].api_key as a Bearer token (TASK-257).
"""
from __future__ import annotations

import os
import subprocess
import sys
import urllib.error
import urllib.request

from .. import engine_key, netutil
from .base import Health, ServeSpec, Transcript


class MlxLmBackend:
    id = "mlxlm"

    def serve(self, spec: ServeSpec, *, stdout, stderr) -> subprocess.Popen:
        # `mynah._llm_serve` wraps `python -m mlx_lm server` (subcommand form —
        # `-m mlx_lm.server` is deprecated in mlx-lm ≥0.31 and its banner
        # polluted last_error) with a parent-watch thread and a reaper-visible
        # command line — a bare mlx_lm child had neither, and its orphans held
        # the port through supervisor restarts (147-crash EADDRINUSE loop).
        # It loads the model from the HF cache and exposes /v1/chat/completions
        # + /v1/models. Model download is an explicit step (`mynah models
        # download` / the app), so pin the SERVING subprocess offline: it must
        # use the already-cached weights and never stall on a runtime download
        # (important behind slow proxies/VPNs).
        # spec.env carries the supervisor's pins (HF_HOME) so this child
        # resolves the same cache the model-presence gate checked. The key
        # goes in the environment, never argv (TASK-256): the launcher refuses
        # every request without it except /health (TASK-257).
        env = engine_key.child_env({**os.environ, "HF_HUB_OFFLINE": "1", **spec.env},
                                   spec.api_key)
        cmd = [
            sys.executable, "-m", "mynah._llm_serve",
            "--model", spec.model_repo,
            "--host", spec.host,
            "--port", str(spec.port),
            *spec.extra_args,
        ]
        return subprocess.Popen(cmd, stdout=stdout, stderr=stderr,
                                env=env, start_new_session=True)

    def health(self, base_url: str, api_key: str, *, timeout: float = 3.0) -> Health:
        try:
            # base_url already ends in /v1 (Config.base_url), so append only
            # "/models" — appending "/v1/models" hit /v1/v1/models → 404, which
            # made the supervisor kill this instance every ~15s in a restart loop.
            # netutil.urlopen: loopback targets bypass ALL proxy sources (env
            # vars + macOS system proxy — see netutil, incident 2026-08-09);
            # a non-loopback base_url keeps stock urlopen behavior.
            # The key since TASK-257: /models answers 401 without it, which
            # Health reads as auth drift, not as a dead engine.
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            req = urllib.request.Request(base_url.rstrip("/") + "/models", headers=headers)
            with netutil.urlopen(req, timeout=timeout) as resp:
                return Health(ok=resp.status == 200, status=resp.status)
        except urllib.error.HTTPError as exc:
            # urllib raises on any non-2xx, so the status only reaches us here.
            return Health(ok=False, status=exc.code)
        except Exception as exc:  # noqa: BLE001 — no answer at all
            return Health(ok=False, detail=f"{type(exc).__name__}: {exc}"[:200])

    def transcribe(self, *args, **kwargs) -> Transcript:  # not an ASR engine
        raise NotImplementedError("mlxlm is an LLM backend, not ASR")

    def supports(self, feature: str) -> bool:
        return False
