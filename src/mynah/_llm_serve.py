"""Thin launcher for `mlx_lm server` with the supervisor's safety rails.

The Enhance LLM used to be spawned as a raw `python -m mlx_lm server` child.
That left it with neither of the guards every other engine child has, and both
gaps caused real first-run EADDRINUSE storms (see engine-enhance.log, 147
restarts on 2026-07-14):

  1. no parent-watch: when the supervisor died uncleanly the orphan kept the
     port forever, so every child of the next supervisor warmed up fully and
     then died at bind;
  2. invisible to the orphan reaper: the startup pgrep sweep matches
     ``mynah\\.(...)`` module names, which a bare mlx_lm command line never does.

Running the same server through this module fixes both: the process carries a
_watch_parent thread AND its command line starts with `mynah._llm_serve`, so
the reaper's pattern matches it like any other engine child.

It also teaches the server the model's other names (TASK-214). `mlx_lm server`
treats the "model" of a request as something to LOAD: a name other than the
one it was started with makes it drop its model and load that one (or fail,
with the hub offline). Clients send the name pinned in config.toml
`[cleanup].model`, written when the config was made, while the build the
engine runs changes under it: the text-only repack replaces the upstream
checkpoint once downloaded, and a fresh install whose mirror download fell
back runs the upstream one. So every name the registry knows for this model
(`MYNAH_LLM_MODEL_ALIASES`, set by the supervisor) is mapped to the model the
server was started with; a request by any of them is served by it, no reload.

Two locks of its own (TASK-257), because `mlx_lm server` has none:

  * a Bearer-key check in front of every route except `GET /health`, the same
    key the ASR engines check, taken from $MYNAH_API_KEY (never argv — see
    mynah.engine_key). Until backend 0.4.2 any local process under any account
    could use this model: generate text, keep the GPU busy, or make it load
    another model;
  * a request may name only the started model, one of its aliases or
    "default_model". Any other name (or a request-chosen adapter or draft
    model) is refused before `mlx_lm` drops its model to load the new one, so
    a request can never make the server read, load or fetch a model it was
    not started with.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import runpy
import sys
import threading
import time

from . import engine_key


def _watch_parent() -> None:
    """Exit if orphaned (supervisor died) so we don't hold the port as a zombie.

    When our parent supervisor dies, macOS reparents us to launchd (pid 1). If
    we kept running we'd block the relaunched supervisor from binding our port.
    """
    while True:
        time.sleep(3)
        if os.getppid() == 1:
            os._exit(0)


ALIASES_ENV = "MYNAH_LLM_MODEL_ALIASES"


def parse_aliases(value: str | None) -> list[str]:
    """Repo ids from the comma-separated env value, in order, no blanks or
    repeats. `default_model` is the server's own name for its model."""
    out: list[str] = []
    for name in (value or "").split(","):
        name = name.strip()
        if name and name != "default_model" and name not in out:
            out.append(name)
    return out


def install_model_aliases(aliases: list[str]) -> bool:
    """Make `mlx_lm server` serve requests that name any of `aliases` with the
    model it was started with. Uses the server's own name map (it already maps
    "default_model" to the --model argument); returns False, changing nothing,
    when this mlx-lm has no such map (requests then behave as upstream does)."""
    if not aliases:
        return False
    try:
        from mlx_lm import server
        provider = server.ModelProvider
        original = provider.__init__
    except Exception:  # noqa: BLE001 - never stop the engine over a nicety
        return False

    def __init__(self, cli_args, *args, **kwargs):
        original(self, cli_args, *args, **kwargs)
        model_map = getattr(self, "_model_map", None)
        started_with = getattr(cli_args, "model", None)
        if isinstance(model_map, dict) and started_with:
            for name in aliases:
                model_map.setdefault(name, started_with)

    provider.__init__ = __init__
    return True


class ModelNotServed(ValueError):
    """A request named a model (or adapter / draft model) this server was not
    started with. mlx_lm answers the request with 404 and this message."""


def install_model_guard() -> bool:
    """Refuse request-driven model loads (TASK-257 AC#4).

    `mlx_lm server` loads whatever a request names: a model, an adapter path,
    a draft model. Everything it may serve is already in its name map (the
    started model as "default_model", plus install_model_aliases), so a name
    the map does not resolve to the started model is refused here, before
    upstream's `_load` drops the current model. Install after the aliases.
    Returns False, changing nothing, when this mlx-lm lacks the hooks; the
    server was then started with no guard, as upstream behaves.
    """
    try:
        from mlx_lm import server
        provider = server.ModelProvider
        original = provider.load
    except Exception:  # noqa: BLE001
        return False

    def load(self, model_path, adapter_path=None, draft_model_path=None):
        model_map = getattr(self, "_model_map", None)
        started = model_map.get("default_model") if isinstance(model_map, dict) else None
        if started is not None:
            if model_map.get(model_path, model_path) != started:
                raise ModelNotServed(
                    f"model {model_path!r} is not served here; this server runs "
                    f"{started!r} and loads no other model")
            drafts = getattr(self, "_draft_model_map", {}) or {}
            if drafts.get(draft_model_path, draft_model_path) != drafts.get("default_model"):
                raise ModelNotServed(f"draft model {draft_model_path!r} is not served here")
            adapters = getattr(self, "_adapter_map", {}) or {}
            if adapter_path is not None and adapter_path != adapters.get("default_model"):
                raise ModelNotServed(f"adapter {adapter_path!r} is not served here")
        return original(self, model_path, adapter_path, draft_model_path)

    provider.load = load
    return True


HEALTH_PATH = "/health"  # upstream matches this path exactly, GET only


def token_matches(authorization: str | None, api_key: str) -> bool:
    """`Authorization: Bearer <key>`, compared trimmed like the ASR engines
    (TASK-192) with a case-insensitive scheme like `_engine_serve`. A blank
    key or token never matches."""
    value = (authorization or "").strip()
    scheme, sep, token = value.partition(" ")
    token = token.strip()
    if not (sep and scheme.lower() == "bearer" and token and api_key):
        return False
    return hmac.compare_digest(token.encode("latin-1", "replace"),
                               api_key.encode("latin-1", "replace"))


def _refuse(handler) -> None:
    """401 with the typed error the meeting engine sends (DECISIONS §26)."""
    body = json.dumps({"detail": "invalid api key",
                       "error": {"type": "unauthorized",
                                 "message": "invalid api key"}}).encode()
    # The body of a refused POST is never read; close rather than parse it as
    # the next request on a kept-alive connection.
    handler.close_connection = True
    handler.send_response(401)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("WWW-Authenticate", "Bearer")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(body)


def install_bearer_check(api_key: str) -> None:
    """Require the key on every request except `GET /health` (TASK-257 AC#1).

    Hooked into `parse_request`, which runs for every request line before any
    `do_<METHOD>` is looked up, so no route or method (OPTIONS, an unknown verb,
    a path upstream adds later) gets past it. Unlike the other hooks here this
    one never degrades silently: a missing hook raises, and the engine fails
    to start rather than serve without a key.
    """
    if not api_key:
        raise ValueError("refusing to install an empty key")
    from mlx_lm import server
    handler_cls = server.APIHandler
    original = handler_cls.parse_request

    def parse_request(self):
        if not original(self):
            return False  # upstream already sent its error
        if self.command == "GET" and self.path == HEALTH_PATH:
            return True
        if token_matches(self.headers.get("Authorization"), api_key):
            return True
        _refuse(self)
        return False

    handler_cls.parse_request = parse_request


_NO_KEY_ERROR = (
    "refusing to start without an API key ($MYNAH_API_KEY, or --api-key).\n"
    "The Enhance LLM server answers only requests that carry the key the ASR\n"
    "engines check (TASK-257); without one it would serve every local process.\n"
    "Fix [server].api_key in ~/.mynah/config.toml (or run `mynah rotate-key`)\n"
    "and restart the service."
)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    # Our one flag, taken out before mlx_lm parses the rest (it would reject
    # it). For hand runs only: the supervisor passes the key in the
    # environment, because argv is readable by every local account (TASK-256).
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument("--api-key", dest="api_key", default="")
    known, rest = own.parse_known_args(args)
    api_key = engine_key.resolve(known.api_key)
    if not api_key:
        raise SystemExit(f"mynah._llm_serve: {_NO_KEY_ERROR}")

    threading.Thread(target=_watch_parent, daemon=True).start()
    install_bearer_check(api_key)
    install_model_aliases(parse_aliases(os.environ.get(ALIASES_ENV)))
    install_model_guard()
    # Re-enter mlx_lm's own CLI exactly as `python -m mlx_lm server <args>`
    # would — upstream stays untouched, only the process wrapper is ours.
    sys.argv = ["mlx_lm", "server", *rest]
    runpy.run_module("mlx_lm", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
