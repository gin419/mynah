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
"""
from __future__ import annotations

import os
import runpy
import sys
import threading
import time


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


def main() -> None:
    threading.Thread(target=_watch_parent, daemon=True).start()
    install_model_aliases(parse_aliases(os.environ.get(ALIASES_ENV)))
    # Re-enter mlx_lm's own CLI exactly as `python -m mlx_lm server <args>`
    # would — upstream stays untouched, only the process wrapper is ours.
    sys.argv = ["mlx_lm", "server", *sys.argv[1:]]
    runpy.run_module("mlx_lm", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
