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


def main() -> None:
    threading.Thread(target=_watch_parent, daemon=True).start()
    # Re-enter mlx_lm's own CLI exactly as `python -m mlx_lm server <args>`
    # would — upstream stays untouched, only the process wrapper is ours.
    sys.argv = ["mlx_lm", "server", *sys.argv[1:]]
    runpy.run_module("mlx_lm", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
