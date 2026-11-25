"""How an engine child gets the API key: its environment, never its argv (TASK-256).

Until backend 0.4.2 the supervisor started every ASR engine with
`--api-key <key>` on its command line. A command line is the least private
place a process has: `ps -axww -o args` prints it, and so do sysdiagnose
bundles, crash reports, monitoring tools and MDM inventories — so the key that
~/.mynah/config.toml guards with mode 0600 ended up in all of them.

The supervisor now puts the key in the child's environment as `MYNAH_API_KEY`
and no longer passes `--api-key`. macOS hands a process's environment only to
its own user (and root): /bin/ps is setuid root and prints EVERY account's
argv, but `ps -E` shows the environment of the caller's own processes only,
and sysctl KERN_PROCARGS2 refuses other accounts outright (checked on
Sheffield, macOS 27, 2026-11-25). Diagnostic process listings print argv, not
the environment. That same-user read is what lets `mynah config repair`
recover the running key from the engine children
(config_repair.key_from_supervisor).

`--api-key` stays accepted by every engine for a release or two (an older
supervisor still running across an update, a hand-run engine); when both are
given, the explicit flag wins. TASK-257 (the Enhance LLM server) is meant to
take its key the same way: `resolve()` in the child, `child_env()` in the
backend that spawns it.
"""
from __future__ import annotations

import os
from typing import Mapping

ENV_VAR = "MYNAH_API_KEY"


def child_env(base: Mapping[str, str], key: str) -> dict[str, str]:
    """`base` plus the key, set last so no inherited value can override it."""
    env = dict(base)
    env[ENV_VAR] = key
    return env


def resolve(flag_value: str | None, environ: Mapping[str, str] | None = None) -> str:
    """The key an engine serves with, trimmed; "" when it was given none.

    `--api-key` (deprecated, still honoured) wins when it is non-blank;
    otherwise $MYNAH_API_KEY. Trimmed like every engine always trimmed its key
    (TASK-192): the bearer check compares a trimmed token. A blank result is
    the caller's to refuse — every engine dies loudly rather than start with an
    empty key set (the 2026-08-18 outage).
    """
    flag = (flag_value or "").strip()
    if flag:
        return flag
    env = os.environ if environ is None else environ
    return (env.get(ENV_VAR) or "").strip()
