"""Runtime per-instance enable/disable, decoupled from the supervisor process.

`run/control.json` holds the set of instance roles the user has *unloaded*
(`{"disabled": ["meeting"]}`). The running supervisor reconciles against it on
every monitor tick — stopping a role that was just unloaded to reclaim its RAM,
or booting one that was re-loaded — without restarting the whole service.

The app writes this file directly (it already reads run/supervisor.json), and
`mynah models load/unload <role>` writes it too. Missing/garbled file = nothing
disabled (fail safe: everything runs).
"""
from __future__ import annotations

import json

from .. import paths


def _file():
    return paths.run_dir() / "control.json"


def read_disabled() -> set[str]:
    p = _file()
    if not p.exists():
        return set()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return {str(r) for r in data.get("disabled", [])}
    except (json.JSONDecodeError, OSError, TypeError, AttributeError):
        return set()


def consume_retry() -> set[str]:
    """Pop the app's one-shot "retry" request: roles to recover NOW.

    The app writes {"retry": ["enhance"]} (merged into the existing file) to ask
    the supervisor to clear a role's crash-loop breaker and boot it again. The
    supervisor consumes it on its monitor tick: the key is removed here —
    preserving every other key (e.g. "disabled") — so a request fires exactly
    once. Missing/garbled file = nothing to retry (fail safe).
    """
    p = _file()
    if not p.exists():
        return set()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        roles = {str(r) for r in data.pop("retry", [])}
    except (json.JSONDecodeError, OSError, TypeError, AttributeError):
        return set()
    if not roles:
        return set()
    try:
        # 0644 keeps the previous (umask-derived) mode: the app writes this same
        # file, and it holds no secrets. Shared helper => one atomic-write impl.
        paths.atomic_write_text(p, json.dumps(data, indent=2), mode=0o644)
    except OSError:
        pass  # worst case the request fires again next tick (recovery is idempotent)
    return roles


def set_disabled(role: str, disabled: bool) -> set[str]:
    # Merge into the existing file: a pending one-shot "retry" written by the
    # app must survive a concurrent load/unload landing before the next tick.
    p = _file()
    data: dict = {}
    if p.exists():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (json.JSONDecodeError, OSError):
            pass
    try:
        roles = {str(r) for r in data.get("disabled", [])}
    except TypeError:
        roles = set()
    if disabled:
        roles.add(role)
    else:
        roles.discard(role)
    data["disabled"] = sorted(roles)
    paths.ensure_dirs()
    paths.atomic_write_text(p, json.dumps(data, indent=2), mode=0o644)
    return roles
