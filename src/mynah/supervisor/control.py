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


def set_disabled(role: str, disabled: bool) -> set[str]:
    roles = read_disabled()
    if disabled:
        roles.add(role)
    else:
        roles.discard(role)
    paths.ensure_dirs()
    p = _file()
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"disabled": sorted(roles)}, indent=2), encoding="utf-8")
    tmp.replace(p)
    return roles
