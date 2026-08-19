"""Shared on-disk state so `mynah status` can see what the supervisor is doing.

CROSS-REPO CONTRACT — run/supervisor.json is read by the macOS app.
Verified against `~/Repo/mynah-app/Sources` on 2026-08-20 (read-only):
`SupervisorState.load()` is a bare `JSONDecoder().decode(...)` wrapped in
`try?`, and its custom `init(from:)` pulls named keys out of a keyed container
without ever enumerating `allKeys`. Nothing in the app re-serializes this file
(the diagnostics bundle copies it byte-for-byte). Therefore:

  * ADDING a top-level or per-instance field is safe — the app ignores it. Proof
    from production: `child_pid` has never been in the Swift model.
  * REMOVING or RETYPING a field is NOT safe — every field except `started_at`
    is decoded non-optionally, so one missing key makes the WHOLE file fail to
    decode, `try?` yields nil, and the app reads that as "the supervisor never
    ran" everywhere at once.
  * A NEW VALUE for `status` decodes fine but is not safe *behaviorally* — see
    DECISIONS §17: the app treats anything other than "failed"/"stopped" as
    "still starting" and shows a spinner. Reasons belong in `last_error`.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

from .. import paths


@dataclass
class InstanceState:
    role: str
    port: int
    model: str
    child_pid: int | None = None
    status: str = "starting"  # starting|loading|ready|unhealthy|stopped|failed
    ready: bool = False
    restarts: int = 0
    last_error: str = ""


@dataclass
class ConfigErrorState:
    """Why ~/.mynah/config.toml is unusable right now.

    A supervisor that cannot read its config no longer dies (DECISIONS §18) — it
    comes up carrying zero engines and writes this record instead, so every
    surface can say WHY rather than showing an eternal "starting". `message` is
    the exception's own text, which for `ConfigError` is already a full
    actionable sentence naming the file and the remedy; print it verbatim.
    """
    path: str = ""          # the config file we failed on
    kind: str = ""          # exception class: ConfigError | TOMLDecodeError | FileNotFoundError | …
    message: str = ""       # human-readable, safe to show a user as-is
    since: float = 0.0      # epoch seconds when this fault was first recorded
    degraded: bool = False  # True = no usable config at all, so ZERO engines are running


@dataclass
class SupervisorState:
    pid: int = field(default_factory=os.getpid)
    started_at: float = 0.0
    instances: list[InstanceState] = field(default_factory=list)
    # None while the on-disk config loads. Set both in the bootstrap-degraded
    # case (no engines at all) and when a running supervisor's config file goes
    # bad underneath it (engines keep running on the last known-good copy) —
    # `degraded` is what tells those two apart.
    config_error: ConfigErrorState | None = None


def write(state: SupervisorState) -> None:
    paths.ensure_dirs()
    tmp = paths.state_file().with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_to_dict(state), indent=2), encoding="utf-8")
    tmp.replace(paths.state_file())


def read() -> SupervisorState | None:
    p = paths.state_file()
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    insts = [InstanceState(**i) for i in data.get("instances", [])]
    return SupervisorState(
        pid=data.get("pid", 0),
        started_at=data.get("started_at", 0.0),
        instances=insts,
        config_error=_read_config_error(data.get("config_error")),
    )


def _read_config_error(raw) -> ConfigErrorState | None:
    """Tolerant parse: an older or newer writer must never break `mynah status`.

    Unknown keys are dropped rather than raising (unlike `InstanceState(**i)`
    above, which predates this file being a cross-version contract).
    """
    if not isinstance(raw, dict):
        return None
    known = ConfigErrorState.__dataclass_fields__
    return ConfigErrorState(**{k: v for k, v in raw.items() if k in known})


def clear() -> None:
    p = paths.state_file()
    if p.exists():
        p.unlink()


def _to_dict(state: SupervisorState) -> dict:
    d = asdict(state)
    return d


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False  # no such process
    except PermissionError:
        return True  # exists but owned by another user
    except OSError:
        return False
