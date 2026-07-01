"""Shared on-disk state so `mynah status` can see what the supervisor is doing."""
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
class SupervisorState:
    pid: int = field(default_factory=os.getpid)
    started_at: float = 0.0
    instances: list[InstanceState] = field(default_factory=list)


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
    )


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
