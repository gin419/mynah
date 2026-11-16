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
    # The repo id the running child was started on (TASK-210): Accurate's
    # current weights, or the earlier fp16 build an older Mynah downloaded.
    # The app reads it to tell an engine still holding the earlier build
    # after the upgrade landed (it switches only at its next start). Empty
    # until the child starts. Additive: older apps ignore it.
    model_repo: str = ""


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
class StandbyState:
    """Zero engines BY CHOICE: the config is fine and enables nothing.

    Deliberately a record of its own rather than a `ConfigErrorState` with a new
    `kind` (DECISIONS §19). Both describe a supervisor carrying no engines, but
    they are opposite kinds of news — one is a fault to fix, the other is a
    setting the user chose — and filing "I switched everything off" under a key
    literally named `config_error` would make every reader (the app, doctor,
    status, the diagnostics bundle) report a deliberate opt-out as a breakage.
    `message` is a full sentence, safe to show a user verbatim; `reason` is the
    machine-readable discriminator to branch on.

    NOT written for the runtime channel. `mynah models unload` / the app's stop
    button go through run/control.json, and those roles stay in `instances`
    below with status "stopped" — zero *running* engines, but not zero
    *configured* ones, so this field stays null and the app keeps the per-role
    rows it already knows how to render.
    """
    reason: str = ""        # discriminator; today only "no_enabled_instances"
    path: str = ""          # the config file that enables nothing
    message: str = ""       # human-readable, safe to show a user as-is
    since: float = 0.0      # epoch seconds when this state was entered


NO_ENABLED_INSTANCES = "no_enabled_instances"


def standby_for_config(path: str, since: float = 0.0) -> StandbyState:
    """The canonical record for "this config enables nothing".

    One sentence, one place: the supervisor writes it into supervisor.json, and
    `mynah status` / `mynah doctor` fall back to building it themselves when no
    supervisor is running to ask. Three surfaces telling the same user three
    slightly different stories about the same setting is how a plain fact starts
    to sound like a fault.
    """
    return StandbyState(
        reason=NO_ENABLED_INSTANCES,
        path=path,
        since=since,
        # Says what the CONFIG says, and nothing about whether a supervisor is
        # up: `mynah status` prints this with the service stopped too, and a
        # sentence claiming "the service is running" would be a plain lie there.
        # Each surface adds the liveness context it actually knows.
        message=(f"no instance in {path} is enabled, so there are no engines to run. "
                 f"That is a setting, not a fault — re-enable one "
                 f"(`mynah instance enable <role>`, or in the app) and the service "
                 f"starts it within ~5s, no restart needed."),
    )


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
    # None unless the config loads fine and enables nothing. Mutually exclusive
    # with `config_error.degraded` by construction: a config we could not read
    # says nothing about what the user wanted, so it can never be called a
    # choice.
    standby: StandbyState | None = None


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
    # Tolerant per instance too: a newer supervisor's extra keys (model_repo
    # was one, TASK-210) must not break an older `mynah status`.
    insts = [r for r in (_read_record(i, InstanceState) for i in data.get("instances", []))
             if r is not None]
    return SupervisorState(
        pid=data.get("pid", 0),
        started_at=data.get("started_at", 0.0),
        instances=insts,
        config_error=_read_record(data.get("config_error"), ConfigErrorState),
        standby=_read_record(data.get("standby"), StandbyState),
    )


def _read_record(raw, cls):
    """Tolerant parse: an older or newer writer must never break `mynah status`.

    Unknown keys are dropped rather than raising.
    """
    if not isinstance(raw, dict):
        return None
    known = cls.__dataclass_fields__
    return cls(**{k: v for k, v in raw.items() if k in known})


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
