"""Render + (un)install the launchd LaunchAgent that runs the supervisor.

One plist -> one foreground supervisor (`mynah _supervise`) -> two engine
subprocesses. The plist hardcodes the interpreter Mynah is installed under
(sys.executable) so it always uses our pinned 3.12 venv, never system 3.14.
"""
from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

from .. import PROJECT, paths

_HOMEBREW_BIN = "/opt/homebrew/bin"

# The Mynah app's bundle id. Login Items (System Settings › General › Login
# Items › Allow in the Background) otherwise names the agent after its
# executable — "python3" — with the signing certificate's personal name as the
# developer (TASK-254). AssociatedBundleIdentifiers (macOS 13+) tells Background
# Task Management the agent belongs to the app, so it is listed under "Mynah"
# with the app icon. macOS only honours it when the app and the agent's program
# are signed by the same Team ID (both ship under the Mynah Developer ID).
APP_BUNDLE_ID = f"ai.{PROJECT}.app"


def label() -> str:
    return f"ai.{PROJECT}.supervisor"


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{label()}.plist"


def is_installed() -> bool:
    return plist_path().exists()


def _domain_target() -> str:
    return f"gui/{os.getuid()}/{label()}"


def render() -> bytes:
    py = sys.executable  # the venv python Mynah runs under (pinned 3.12)
    venv_bin = str(Path(py).parent)
    path_env = os.pathsep.join([venv_bin, _HOMEBREW_BIN, "/usr/bin", "/bin"])
    # HF_HOME must come from config first (cfg.hf_home()), matching what every
    # other flow (app downloads, `mynah models download`, doctor) resolves —
    # freezing the installing process's ambient env here made engines look for
    # weights in a different cache than the one downloads landed in.
    from .. import config as config_mod
    try:
        cfg = config_mod.load() if config_mod.exists() else None
    except Exception:  # noqa: BLE001 — a corrupt config.toml must not traceback
        # `mynah install-launchd` (the wizard's Start button). Degrade to the
        # default cache path, mirroring doctor's corrupt-config handling.
        cfg = None
    hf_home = cfg.hf_home() if cfg else paths.default_hf_home()

    d = {
        "Label": label(),
        "AssociatedBundleIdentifiers": [APP_BUNDLE_ID],
        "ProgramArguments": [py, "-m", f"{PROJECT}.cli", "_supervise"],
        "WorkingDirectory": str(paths.home()),
        "EnvironmentVariables": {
            "PATH": path_env,
            "HF_HOME": str(hf_home),
            f"{PROJECT.upper()}_HOME": str(paths.home()),
            # Engines must boot from the local cache, never the network: without
            # this, an upstream `main` moving past a side-loaded/cached revision
            # makes snapshot_download silently start a multi-GB re-download at
            # boot (mlxlm self-pins; the ASR/diarize engines don't). Downloads
            # still work — `mynah models download` and the app spawn their own
            # subprocesses, which don't inherit this plist env. Trade-off: a
            # genuinely missing model now fails boot with an offline error
            # instead of auto-downloading.
            "HF_HUB_OFFLINE": "1",
        },
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": str(paths.log_dir() / "supervisor.log"),
        "StandardErrorPath": str(paths.log_dir() / "supervisor.error.log"),
        "ProcessType": "Interactive",  # avoid QoS throttling -> lower latency
    }
    return plistlib.dumps(d)


def install() -> Path:
    paths.ensure_dirs()
    p = plist_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(render())
    # (re)load into launchd
    subprocess.run(["launchctl", "bootout", _domain_target()],
                   capture_output=True, text=True)  # ignore if not loaded
    # Must be the RETRIED bootstrap: right after that bootout a previously
    # RUNNING supervisor lingers in the domain while it drains its engines, and
    # a single bootstrap fails transiently (error 5) — leaving the plist on
    # disk but nothing loaded, so RunAtLoad never fires. See bootstrap().
    bootstrap()
    return p


def uninstall() -> None:
    subprocess.run(["launchctl", "bootout", _domain_target()], capture_output=True, text=True)
    p = plist_path()
    if p.exists():
        p.unlink()


def kickstart(restart: bool = True) -> subprocess.CompletedProcess:
    args = ["launchctl", "kickstart"]
    if restart:
        args.append("-k")
    args.append(_domain_target())
    return subprocess.run(args, capture_output=True, text=True)


def bootstrap() -> subprocess.CompletedProcess:
    """(Re-)load the installed plist into the gui domain and enable it.

    This is the recovery path after `bootout` (mynah down): `kickstart` can
    only poke a job that is still IN the domain, so `mynah up` must bootstrap
    first when the job was booted out. RunAtLoad then starts the supervisor.

    Retries for up to ~30s: right after a bootout the old job lingers in the
    domain while the supervisor gracefully stops its engines, and bootstrap
    fails transiently ("Bootstrap failed: 5: Input/output error") until the
    drain completes — `mynah restart` hits this window every time.
    """
    import time
    deadline = time.monotonic() + 30
    while True:
        res = subprocess.run(
            ["launchctl", "bootstrap", f"gui/{os.getuid()}", str(plist_path())],
            capture_output=True, text=True,
        )
        if res.returncode == 0 or time.monotonic() >= deadline:
            break
        time.sleep(1)
    subprocess.run(["launchctl", "enable", _domain_target()], capture_output=True, text=True)
    return res


def bootout() -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", "bootout", _domain_target()],
                          capture_output=True, text=True)
