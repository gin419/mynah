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
    lmstudio_bin = str(Path.home() / ".lmstudio" / "bin")
    path_env = os.pathsep.join([venv_bin, _HOMEBREW_BIN, "/usr/bin", "/bin", lmstudio_bin])

    d = {
        "Label": label(),
        "ProgramArguments": [py, "-m", f"{PROJECT}.cli", "_supervise"],
        "WorkingDirectory": str(paths.home()),
        "EnvironmentVariables": {
            "PATH": path_env,
            "HF_HOME": str(paths.default_hf_home()),
            f"{PROJECT.upper()}_HOME": str(paths.home()),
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
    subprocess.run(
        ["launchctl", "bootstrap", f"gui/{os.getuid()}", str(p)],
        capture_output=True, text=True,
    )
    subprocess.run(["launchctl", "enable", _domain_target()], capture_output=True, text=True)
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


def bootout() -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", "bootout", _domain_target()],
                          capture_output=True, text=True)
