"""Verify external tools by RUNNING them, not by finding a file.

`shutil.which` answers "is there an executable file with this name on PATH" —
which is close to, but not, the question anyone actually has. It does catch a
missing file, a cleared exec bit and a dangling symlink (all fail `os.access`).
What it cannot see, because it never runs anything:

  * a wrong-architecture binary — `os.access` passes, exec dies with
    "Bad CPU type in executable" (x86-only formula on Apple Silicon),
  * a quarantined download Gatekeeper kills at exec,
  * a broken install that starts and immediately exits non-zero
    (missing dylib, half-finished upgrade),
  * a binary that hangs instead of answering.

Verified on this machine: an executable file that exits 1 is reported by
`shutil.which` as a perfectly good ffmpeg. So the probe here resolves the tool
AND runs it, and reports what actually happened. `path` is filled in even on failure — "found at X but it won't run"
is a completely different bug report from "not installed", and telling a user
who already has ffmpeg to `brew install ffmpeg` is the failure mode this
module exists to stop.

Design note: `path` is injectable so the tests can exercise every branch
(missing / non-zero exit / not executable / timeout) without depending on what
happens to be installed on the machine running them.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass

FFMPEG_HINT = "needed for mp3/m4a/mp4 (brew install ffmpeg)"


@dataclass
class ToolProbe:
    """One tool's verified state. `ok` means it ran and exited 0 — nothing less."""

    name: str
    ok: bool
    path: str | None
    version: str | None
    detail: str

    def as_dict(self) -> dict:
        return asdict(self)


def probe_tool(
    name: str,
    args: list[str] | None = None,
    *,
    path: str | None = None,
    timeout: float = 5.0,
    missing_hint: str = "",
) -> ToolProbe:
    """Resolve `name` on PATH (unless `path` is given) and execute it.

    Returns a ToolProbe; never raises. Every failure mode carries a detail
    string that names what was tried, so the app can show it verbatim.
    """
    args = args or ["-version"]
    resolved = path or shutil.which(name)
    if resolved is None:
        suffix = f" — {missing_hint}" if missing_hint else ""
        return ToolProbe(name, False, None, None, f"not found on PATH{suffix}")

    cmd = [resolved, *args]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return ToolProbe(
            name, False, resolved, None,
            f"found at {resolved} but `{name} {' '.join(args)}` timed out after {timeout:g}s",
        )
    except OSError as exc:
        # Exec itself failed: wrong arch, not executable, dangling symlink.
        reason = exc.strerror or str(exc)
        return ToolProbe(
            name, False, resolved, None,
            f"found at {resolved} but could not be executed: {reason}",
        )

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        last = tail[-1].strip() if tail else "no output"
        return ToolProbe(
            name, False, resolved, None,
            f"found at {resolved} but exited {proc.returncode}: {last}",
        )

    lines = (proc.stdout or proc.stderr or "").strip().splitlines()
    version = lines[0].strip() if lines else None
    # Keep the detail short enough for a health row: "ffmpeg version 8.1.2" is
    # the useful part, the copyright banner is not.
    short = " ".join(version.split()[:3]) if version else name
    return ToolProbe(name, True, resolved, version, f"{short} — {resolved}")


def probe_ffmpeg(timeout: float = 5.0, path: str | None = None) -> ToolProbe:
    """ffmpeg is an OPTIONAL dependency and is never bundled.

    Mynah deliberately uses whatever ffmpeg the user already has: bundling it
    would add ~80 MB and drag GPL-3 components into an otherwise
    Apache-2.0/CC-BY-4.0 distribution. Only non-WAV input needs it, so a
    missing ffmpeg is a WARN, never a FAIL.
    """
    return probe_tool("ffmpeg", ["-version"], path=path, timeout=timeout,
                      missing_hint=FFMPEG_HINT)
