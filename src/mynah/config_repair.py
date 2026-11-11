"""`mynah config repair` — rebuild an unusable config.toml, keeping the key in use.

Why (TASK-204, 2026-11-11): the app's Health repair "Make a new settings file"
ran `mynah init`, and `config.init(force=False)` only RE-READS an existing file.
So a config.toml that exists but no longer parses was never rebuilt: nothing was
written, the card stayed, and no error showed. `init --force` would rebuild it,
but mints a NEW api key — and every client (Mynah itself, VoiceInk, MacWhisper)
would then need the new key pasted in. Gin's call: keep the old key.

What a repair does:

  1. If config.toml loads fine → touch nothing, say so (`action: "none"`).
  2. Otherwise find the key currently in use, most reliable source first:
       a. "supervisor" — the running supervisor's in-memory key. The supervisor
          deliberately exposes it nowhere (run/supervisor.json carries no key,
          run/control.json only flows app → supervisor). The one place it lives
          outside that process is the argv of each ASR engine child it spawned
          (`--api-key <key>`), which is exactly what the engines accept. The
          child pids come from OUR run/supervisor.json; each one must still be
          alive, a Mynah engine module, a child of that supervisor, and not
          stamped with another MYNAH_HOME. argv and environment are read
          in-process (sysctl KERN_PROCARGS2 on macOS, /proc on Linux) — nothing
          is printed, piped through `ps`, or logged.
       b. "broken_file" — a `[server] api_key = "..."` line that still reads
          cleanly in the broken file's text.
       c. "generated" — a fresh key; `key_kept` is then false, and the app must
          tell the user their clients need the new key.
     Every candidate passes the same rules as `config.load()` (TASK-189/192):
     trimmed of ASCII whitespace, non-empty, printable ASCII.
  3. Copy the broken file to `config.toml.broken-<UTC timestamp>` (0600; an
     existing aside file is never overwritten — a `-1`, `-2`, … suffix is added),
     then atomically replace config.toml with a fresh default config carrying
     that key. There is never a moment without a config.toml on disk.

The result is a plain dict for `--json`. It NEVER contains the key itself — only
whether it was kept and where it came from.
"""
from __future__ import annotations

import os
import re
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Callable

from . import config as config_mod, paths
from .keygen import new_api_key

# Engine modules that take `--api-key` on their command line (see backends/*).
# The enhance (mlx_lm) child takes no key and is skipped naturally.
_ENGINE_MODULES = ("mynah._engine_serve", "mynah.diarize_serve", "mynah._fire_serve")

SOURCE_SUPERVISOR = "supervisor"
SOURCE_BROKEN_FILE = "broken_file"
SOURCE_GENERATED = "generated"


# ----------------------------------------------------------------------------- key rules
def clean_key(raw: object) -> str | None:
    """The key as `config.load()` would accept it, or None.

    Same rules, same order: a string, trimmed of ASCII whitespace only (the HTTP
    side never strips anything wider), non-empty, printable ASCII.
    """
    if not isinstance(raw, str):
        return None
    key = raw.strip(config_mod._ASCII_WS)
    if not key or not (key.isascii() and key.isprintable()):
        return None
    return key


# ----------------------------------------------------------------------------- process args
# (argv, environment) of a process, exactly as it was started.
ProcArgs = tuple[list[str], dict[str, str]]


def _env_dict(items: list[bytes]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in items:
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    return env


def _darwin_args(pid: int) -> ProcArgs | None:
    """sysctl(KERN_PROCARGS2): argc, exec path, NUL padding, argv, environment."""
    import ctypes
    import ctypes.util
    import struct

    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    ctl_kern, kern_argmax, kern_procargs2 = 1, 8, 49
    argmax = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(argmax))
    mib = (ctypes.c_int * 2)(ctl_kern, kern_argmax)
    if libc.sysctl(mib, 2, ctypes.byref(argmax), ctypes.byref(size), None, 0) != 0:
        return None
    buf = ctypes.create_string_buffer(argmax.value)
    size = ctypes.c_size_t(argmax.value)
    mib3 = (ctypes.c_int * 3)(ctl_kern, kern_procargs2, pid)
    if libc.sysctl(mib3, 3, buf, ctypes.byref(size), None, 0) != 0:
        return None
    raw = buf.raw[: size.value]
    if len(raw) < 4:
        return None
    argc = struct.unpack_from("i", raw, 0)[0]
    rest = raw[4:]
    pos = rest.find(b"\0")
    if pos < 0:
        return None
    while pos < len(rest) and rest[pos] == 0:
        pos += 1
    parts = rest[pos:].split(b"\0")
    if argc <= 0 or len(parts) < argc:
        return None
    argv = [p.decode("utf-8", "replace") for p in parts[:argc]]
    env_items = []
    for item in parts[argc:]:
        if not item:
            break  # the environment ends at the first empty string
        env_items.append(item)
    return argv, _env_dict(env_items)


def _linux_args(pid: int) -> ProcArgs | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    try:
        env_raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        env_raw = b""
    argv = [p.decode("utf-8", "replace") for p in raw.rstrip(b"\0").split(b"\0")]
    return argv, _env_dict([e for e in env_raw.split(b"\0") if e])


def proc_args(pid: int) -> ProcArgs | None:
    """(argv, environment) of a same-user process, or None when unreadable.

    Read in-process and never via `ps`: ps joins argv with spaces (a key may
    contain one) and would put the key on a pipe for no reason.
    """
    try:
        if sys.platform == "darwin":
            return _darwin_args(pid)
        return _linux_args(pid)
    except Exception:  # noqa: BLE001 — best effort; None means "no evidence"
        return None


def proc_ppid(pid: int) -> int | None:
    """Parent pid of `pid` (None when unknown). `ps -o ppid=` prints no argv."""
    import subprocess
    try:
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=5)
        tok = out.stdout.strip()
        return int(tok) if tok.isdigit() else None
    except Exception:  # noqa: BLE001
        return None


def _argv_key(argv: list[str]) -> str | None:
    """The `--api-key` value of an engine command line (either spelling)."""
    for i, tok in enumerate(argv):
        if tok == "--api-key" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--api-key="):
            return tok.split("=", 1)[1]
    return None


def key_from_supervisor(*, args_of: Callable[[int], ProcArgs | None] = proc_args,
                        ppid_of: Callable[[int], int | None] = proc_ppid) -> str | None:
    """The key the running supervisor's engines were spawned with, or None.

    None when no supervisor is running, it runs no ASR engine (e.g. it booted
    degraded on this very broken file), or its engines disagree (then no single
    answer is trustworthy and the next source decides).
    """
    from .supervisor import state as sstate

    st = sstate.read()
    if not st or not sstate.pid_alive(st.pid):
        return None
    home = str(paths.home())
    stamp_var = paths.home_env_var()
    found: set[str] = set()
    for inst in st.instances:
        pid = inst.child_pid
        if not pid or not sstate.pid_alive(pid):
            continue
        got = args_of(pid)
        if not got:
            continue
        argv, env = got
        if not any(m in argv for m in _ENGINE_MODULES):
            continue  # pid reused by something else, or the keyless enhance child
        parent = ppid_of(pid)
        if parent is not None and parent != st.pid:
            continue  # not this supervisor's child
        if stamp_var in env and env[stamp_var] != home:
            continue  # another Mynah instance's engine (no stamp = older engine, still ours)
        key = clean_key(_argv_key(argv))
        if key:
            found.add(key)
    return found.pop() if len(found) == 1 else None


# ----------------------------------------------------------------------------- broken file
_HEADER_RE = re.compile(r"^\s*\[\s*([A-Za-z0-9_.\-\"' ]+?)\s*\]\s*(#.*)?$")
_KEY_LINE_RE = re.compile(r"^\s*api_key\s*=")


def key_from_text(text: str) -> str | None:
    """A cleanly readable `[server] api_key = ...` line in a broken file, or None.

    Each candidate line is parsed ON ITS OWN by tomllib, so escapes and trailing
    comments read exactly as `load()` would have read them; a damaged line
    (unterminated string, …) simply yields nothing. Two different readable keys
    under [server] is ambiguous and yields nothing too.
    """
    section = ""
    found: set[str] = set()
    for line in text.splitlines():
        if line.lstrip().startswith("[["):
            section = "[[array]]"
            continue
        m = _HEADER_RE.match(line)
        if m:
            section = m.group(1).strip().strip("\"'")
            continue
        if section != "server" or not _KEY_LINE_RE.match(line):
            continue
        try:
            value = tomllib.loads(line.strip()).get("api_key")
        except tomllib.TOMLDecodeError:
            continue
        key = clean_key(value)
        if key:
            found.add(key)
    return found.pop() if len(found) == 1 else None


# ----------------------------------------------------------------------------- aside file
def _utc_stamp(now: float | None = None) -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now if now is not None else time.time()))


def write_aside(cfg_path: Path, data: bytes, *, now: float | None = None) -> Path:
    """Write `data` to config.toml.broken-<UTC> without ever replacing a file.

    O_EXCL makes "never overwrite" a kernel guarantee rather than an exists()
    check that a second repair could race. 0600 from the first byte: the broken
    file may still hold the key.
    """
    base = f"{cfg_path.name}.broken-{_utc_stamp(now)}"
    for n in range(0, 1000):
        name = base if n == 0 else f"{base}-{n}"
        dest = cfg_path.with_name(name)
        try:
            fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            try:
                dest.unlink()
            except OSError:
                pass
            raise
        return dest
    raise OSError(f"could not find a free name for {base} next to {cfg_path}")


# ----------------------------------------------------------------------------- repair
def _redact(value: Any, secrets: set[str]) -> Any:
    """Belt and braces: no string in the result may contain a key."""
    if isinstance(value, str):
        for s in secrets:
            if s and s in value:
                value = value.replace(s, "<redacted>")
        return value
    if isinstance(value, dict):
        return {k: _redact(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, secrets) for v in value]
    return value


def repair(*, supervisor_key: Callable[[], str | None] = key_from_supervisor,
           now: float | None = None) -> dict[str, Any]:
    """Rebuild config.toml if it is unusable, keeping the key in use.

    Result (never contains the key):
      ok          bool   — False only when the repair itself failed (see error)
      action      str    — "none" (config was fine, nothing touched)
                           | "repaired" (broken file moved aside, new config written)
                           | "created" (there was no config.toml; a new one was written)
                           | "failed"
      config_path str
      moved_to    str|null — the aside file, for "repaired"
      key_kept    bool|null — true: clients keep working with no change;
                              false: a NEW key was minted (clients need it);
                              null: unknown because the repair failed
      source      str|null — "supervisor" | "broken_file" | "generated"; null for "none"/"failed"
      reason      str|null — why the old file was unusable
      error       str|null — what went wrong, for "failed"
    """
    p = paths.config_path()
    result: dict[str, Any] = {
        "ok": True, "action": "none", "config_path": str(p), "moved_to": None,
        "key_kept": True, "source": None, "reason": None, "error": None,
    }
    secrets: set[str] = set()
    try:
        existed = p.exists()
        broken: bytes | None = None
        if existed:
            try:
                config_mod.load()
                return result  # healthy: nothing to do
            except Exception as exc:  # noqa: BLE001 — TOMLDecodeError, ConfigError, odd shapes
                result["reason"] = f"{type(exc).__name__}: {exc}"
            broken = p.read_bytes()

        text_key = key_from_text(broken.decode("utf-8", "replace")) if broken is not None else None
        try:
            key = clean_key(supervisor_key())
        except Exception:  # noqa: BLE001 — a failed lookup is "no evidence", not a failed repair
            key = None
        source = SOURCE_SUPERVISOR if key else None
        if key is None and text_key:
            key, source = text_key, SOURCE_BROKEN_FILE
        if text_key:
            secrets.add(text_key)
        if key is None:
            key, source = new_api_key(), SOURCE_GENERATED
        secrets.add(key)

        text = config_mod.render_default(key)
        # Prove the new file reads back to the same key BEFORE it replaces anything.
        parsed = tomllib.loads(text).get("server", {}).get("api_key")
        if clean_key(parsed) != key:
            raise config_mod.ConfigError("the rebuilt config would not keep the key; nothing was written")

        paths.ensure_dirs()
        if broken is not None:
            result["moved_to"] = str(write_aside(p, broken, now=now))
        paths.atomic_write_text(p, text, mode=0o600)
        if config_mod.load().server.api_key != key:
            raise config_mod.ConfigError("the rebuilt config does not read back the same key")

        result.update(action="repaired" if existed else "created",
                      key_kept=source != SOURCE_GENERATED, source=source)
    except Exception as exc:  # noqa: BLE001 — the app needs a sentence, not a traceback
        result.update(ok=False, action="failed", key_kept=None, source=None,
                      error=f"{type(exc).__name__}: {exc}")
    return _redact(result, secrets)
