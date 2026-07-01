"""Preflight checks. Each returns (level, message): level in PASS/WARN/FAIL."""
from __future__ import annotations

import platform
import shutil
import socket
import sys
from dataclasses import dataclass

from . import config as config_mod
from . import paths
from .models import registry, status as model_status, free_disk_bytes

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class Check:
    level: str
    name: str
    detail: str


def _port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def run_checks() -> list[Check]:
    checks: list[Check] = []

    # 1. Apple Silicon
    if platform.machine() == "arm64":
        checks.append(Check(PASS, "Apple Silicon", platform.machine()))
    else:
        checks.append(Check(FAIL, "Apple Silicon", f"{platform.machine()} — MLX needs Metal/arm64"))

    # 2. Python version (must be <3.14 for MLX/pyannote wheels)
    v = sys.version_info
    if (v.major, v.minor) in ((3, 11), (3, 12), (3, 13)):
        checks.append(Check(PASS, "Python", f"{v.major}.{v.minor}.{v.micro}"))
    elif (v.major, v.minor) >= (3, 14):
        checks.append(Check(FAIL, "Python",
                            f"{v.major}.{v.minor} too new — reinstall with `uv tool install --python 3.12`"))
    else:
        checks.append(Check(WARN, "Python", f"{v.major}.{v.minor} — 3.12 recommended"))

    # 3. engine + deps importable
    for mod, label in (("mlx_qwen3_asr", "mlx-qwen3-asr"), ("mlx", "mlx"),
                       ("huggingface_hub", "huggingface_hub"), ("httpx", "httpx")):
        checks.append(_import_check(mod, label))

    # 4. ffmpeg
    ff = shutil.which("ffmpeg")
    checks.append(Check(PASS if ff else WARN, "ffmpeg",
                        ff or "not found — needed for mp3/m4a/mp4 (brew install ffmpeg)"))

    # config-dependent checks
    if not config_mod.exists():
        checks.append(Check(WARN, "config", "no config yet — run `mynah init`"))
        return checks

    cfg = config_mod.load()

    # 5. ports — PASS if free OR healthily served by our own instance
    from .backends import get_backend
    for inst in cfg.enabled_instances():
        base = cfg.base_url(inst)
        if get_backend(inst.engine).health(base, cfg.server.api_key, timeout=2.0):
            checks.append(Check(PASS, f"port {inst.port} ({inst.role})", "served by mynah (healthy)"))
        elif _port_free(inst.port):
            checks.append(Check(PASS, f"port {inst.port} ({inst.role})", "free"))
        else:
            checks.append(Check(WARN, f"port {inst.port} ({inst.role})",
                                "in use by another process (not mynah)"))

    # 6. models present
    hf = cfg.hf_home()
    missing_bytes = 0
    for inst in cfg.enabled_instances():
        spec = registry.get(inst.model)
        st = model_status(spec, hf)
        if st.present:
            checks.append(Check(PASS, f"model {spec.id}", f"{st.on_disk_bytes/1e9:.1f} GB cached"))
        else:
            missing_bytes += spec.approx_bytes
            checks.append(Check(WARN, f"model {spec.id}",
                                f"missing (~{spec.approx_gb:.1f} GB) — `mynah models download`"))

    # 7. cleanup endpoint
    if cfg.cleanup.backend != "none":
        from .cleanup import get_cleaner
        ok = get_cleaner(cfg.cleanup).available()
        checks.append(Check(PASS if ok else WARN, f"cleanup ({cfg.cleanup.backend})",
                            cfg.cleanup.endpoint + (" reachable" if ok else " NOT reachable (optional)")))

    # 8. diarization gate
    if cfg.diarization.enabled:
        from .models import resolve_token
        tok = resolve_token(cfg.diarization.token or None)
        checks.append(Check(PASS if tok else WARN, "diarization token",
                            "token found" if tok else "no HF/pyannote token — accept gated model + set token"))

    # 9. disk
    free = free_disk_bytes(hf)
    if free >= missing_bytes:
        checks.append(Check(PASS, "disk", f"{free/1e9:.0f} GB free"))
    else:
        checks.append(Check(FAIL, "disk",
                            f"{free/1e9:.0f} GB free < ~{missing_bytes/1e9:.0f} GB needed for missing models"))

    return checks


def _import_check(mod: str, label: str) -> Check:
    import importlib.util
    spec = importlib.util.find_spec(mod)
    return Check(PASS if spec else FAIL, label, "importable" if spec else "NOT installed")


def summarize(checks: list[Check]) -> str:
    return FAIL if any(c.level == FAIL for c in checks) else (
        WARN if any(c.level == WARN for c in checks) else PASS)
