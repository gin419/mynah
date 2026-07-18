"""Machine-readable snapshots for the Mynah.app frontend.

The GUI drives distribution flows (first-run download, Doctor/Repair, version
handshake, diagnostics) by shelling out to `mynah … --json`. Parsing the human
tables was brittle; these builders return plain dicts the CLI dumps with
`json.dumps`, so the Swift side decodes a stable contract instead.

`BACKEND_API` is that contract's version — bump it on any breaking change to the
JSON shapes below, and the app compares it against the version it was built for
(D2, the version-compatibility handshake).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import DISPLAY_NAME, PROJECT, __version__, paths

# Contract version for the app<->backend JSON handshake. Bump on breaking changes
# to any --json shape here (or to `mynah version`). See D2.
BACKEND_API = 1
# Oldest app contract this backend still speaks (for a future app that is behind).
MIN_APP_API = 1


def version_info() -> dict[str, Any]:
    """`mynah version --json` — the handshake payload."""
    return {
        "name": DISPLAY_NAME,
        "project": PROJECT,
        "version": __version__,
        "backend_api": BACKEND_API,
        "min_app_api": MIN_APP_API,
        "home": str(paths.home()),
    }


def doctor_report() -> dict[str, Any]:
    """`mynah doctor --json` — every check plus the rolled-up verdict."""
    from . import doctor
    checks = doctor.run_checks()
    return {
        "checks": [{"level": c.level, "name": c.name, "detail": c.detail} for c in checks],
        "overall": doctor.summarize(checks),
    }


def models_report() -> dict[str, Any]:
    """`mynah models list --json` — registry × on-disk cache status + disk headroom."""
    from . import config as config_mod
    from .models import registry, status as model_status, free_disk_bytes

    cfg = config_mod.load() if config_mod.exists() else None
    hf = cfg.hf_home() if cfg else paths.default_hf_home()

    # Which registry ids are referenced by an enabled instance (i.e. needed to run).
    required: set[str] = set()
    if cfg:
        for inst in cfg.enabled_instances():
            required.add(inst.model)

    models = []
    for spec in registry.all_models():
        st = model_status(spec, hf)
        models.append({
            "id": spec.id,
            "role": spec.role,
            "engine": spec.engine,
            "hf_repo": spec.hf_repo,
            "quant": spec.quant,
            "approx_gb": round(spec.approx_gb, 2),
            "approx_bytes": spec.approx_bytes,
            "present": st.present,
            "on_disk_gb": round(st.on_disk_bytes / 1e9, 2),
            "on_disk_bytes": st.on_disk_bytes,   # byte-accurate → live download speed (app side)
            "gated": spec.gated,
            "required": spec.id in required,
            "license": spec.license,
            "license_url": spec.license_url,
            "attribution": spec.attribution,
        })
    # free_gb must never take down the whole report (the app's first-run wizard
    # dies with the greyed-out Download button if this JSON fails to parse).
    # The Swift contract expects a number, so degrade to home, then 0.0.
    try:
        free_gb = round(free_disk_bytes(hf) / 1e9, 1)
    except OSError:
        try:
            free_gb = round(free_disk_bytes(Path.home()) / 1e9, 1)
        except OSError:
            free_gb = 0.0
    return {
        "hf_home": str(hf),
        "free_gb": free_gb,
        "models": models,
    }
