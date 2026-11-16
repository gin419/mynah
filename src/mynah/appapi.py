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

# Every machine-facing subcommand this backend understands — "cmd" or "cmd sub".
# Published in `mynah version --json` so the GUI can FEATURE-DETECT one command
# instead of parsing a version string or guessing from argparse's exit code (an
# unknown subcommand exits 2 with an empty stdout, which is indistinguishable
# from any other usage error).
#
# Backends that predate this key (≤ 0.2.4) simply omit it, so an app that reads
# `commands` as optional and treats absent/missing as "unsupported" degrades
# correctly on every backend that ships today.
#
# Deliberately NOT a BACKEND_API bump: nothing here changes an existing shape,
# and BACKEND_API is the coarse "this app/backend pairing is incompatible" gate.
# An app that raised its own contract number just to detect one optional command
# would tell every user still on 0.2.3 that their backend is too old — a false
# alarm about the whole install, for a feature they simply don't have yet.
#
# Hand-maintained on purpose (it is a contract, not a reflection), but
# test_appapi derives the same list from build_parser() and asserts equality, so
# it cannot silently drift from the CLI.
COMMANDS: tuple[str, ...] = (
    "clean",
    "config repair",
    "doctor",
    "down",
    "init",
    "install-launchd",
    "instance disable",
    "instance enable",
    "licenses thirdparty",
    "logs",
    "models download",
    "models fallback",
    "models list",
    "models notices",
    "models probe-hf",
    "models remove",
    "models status",
    "models tidy",
    "models use",
    "restart",
    "rotate-key",
    "status",
    "transcribe",
    "uninstall",
    "uninstall-launchd",
    "up",
    "version",
)


# Optional capabilities of the running engines that a subcommand list cannot
# show — today only "recordings": the meeting engine (diarize_serve) takes
# `mode=recording` on /v1/audio/transcriptions plus POST
# /v1/recordings/{request_id}/cancel (TASK-182.07). Same rules as COMMANDS: an
# absent key or a missing name means "unsupported" (an older backend would
# ignore `mode` and run a full diarized job, so the app must ask first), and
# adding a name is NOT a BACKEND_API bump.
FEATURES: tuple[str, ...] = (
    "recordings",
)


def version_info() -> dict[str, Any]:
    """`mynah version --json` — the handshake payload."""
    return {
        "name": DISPLAY_NAME,
        "project": PROJECT,
        "version": __version__,
        "backend_api": BACKEND_API,
        "min_app_api": MIN_APP_API,
        "home": str(paths.home()),
        "commands": list(COMMANDS),
        "features": list(FEATURES),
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
    from .models import registry, status as model_status, free_disk_bytes, download_running

    # A broken config must not take down the models report: the app's first-run
    # wizard greys out its Download button when this JSON fails to parse, and
    # "which models are on disk" does not actually depend on the config.
    try:
        cfg = config_mod.load() if config_mod.exists() else None
    except Exception:  # noqa: BLE001 — incl. ConfigError on an empty config.toml
        cfg = None
    hf = cfg.hf_home() if cfg else paths.default_hf_home()

    # `required`: the models enabled instances run. Every shipped app gates the
    # service start on these being present (also the restart after an in-place
    # backend update), so it must not grow beyond what an engine loads.
    # `needed_by`: that set plus each role's companions (the meeting instance's
    # timestamp aligner, TASK-182.09), with the role that needs them.
    enabled = cfg.enabled_instances() if cfg else []
    required = {inst.model for inst in enabled}
    needed = registry.needed_models(enabled)

    models = []
    from .cli import _runtime_missing
    for spec in registry.all_models():
        # An engine whose runtime is not shipped in this install must not be
        # offered: the user would download GBs of weights that can never run.
        if _runtime_missing(spec):
            continue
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
            # Additive (TASK-182.09): the role of the enabled instance that needs
            # this model (its own model, or a companion such as the aligner) or
            # null; `companion_of` = the role it comes with, enabled or not.
            # `mynah models download` with no argument fetches every needed one.
            "needed_by": needed.get(spec.id),
            "companion_of": registry.companion_of(spec.id),
            "license": spec.license,
            "license_url": spec.license_url,
            "attribution": spec.attribution,
            # Additive keys (no BACKEND_API bump): `advanced` = optional engine,
            # never downloaded by default; `selectable` = can be chosen as the
            # dictation engine via `mynah models use <id>`.
            "display_name": spec.display_name or spec.id,
            "advanced": spec.advanced,
            "selectable": registry.is_selectable(spec),
            # Additive (TASK-210). `source_repo`: the upstream repo the weights
            # come from, for licence lines and links (hf_repo may be a
            # Mynah-built, mirror-only repo with no Hugging Face page).
            # `upgrade_available`: present only through weights an older
            # Mynah downloaded; downloading the model fetches the current ones.
            # `legacy_on_disk_bytes`: what those older weights take on disk
            # (a half-downloaded earlier build's staging tarball included);
            # `legacy_approx_bytes`: the earlier build's full size, for a
            # progress bar while a download falls back to it (0: none).
            # `hf_download_repo`: what a HuggingFace download of this model
            # fetches (`models download --legacy-build` for a mirror-only
            # model: its earlier build), null when Hugging Face has nothing.
            # `partial_bytes`: beside `upgrade_available`, all an unfinished
            # download of the current weights holds (cache dir plus staging
            # tarball, which on_disk_bytes takes only the larger of): what
            # `models remove --partial` frees. 0 otherwise.
            "source_repo": spec.upstream_repo,
            "mirror_only": spec.mirror_only,
            "upgrade_available": st.legacy_repo is not None,
            "legacy_on_disk_bytes": st.legacy_on_disk_bytes,
            "partial_bytes": st.partial_bytes,
            "legacy_approx_bytes": sum(lg.approx_bytes for lg in spec.legacy_repos[:1]),
            "hf_download_repo": (spec.hf_repo if not spec.mirror_only
                                 else (spec.legacy_repos[0].hf_repo if spec.legacy_repos
                                       else None)),
            # Additive (TASK-210 review): some `mynah models download` of this
            # model is running right now (it holds the model's download lock),
            # possibly one a quit app left going; a second run would be
            # refused with exit status 75.
            "download_running": download_running(spec.id),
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
    active = registry.DEFAULT_DICTATION_MODEL
    tidy = False
    fallback = "qwen3-asr-0.6b"
    if cfg:
        inst = cfg.instance_by_role("dictation")
        if inst:
            active = inst.model
            tidy = inst.tidy_effective
            fallback = inst.fallback_effective
    return {
        # FireRed empty/error fallback target of the dictation instance (additive key).
        "dictation_fallback": fallback,
        # Effective "整理大小写与标点" setting of the dictation instance (additive key).
        "tidy_text": tidy,
        "hf_home": str(hf),
        "free_gb": free_gb,
        "models": models,
        "active_dictation_model": active,
    }
