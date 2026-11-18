"""Declarative registry of known models.

Instances in config.toml reference a model by its registry `id`. The registry
maps that id to a HuggingFace repo, role, size, and quantization. Keeping this
declarative makes it easy to add engines/quant variants without touching code.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LegacyRepo:
    """Weights a model id used to download, still accepted when they are the
    only ones on disk (TASK-210): an install that updated its backend keeps
    working on them until the current weights arrive. Never downloaded."""
    hf_repo: str
    approx_bytes: int
    quant: str = "fp16"


@dataclass(frozen=True)
class ModelSpec:
    id: str  # stable local id, referenced from config.toml
    engine: str  # backend id, e.g. "qwen3-mlx"
    hf_repo: str  # HuggingFace repo passed to the engine / downloader
    role: str  # "dictation" | "meeting" | "aligner" | "diarize"
    approx_bytes: int
    quant: str = "fp16"
    gated: bool = False
    env_token: str | None = None  # env var the engine expects for a gated repo
    notes: str = ""
    # License metadata — surfaced to the app's first-run "Models & Licenses"
    # consent screen and the redistribution/mirror decision. All current models
    # are permissive (Apache-2.0 / CC-BY-4.0); see the license audit.
    license: str = ""       # e.g. "Apache-2.0", "CC-BY-4.0"
    license_url: str = ""   # canonical license text
    attribution: str = ""   # who to credit when redistributing
    # ADVANCED / OPTIONAL: an engine the user may opt into by downloading it.
    # Never part of "download everything" (`--all`), `--role` sweeps, or the
    # default set referenced by enabled instances on a fresh install.
    advanced: bool = False
    display_name: str = ""  # human label for the app UI (additive)
    # Weights Mynah converted itself (TASK-210). `source_repo` is the upstream
    # repo they were made from, the one licence notices and links name;
    # `modification` says what Mynah changed (Apache-2.0 §4(b)).
    source_repo: str = ""
    modification: str = ""
    # Only Mynah's mirror carries these weights: never fetched from Hugging
    # Face (the downloader refuses, and engines load them with the hub
    # offline), so nobody else's repo of the same name can ever stand in.
    mirror_only: bool = False
    # Key of the tarball in the mirror's manifest.json; defaults to `id`. A
    # model that changes weights takes a new key, so backends already shipped
    # keep finding the tarball they know under the old one.
    mirror_key: str = ""
    legacy_repos: tuple[LegacyRepo, ...] = ()

    @property
    def approx_gb(self) -> float:
        return self.approx_bytes / 1_000_000_000

    @property
    def manifest_key(self) -> str:
        return self.mirror_key or self.id

    @property
    def upstream_repo(self) -> str:
        return self.source_repo or self.hf_repo


GB = 1_000_000_000

APACHE2 = "Apache-2.0"
APACHE2_URL = "https://www.apache.org/licenses/LICENSE-2.0"
CCBY4 = "CC-BY-4.0"
CCBY4_URL = "https://creativecommons.org/licenses/by/4.0/"
QWEN_CREDIT = "Qwen · Alibaba"
FIRERED_CREDIT = "FireRedASR2 · Xiaohongshu FireRedTeam (ONNX int8 conversion by k2-fsa / sherpa-onnx)"
# Mynah's own 8-bit build of Qwen3-ASR-1.7B (TASK-210): built by
# scripts/quantize_asr.py from QWEN_17B_SOURCE at QWEN_17B_REVISION and served
# from the mirror only: Gin decided (2026-11-15) not to publish it on Hugging
# Face, so the name only names the cache dir and is never asked of the hub.
# When the mirror cannot serve it, downloads fall back to the fp16 legacy build.
QWEN_17B_SOURCE = "Qwen/Qwen3-ASR-1.7B"
QWEN_17B_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
QWEN_17B_8BIT_REPO = "mynah-ai/Qwen3-ASR-1.7B-8bit"
QWEN_17B_8BIT_MOD = ("Quantized by Mynah: every Linear and Embedding weight converted "
                     "to 8-bit (MLX affine quantization, group size 64); all other "
                     "tensors cast to float16; the tied lm_head is not stored (rebuilt "
                     "from the token embedding at load). Config, tokenizer and "
                     "processor files unchanged. Built from revision "
                     f"{QWEN_17B_REVISION[:7]} with scripts/quantize_asr.py.")
# Mynah's text-only repack of the Enhance model (TASK-214): built by
# scripts/repack_enhance.py from QWEN35_SOURCE at QWEN35_REVISION. The upstream
# checkpoint carries a vision tower (0.67 GB) that Enhance never uses: it only
# ever sends text, and the mlx-lm loader drops those tensors at load anyway.
# Served from the mirror only, like the 8-bit Accurate build; when the mirror
# cannot serve it, downloads fall back to the upstream checkpoint.
QWEN35_SOURCE = "lmstudio-community/Qwen3.5-4B-MLX-4bit"
QWEN35_REVISION = "c43ee1d65576a5d98de1e8405cac93c371a655c1"
QWEN35_TEXT_REPO = "mynah-ai/Qwen3.5-4B-MLX-4bit-text"
QWEN35_TEXT_MOD = ("Repacked by Mynah as text-only: the vision tower tensors "
                   "(vision_tower.*) and their configuration (vision_config and "
                   "the image/video processor files) were removed. Every "
                   "language-model tensor is copied byte for byte and the "
                   "tokenizer and chat template are unchanged, so text output "
                   "is the same. Built from revision "
                   f"{QWEN35_REVISION[:7]} with scripts/repack_enhance.py.")
FIRERED_MLX_CREDIT = ("FireRedASR2 · Xiaohongshu FireRedTeam (MLX conversion by mlx-community; "
                      "runtime mlx-audio, MIT)")

REGISTRY: list[ModelSpec] = [
    ModelSpec(
        id="qwen3-asr-0.6b",
        display_name="Qwen3-ASR 0.6B (fast)",
        engine="qwen3-mlx",
        hf_repo="Qwen/Qwen3-ASR-0.6B",
        role="dictation",
        approx_bytes=int(1.9 * GB),
        quant="fp16",
        notes="Fast, low-latency dictation (RTF ~0.08).",
        license=APACHE2, license_url=APACHE2_URL, attribution=QWEN_CREDIT,
    ),
    ModelSpec(
        id="fireredasr2-aed",
        display_name="FireRed ASR 2 (ONNX)",
        engine="fireredasr-sherpa",
        # Official k2-fsa sherpa-onnx conversion (same files as the
        # sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26 release asset).
        hf_repo="csukuangfj2/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26",
        role="dictation",
        # Measured 2026-10-18: HF repo = 1,236,616,153 bytes (encoder.int8.onnx
        # 817 MB + decoder.int8.onnx 417 MB + tokens + test wavs). int8 weights
        # barely compress, so a mirror tarball is about the same. Keep >= real.
        approx_bytes=int(1.3 * GB),
        quant="int8",
        advanced=True,
        notes="ADVANCED, optional: FireRedASR2-AED (Mandarin/English, strong on "
              "code-switching) via sherpa-onnx. Never the default; downloaded "
              "only on request. Quiet clips are level-normalised and an empty "
              "result falls back to Qwen3-ASR-0.6B.",
        license=APACHE2, license_url=APACHE2_URL, attribution=FIRERED_CREDIT,
    ),
    ModelSpec(
        id="fireredasr2-aed-mlx",
        display_name="FireRed ASR 2 (MLX)",
        engine="fireredasr-mlx",
        hf_repo="mlx-community/FireRedASR2-AED-mlx",
        role="dictation",
        # Measured 2026-10-18: model.safetensors = 4,565,783,672 bytes (float32,
        # 1.14 B params) + ~335 KB of tokenizer/cmvn/config. Keep >= real.
        approx_bytes=int(4.6 * GB),
        quant="fp32",
        advanced=True,
        notes="ADVANCED, optional: the same FireRedASR2-AED model as 'FireRed ASR 2 "
              "(ONNX)', run natively on Apple Silicon via MLX (mlx-audio, MIT). "
              "Much larger download (float32 weights). Never the default; "
              "downloaded only on request. Same level-normalisation, text tidy and "
              "Qwen3-ASR-0.6B empty-result fallback as the ONNX build.",
        # The mlx-community repo has no model card / license metadata of its own;
        # it is a mechanical conversion of FireRedTeam/FireRedASR2-AED (Apache-2.0).
        license=APACHE2, license_url=APACHE2_URL, attribution=FIRERED_MLX_CREDIT,
    ),
    ModelSpec(
        id="qwen3-asr-1.7b",
        display_name="Qwen3-ASR 1.7B (accurate)",
        engine="qwen3-mlx",
        hf_repo=QWEN_17B_8BIT_REPO,
        role="meeting",
        # Measured 2026-11-15: the 8-bit snapshot is 2,174,384,569 bytes (one
        # 2,169,903,339-byte model.safetensors + config/tokenizer/licence) and
        # its mirror tarball about the same (8-bit weights barely compress).
        # Keep >= real so the app's byte poll never reads 100% early.
        approx_bytes=int(2.2 * GB),
        quant="8bit",
        notes="Accurate meetings / mixed CN-EN. Mynah's 8-bit build: same text "
              "as fp16 on 129 public clips but one comma; ~2.2 GB to load "
              "instead of 9.4 GB peak.",
        license=APACHE2, license_url=APACHE2_URL,
        attribution=f"{QWEN_CREDIT} · 8-bit quant by Mynah",
        source_repo=QWEN_17B_SOURCE,
        modification=QWEN_17B_8BIT_MOD,
        mirror_only=True,
        mirror_key="qwen3-asr-1.7b-8bit",
        # The fp16 weights every install before TASK-210 downloaded (HF repo
        # 4,698,521,512 bytes). Still served by the mirror under the old key
        # for backends already shipped.
        legacy_repos=(LegacyRepo(QWEN_17B_SOURCE, int(4.7 * GB), "fp16"),),
    ),
    ModelSpec(
        id="qwen3-aligner",
        display_name="Qwen3 Forced Aligner",
        engine="qwen3-mlx",
        hf_repo="Qwen/Qwen3-ForcedAligner-0.6B",
        role="aligner",
        # Mirror tarball is ~1.57 GB; approx_bytes MUST be ≥ the real download so
        # the app's on-disk progress poll can't read 100% before the stream ends
        # (the 07-19 wizard false-100% bug). Estimated slightly high for margin.
        approx_bytes=int(1.7 * GB),
        quant="fp16",
        notes="Forced aligner — word timestamps. Required with the meeting "
              "instance: every recording asks for timestamps (TASK-182.09).",
        license=APACHE2, license_url=APACHE2_URL, attribution=QWEN_CREDIT,
    ),
    ModelSpec(
        id="qwen3.5-4b",
        display_name="Qwen3.5 4B (Enhance)",
        engine="mlxlm",
        hf_repo=QWEN35_TEXT_REPO,
        role="enhance",
        # Measured 2026-11-19: the text-only snapshot is 2,393,983,520 bytes
        # (one 2,367,238,920-byte model.safetensors + tokenizer/config/licence)
        # and its mirror tarball smaller still. Keep >= real so the app's byte
        # poll never reads 100% early (the 07-19 first-run wizard symptom, when
        # an estimate below the real download backslid on a mid-stream failure).
        approx_bytes=int(2.4 * GB),
        quant="4bit",
        notes="Enhance LLM — polishes transcripts (de-filler / bullets / tone) "
              "via a supervised mlx_lm.server, replacing the LM Studio dependency. "
              "Mynah's text-only repack: the unused vision tower is left out "
              "(3.06 GB -> 2.39 GB on disk), text output unchanged.",
        license=APACHE2, license_url=APACHE2_URL,
        attribution=(f"{QWEN_CREDIT} · 4-bit quant by lmstudio-community · "
                     "text-only repack by Mynah"),
        source_repo=QWEN35_SOURCE,
        modification=QWEN35_TEXT_MOD,
        mirror_only=True,
        mirror_key="qwen3.5-4b-text",
        # The full image-text checkpoint every install before TASK-214
        # downloaded (HF repo 3,061,139,393 bytes; its mirror tarball about
        # 2.68 GB). Still served by the mirror under the old key for backends
        # already shipped, and what a download falls back to.
        legacy_repos=(LegacyRepo(QWEN35_SOURCE, int(3.1 * GB), "4bit"),),
    ),
    ModelSpec(
        id="pyannote-diarization",
        display_name="pyannote Speaker Diarization",
        engine="pyannote",
        hf_repo="pyannote/speaker-diarization-community-1",
        role="diarize",
        # The community-1 repo is tiny (~34 MB on disk — segmentation +
        # embedding weights, not a full LLM). This MUST be accurate: `status()`
        # treats a model present only above 0.5×approx_bytes, so an inflated
        # estimate (the old 0.5 GB) marked a fully-downloaded model as "missing"
        # forever and the UI would re-download in a loop.
        approx_bytes=int(0.035 * GB),
        quant="fp16",
        gated=True,
        env_token="PYANNOTE_AUTH_TOKEN",
        notes="GATED: accept terms at hf.co/pyannote/speaker-diarization-community-1. "
              "License is CC-BY-4.0 — the HF gate is a soft lead-gen form, not a "
              "license wall; redistribution is permitted with attribution.",
        license=CCBY4, license_url=CCBY4_URL, attribution="pyannote · pyannoteAI",
    ),
]

_BY_ID = {m.id: m for m in REGISTRY}


def get(model_id: str) -> ModelSpec:
    try:
        return _BY_ID[model_id]
    except KeyError:
        raise KeyError(
            f"Unknown model id '{model_id}'. Known: {', '.join(_BY_ID)}"
        ) from None


def all_models() -> list[ModelSpec]:
    return list(REGISTRY)


def by_role(role: str) -> list[ModelSpec]:
    """Models for a role, EXCLUDING advanced/optional ones (those are only ever
    downloaded when named explicitly)."""
    return [m for m in REGISTRY if m.role == role and not m.advanced]


def is_selectable(spec: ModelSpec) -> bool:
    """Can this model be chosen as the dictation engine (`mynah models use`)?"""
    return spec.role in ("dictation", "meeting")


DEFAULT_DICTATION_MODEL = "qwen3-asr-0.6b"

ALIGNER_MODEL = "qwen3-aligner"

# Models an enabled role needs besides the one its instance runs (TASK-182.09,
# SPEC 7 Q3): recordings are served by the meeting engine and every one asks
# for timestamps, so the aligner comes with Accurate. Its weights (Apache-2.0)
# arrive from the mirror like any model; they are never put in the .pkg, and
# neither is the GPL-3.0 [aligner] extra (DECISIONS §14).
#
# A companion is NEEDED, not `required`: in `models list --json`, `required`
# keeps meaning "an enabled engine runs this model", the set every shipped app
# gates the service start on (including the restart after an in-place backend
# update). A companion counted there would leave an Accurate user's updated
# backend never restarted, for a model only recordings use. The app learns
# about companions from `needed_by` / `companion_of` instead.
COMPANIONS: dict[str, tuple[str, ...]] = {"meeting": (ALIGNER_MODEL,)}


def companion_of(model_id: str) -> str | None:
    """The role whose engine needs ``model_id`` besides its own model, or None.
    Static: says what comes with a role before that role is enabled."""
    for role, ids in COMPANIONS.items():
        if model_id in ids:
            return role
    return None


def needed_models(instances) -> dict[str, str]:
    """Model id -> role of the enabled instance that needs it, for ``instances``
    (pass ``cfg.enabled_instances()``). Each instance's own model comes first,
    then the companions of its role. The one rule behind `needed_by` in
    `models list --json`, the default `models download` set, the `models remove`
    guard and doctor's disk sizing, so they cannot disagree. `required` is the
    subset an instance runs itself (see COMPANIONS)."""
    out: dict[str, str] = {}
    for inst in instances:
        out.setdefault(inst.model, inst.role)
    for inst in instances:
        for model_id in COMPANIONS.get(inst.role, ()):
            out.setdefault(model_id, inst.role)
    return out
