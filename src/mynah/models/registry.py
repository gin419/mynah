"""Declarative registry of known models.

Instances in config.toml reference a model by its registry `id`. The registry
maps that id to a HuggingFace repo, role, size, and quantization. Keeping this
declarative makes it easy to add engines/quant variants without touching code.
"""
from __future__ import annotations

from dataclasses import dataclass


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

    @property
    def approx_gb(self) -> float:
        return self.approx_bytes / 1_000_000_000


GB = 1_000_000_000

APACHE2 = "Apache-2.0"
APACHE2_URL = "https://www.apache.org/licenses/LICENSE-2.0"
CCBY4 = "CC-BY-4.0"
CCBY4_URL = "https://creativecommons.org/licenses/by/4.0/"
QWEN_CREDIT = "Qwen · Alibaba"

REGISTRY: list[ModelSpec] = [
    ModelSpec(
        id="qwen3-asr-0.6b",
        engine="qwen3-mlx",
        hf_repo="Qwen/Qwen3-ASR-0.6B",
        role="dictation",
        approx_bytes=int(1.9 * GB),
        quant="fp16",
        notes="Fast, low-latency dictation (RTF ~0.08).",
        license=APACHE2, license_url=APACHE2_URL, attribution=QWEN_CREDIT,
    ),
    ModelSpec(
        id="qwen3-asr-1.7b",
        engine="qwen3-mlx",
        hf_repo="Qwen/Qwen3-ASR-1.7B",
        role="meeting",
        approx_bytes=int(4.7 * GB),
        quant="fp16",
        notes="Accurate meetings / mixed CN-EN (RTF ~0.27).",
        license=APACHE2, license_url=APACHE2_URL, attribution=QWEN_CREDIT,
    ),
    ModelSpec(
        id="qwen3-asr-1.7b-4bit",
        engine="qwen3-mlx",
        hf_repo="mlx-community/Qwen3-ASR-1.7B-4bit",
        role="meeting",
        approx_bytes=int(1.5 * GB),
        quant="4bit",
        notes="Optional 4-bit 1.7B for smaller machines / lower RAM.",
        license=APACHE2, license_url=APACHE2_URL,
        attribution=f"{QWEN_CREDIT} · 4-bit quant by mlx-community",
    ),
    ModelSpec(
        id="qwen3-aligner",
        engine="qwen3-mlx",
        hf_repo="Qwen/Qwen3-ForcedAligner-0.6B",
        role="aligner",
        # Mirror tarball is ~1.57 GB; approx_bytes MUST be ≥ the real download so
        # the app's on-disk progress poll can't read 100% before the stream ends
        # (the 07-19 wizard false-100% bug). Estimated slightly high for margin.
        approx_bytes=int(1.7 * GB),
        quant="fp16",
        notes="Forced aligner — only needed for word timestamps / SRT/VTT.",
        license=APACHE2, license_url=APACHE2_URL, attribution=QWEN_CREDIT,
    ),
    ModelSpec(
        id="qwen3.5-4b",
        engine="mlxlm",
        hf_repo="lmstudio-community/Qwen3.5-4B-MLX-4bit",
        role="enhance",
        # Mirror tarball is ~2.68 GB (4-bit weights barely compress). The old
        # 2.4 GB estimate was BELOW the real download, so the app's byte-poll hit
        # 100% ~280 MB early, then backslid when a mid-stream failure wiped the
        # cache — the exact 07-19 first-run wizard symptom. Keep approx ≥ reality.
        approx_bytes=int(2.8 * GB),
        quant="4bit",
        notes="Enhance LLM — polishes transcripts (de-filler / bullets / tone) "
              "via a supervised mlx_lm.server, replacing the LM Studio dependency.",
        license=APACHE2, license_url=APACHE2_URL,
        attribution=f"{QWEN_CREDIT} · 4-bit quant by lmstudio-community",
    ),
    ModelSpec(
        id="pyannote-diarization",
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
    return [m for m in REGISTRY if m.role == role]
