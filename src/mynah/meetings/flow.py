"""One-shot transcription pipeline (used by `mynah transcribe`).

Two paths:
  * plain  -> POST the file to the running meeting/dictation HTTP instance.
  * diarize -> run the offline `mlx-qwen3-asr ... --diarize` CLI (HTTP can't do
               diarization), which needs the gated pyannote model + a token.
Optional final step: pipe the transcript through the cleanup LLM.
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ..backends import get_backend
from ..cleanup import get_cleaner
from ..config import Config
from ..models import registry, resolve_token


@dataclass
class TranscribeResult:
    text: str
    output_files: list[str]
    diarized: bool
    cleaned: bool


def transcribe_file(
    cfg: Config,
    audio: str,
    *,
    role: str = "meeting",
    context: str | None = None,
    diarize: bool = False,
    output_format: str = "txt",
    output_dir: str | None = None,
    clean: bool = False,
    summary: bool = False,
) -> TranscribeResult:
    audio_path = Path(audio).expanduser()
    if not audio_path.exists():
        raise FileNotFoundError(audio)

    if diarize:
        text, files = _diarize_cli(cfg, audio_path, role, context, output_format, output_dir)
        diarized = True
    else:
        text = _http_transcribe(cfg, audio_path, role, context, output_format)
        files = []
        diarized = False

    cleaned = False
    if clean or summary:
        cleaner = get_cleaner(cfg.cleanup)
        if not cleaner.available():
            raise RuntimeError(
                f"Cleanup backend '{cfg.cleanup.backend}' not reachable at "
                f"{cfg.cleanup.endpoint}. Start it, or set [cleanup].backend='none'."
            )
        text = cleaner.clean(text, mode="summary" if summary else "cleanup")
        cleaned = True

    return TranscribeResult(text=text, output_files=files, diarized=diarized, cleaned=cleaned)


def _http_transcribe(cfg: Config, audio: Path, role: str, context: str | None, fmt: str) -> str:
    inst = cfg.instance_by_role(role) or (cfg.enabled_instances() or [None])[0]
    if inst is None:
        raise RuntimeError("No enabled instance to transcribe with. Run `mynah up`.")
    backend = get_backend(inst.engine)
    base_url = cfg.base_url(inst)
    if not backend.health(base_url, cfg.server.api_key, timeout=3.0):
        raise RuntimeError(
            f"Instance '{role}' not healthy at {base_url}. Run `mynah up` / `mynah status`."
        )
    resp_fmt = "text" if fmt in ("txt", "text") else fmt
    t = backend.transcribe(base_url, cfg.server.api_key, str(audio),
                           context=context, response_format=resp_fmt)
    return t.text


def _diarize_cli(cfg: Config, audio: Path, role: str, context: str | None,
                 fmt: str, output_dir: str | None) -> tuple[str, list[str]]:
    """Shell out to the offline CLI with --diarize. Returns (text, written_files)."""
    import os

    inst = cfg.instance_by_role(role)
    model_id = inst.model if inst else "qwen3-asr-1.7b"
    from ..supervisor.instance import engine_model_repo
    repo, offline = engine_model_repo(registry.get(model_id), cfg.hf_home())

    out = Path(output_dir).expanduser() if output_dir else audio.parent
    out.mkdir(parents=True, exist_ok=True)

    cli_fmt = "txt" if fmt in ("txt", "text", "md") else fmt
    cmd = [
        # Thin wrapper around `python -m mlx_qwen3_asr` that puts pyannote on MPS
        # in the child process (TASK-176); args and outputs are unchanged.
        sys.executable, "-m", "mynah._diarize_cli", str(audio),
        "--model", repo,
        "--diarize",
        "-f", cli_fmt,
        "-o", str(out),
    ]
    if context:
        cmd += ["--context", context]

    env = dict(os.environ)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    token = resolve_token(cfg.diarization.token or None)
    if token:
        env.setdefault("PYANNOTE_AUTH_TOKEN", token)
        env.setdefault("HF_TOKEN", token)

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "Diarized transcription failed.\n"
            + (proc.stderr or proc.stdout or "")[-2000:]
        )

    # collect produced files matching the audio stem
    stem = audio.stem
    produced = sorted(str(p) for p in out.glob(f"{stem}.*") if p.suffix.lstrip(".") in
                      {"txt", "srt", "vtt", "json", "tsv"})
    text = ""
    txt_candidates = [p for p in produced if p.endswith(".txt")] or produced
    if txt_candidates:
        try:
            text = Path(txt_candidates[0]).read_text(encoding="utf-8")
        except OSError:
            text = proc.stdout
    else:
        text = proc.stdout
    return text, produced
