"""Prove a Mynah-built model works on THIS Mac before anything depends on it.

TASK-210 review (F1): the fp16 Accurate build used to be deleted as soon as the
8-bit build passed its sha256 and unpacked, before any engine had loaded it.
The backend then refuses to fetch fp16 again, so an 8-bit build that would not
load on some Mac (an MLX without its quantized kernels, a damaged file the
checksum could not see once unpacked) would leave Accurate with nothing to run.

So a freshly downloaded Mynah build is first loaded the way the meeting engine
loads it (float16, the hub offline, the fp16 decode fix and the silence guard
installed) in a FRESH subprocess, and made to transcribe a tiny bundled clip
(`mynah/data/smoke_test_en_5s.wav`: five seconds of a public-domain LibriVox
recording). It passes only when the child exits cleanly within `TIMEOUT_S` and
its text plausibly matches what the clip says. A crash, a hang, an exception, an
empty or unrelated text all fail. A subprocess, because a model that crashes MLX
must take down only the test, never the `models download` run that decides.

The caller records a pass in the cache dir (download.mark_proven); only a
proven build may replace the fp16 one (status / serving_repo / remove_legacy).

TASK-214 added a second kind of build: the text-only Enhance model, served by
mlx-lm (registry engine "mlxlm"). It has no audio to transcribe, so its test
loads it the way `mlx_lm server` does and has it repeat one fixed sentence,
decoded greedily with thinking off (`mynah._smoke_llm`). Everything around the
child (fresh process, timeout, what counts as a pass, the proof) is the same.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import signal
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path

# What the bundled clip says (LibriVox's own opening line).
CLIP_NAME = "smoke_test_en_5s.wav"
EXPECTED_TEXT = "This is a LibriVox recording. All LibriVox recordings are in the public domain."
# Similarity (difflib ratio over lower-case letters and digits) the child's
# text must reach. The 8-bit and fp16 1.7B builds both give the exact line
# (1.0); a model that loads but decodes garbage lands far below.
MIN_SIMILARITY = 0.6
# Loading 2.2 GB from a cold disk plus five seconds of audio takes well under
# a minute on an M-series Mac (about 2 s warm on an M4); a child still running
# after this is treated as hung.
TIMEOUT_S = 240.0
# The Enhance model's test: the sentence it is asked to repeat. It gives the
# sentence back exactly (1.0); the same threshold guards against a model that
# loads but writes something unrelated.
LLM_ENGINE = "mlxlm"
LLM_SENTENCE = "Mynah keeps your voice on this Mac."
# The child prints its result on one stdout line starting with this.
RESULT_PREFIX = "MYNAH_SMOKE_RESULT "


@dataclass
class SmokeResult:
    ok: bool
    detail: str          # one line for logs and the user
    text: str = ""       # what the model said
    similarity: float = 0.0
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def clip_path() -> Path | None:
    try:
        with resources.as_file(resources.files("mynah") / "data" / CLIP_NAME) as p:
            path = Path(p)
            return path if path.exists() else None
    except (FileNotFoundError, ModuleNotFoundError):
        return None


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def similarity(text: str, expected: str = EXPECTED_TEXT) -> float:
    a, b = _norm(text), _norm(expected)
    if not a:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _child_cmd(repo: str, clip: Path) -> list[str]:
    """The command run as the test child (tests swap it for a fake)."""
    return [sys.executable, "-m", "mynah._smoke_asr", "--model", repo, "--audio", str(clip),
            "--dtype", "float16"]


def _llm_child_cmd(repo: str) -> list[str]:
    """The Enhance model's test child (tests swap it for a fake)."""
    return [sys.executable, "-m", "mynah._smoke_llm", "--model", repo,
            "--sentence", LLM_SENTENCE]


def is_llm(spec) -> bool:
    """`spec` is served by mlx-lm (Enhance), not a speech engine."""
    return getattr(spec, "engine", "") == LLM_ENGINE


def describe(spec) -> str:
    """What the test asks of `spec`, for the line shown while it runs."""
    return "a short answer" if is_llm(spec) else "a short transcription"


def _child_env(hf_home: Path) -> dict[str, str]:
    env = {**os.environ, "HF_HOME": str(hf_home), "HF_HUB_OFFLINE": "1"}
    # The engine runs with the fp16 decode fix: so does the test, whatever the
    # caller's environment says.
    env.pop("MYNAH_FP16_DECODE", None)
    return env


def run(spec, hf_home: Path, *, timeout: float = TIMEOUT_S, log=None) -> SmokeResult:
    """Load `spec`'s current weights in a fresh process and transcribe the
    bundled clip (a speech model) or repeat the test sentence (the Enhance
    model). Never raises: every problem is a failed SmokeResult."""
    import time

    llm = is_llm(spec)
    expected = LLM_SENTENCE if llm else EXPECTED_TEXT
    subject = "the test sentence" if llm else "the test clip"
    if llm:
        cmd = _llm_child_cmd(spec.hf_repo)
    else:
        clip = clip_path()
        if clip is None:
            return SmokeResult(False, f"the test clip {CLIP_NAME} is missing from this install")
        cmd = _child_cmd(spec.hf_repo, clip)
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                stdin=subprocess.DEVNULL, env=_child_env(hf_home),
                                start_new_session=True)
    except OSError as exc:
        return SmokeResult(False, f"could not start the test: {exc}")
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(proc)
        out, err = proc.communicate()
        res = SmokeResult(False, f"timed out after {timeout:.0f} s",
                          seconds=time.monotonic() - t0)
        _log_tail(log, err)
        return res
    secs = time.monotonic() - t0
    out_s = out.decode("utf-8", "replace") if out else ""
    err_s = err.decode("utf-8", "replace") if err else ""
    line = next((ln for ln in reversed(out_s.splitlines()) if ln.startswith(RESULT_PREFIX)), "")
    payload: dict = {}
    if line:
        try:
            payload = json.loads(line[len(RESULT_PREFIX):])
        except json.JSONDecodeError:
            payload = {}
    if proc.returncode != 0:
        why = payload.get("error") or _last_line(err_s) or "no output"
        _log_tail(log, err_s)
        return SmokeResult(False, f"test process exited with status {proc.returncode}: {why}",
                           seconds=secs)
    if not isinstance(payload.get("text"), str):
        _log_tail(log, err_s)
        return SmokeResult(False, "test process gave no result", seconds=secs)
    text = payload["text"].strip()
    sim = similarity(text, expected)
    if not text:
        return SmokeResult(False, f"the model returned no text for {subject}",
                           text=text, seconds=secs)
    if sim < MIN_SIMILARITY:
        return SmokeResult(False, f"the model's text does not match {subject} "
                                  f"(similarity {sim:.2f}): {text[:120]!r}",
                           text=text, similarity=sim, seconds=secs)
    done = "repeated the test sentence" if llm else "transcribed the test clip"
    return SmokeResult(True, f"{done} in {secs:.1f} s (similarity {sim:.2f})",
                       text=text, similarity=sim, seconds=secs)


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:300] if lines else ""


def _log_tail(log, err) -> None:
    if not log or not err:
        return
    text = err.decode("utf-8", "replace") if isinstance(err, bytes) else err
    for ln in text.splitlines()[-15:]:
        log(f"smoke test stderr: {ln}")
