"""Pure-numpy audio helpers for engines that are fragile on quiet input.

Why this exists (task-160, 2026-10-17): FireRedASR2-AED returned an EMPTY string
(no error) on a 44 s clip whose peak was 5.5 % of full scale; the same clip
amplified 16x (peak 0.9) transcribed in full. Quiet input is a trigger for a
silent failure, so engines that need it run their audio through
`normalise_level` first.

No engine-runtime imports here: this module must stay importable (and testable)
on any machine.
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000

TARGET_PEAK = 0.9        # where a quiet clip's loudest sample is brought to
MAX_GAIN = 32.0          # ~+30 dB; bounds how much noise a near-silent clip can gain
SILENCE_PEAK = 1e-3      # below this (about -60 dBFS) it is silence, not "quiet speech"


def peak_of(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.max(np.abs(samples)))


def normalise_level(
    samples: np.ndarray,
    *,
    target_peak: float = TARGET_PEAK,
    max_gain: float = MAX_GAIN,
    silence_peak: float = SILENCE_PEAK,
) -> tuple[np.ndarray, float]:
    """Peak-normalise a QUIET clip; return (float32 samples, gain applied).

    * Only ever amplifies: a clip already at/above `target_peak` is returned
      unchanged (gain 1.0). Loud audio is never attenuated here.
    * Pure silence (peak <= `silence_peak`, or empty, or non-finite) is NOT
      amplified: scaling an electrical noise floor to 0.9 only invites the
      engine to hallucinate text from hiss.
    * Gain is capped at `max_gain`, so a barely-audible clip is lifted as far
      as is sane rather than all the way.
    * Output is clipped to [-1, 1].
    """
    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0:
        return x, 1.0
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    peak = peak_of(x)
    if peak <= silence_peak or peak >= target_peak:
        return x, 1.0
    gain = min(target_peak / peak, max_gain)
    if gain <= 1.0:
        return x, 1.0
    return np.clip(x * gain, -1.0, 1.0).astype(np.float32), float(gain)


def split_for_engine(
    samples: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    max_seconds: float = 45.0,
    search_seconds: float = 6.0,
) -> list[np.ndarray]:
    """Cut long audio into pieces of at most `max_seconds`.

    FireRedASR2-AED accepts at most ~60 s per call, so a long dictation is
    split. Each cut lands in the quietest 100 ms window of the last
    `search_seconds` before the limit, so words are not sliced mid-syllable.
    Short audio comes back as a single piece.
    """
    n = int(samples.shape[0])
    limit = int(max_seconds * sr)
    if n <= limit:
        return [samples]
    win = max(1, sr // 10)
    back = int(search_seconds * sr)
    pieces: list[np.ndarray] = []
    start = 0
    while n - start > limit:
        lo = max(start + 1, start + limit - back)
        hi = start + limit
        seg = np.abs(samples[lo:hi])
        usable = seg.shape[0] - win
        if usable <= 0:
            cut = hi
        else:
            # moving mean of |x| over `win` samples via cumulative sum
            c = np.concatenate(([0.0], np.cumsum(seg, dtype=np.float64)))
            energy = c[win:] - c[:-win]
            cut = lo + int(np.argmin(energy)) + win // 2
        pieces.append(samples[start:cut])
        start = cut
    pieces.append(samples[start:])
    return [p for p in pieces if p.shape[0] > 0]


def join_texts(parts: list[str]) -> str:
    """Join per-chunk transcripts: no space between CJK, a space between Latin words."""
    out = ""
    for raw in parts:
        t = (raw or "").strip()
        if not t:
            continue
        if out and out[-1].isascii() and out[-1].isalnum() and t[0].isascii() and t[0].isalnum():
            out += " "
        out += t
    return out
