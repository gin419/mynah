#!/usr/bin/env python3
"""Public ASR benchmark for Mynah: fetch, bench, report (TASK-215 groundwork).

Research tool only. It never touches the running Mynah service, ~/.mynah, the
model registry or the mirror. Benchmark audio lives in a data dir OUTSIDE the
repo (e.g. ~/asr-bench/data); the repo only holds the manifest
(bench/asr-bench-v1.jsonl: ids, cut times, hashes, no audio and no text) and
the source list (bench/asr-bench-v1.sources.json: URLs, revisions, licences).
docs/asr-benchmark.md has the composition, licences and the rerun recipe.

1) Fetch (needs pyarrow for the two HF parquet sources):

    uv run --no-project --python 3.12 --with pyarrow \\
        python -I scripts/asr_eval.py fetch --data ~/asr-bench/data [--sources ascend ...]

   Downloads each source into its own fresh directory under <data>/dl/<source>/,
   converts to 16 kHz mono WAV under <data>/stage/<source>/, cuts exactly the
   manifest's utterances into <data>/audio/<subset>/, checks every reference
   (sha256) and WAV (sha256, warning only: a different ffmpeg may resample a
   few samples differently), writes <data>/index/<source>.jsonl and deletes the
   download and the staging copy. Nothing from a download is ever executed:
   archives are read member by member (no extractall), audio is decoded by
   ffmpeg or the stdlib wave module. Stops when the disk has < 8 GB free.
   `--select` rebuilds the manifest instead (deterministic hash sampling, see
   select_*); only needed for a new benchmark version.

2) Bench (any Python with mlx-qwen3-asr; the bundled one is what Mynah runs):

    /usr/local/mynah/python/bin/python3 -I scripts/asr_eval.py bench \\
        --data ~/asr-bench/data --out ~/asr-bench/results \\
        --model 1.7b-fp16=Qwen/Qwen3-ASR-1.7B --model 1.7b-q8=~/.cache/mynah-asr-quant/1.7b-q8

   Each model runs in its own fresh subprocess the way Mynah's dictation engine
   runs it: Session(dtype=float16), the repo's fp16_decode + silence_guard
   installed, context="", language auto, HF_HUB_OFFLINE=1, warmed on the main
   thread before timing. Results append per utterance to
   <out>/<label>/utts.jsonl, so an interrupted run resumes where it stopped.
   The long-form meetings then run through RecordingPipeline (ASR + forced
   aligner, speakers off) in a second fresh subprocess. Memory pressure is
   checked before each model.

3) Report (OpenCC for the traditional->simplified step on ASCEND/CS-YODAS):

    uv run --no-project --python 3.12 --with opencc-python-reimplemented \\
        python -I scripts/asr_eval.py report --data ~/asr-bench/data --out ~/asr-bench/results \\
        [--pair 1.7b-fp16:1.7b-q8]

Metric: the TASK-211 token metric (asr_quant_experiment.tokens: NFKC,
lower-case, punctuation and [..]/<..> markers dropped, CJK chars + Latin/digit
words), corpus-level per subset: CER on Chinese subsets, WER on English, MER on
code-switching ones. Plus empty outputs, loop/hallucination flags and English
term recall on the code-switching subsets.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import wave
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))  # our own scripts dir (run with -I): the study script's metric
import asr_quant_experiment as aq  # noqa: E402

VERSION = "v1"
SALT = f"mynah-bench-{VERSION}"
MANIFEST = REPO / "bench" / f"asr-bench-{VERSION}.jsonl"
SOURCES_FILE = REPO / "bench" / f"asr-bench-{VERSION}.sources.json"
SR = 16_000
MIN_FREE_GB = 8.0
MIN_DUR, MAX_DUR = 0.3, 30.0  # segment filter for the meeting corpora
MANIFEST_FIELDS = ("id", "subset", "source", "utt", "dur", "ref_sha256")

HF = "https://huggingface.co/datasets"
ALI_URL = "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Test_Ali.tar.gz"
AISHELL1_TEST_SPEAKERS = ([f"S{n:04d}" for n in range(764, 771)] + [f"S{n:04d}" for n in range(901, 909)]
                          + [f"S{n:04d}" for n in range(912, 917)])

# subset -> (slice, metric label, budget in hours or None = all, description)
SUBSETS: dict[str, dict] = {
    "cs_ascend": {"slice": "A", "metric": "MER", "cs": True, "desc": "ASCEND test+validation (HK zh-en code-switching)"},
    "cs_yodas": {"slice": "A", "metric": "MER", "cs": True, "desc": "CS-YODAS-zh clean/test (YouTube zh-en, caption refs)"},
    "mtg_ali_near": {"slice": "B", "metric": "CER", "desc": "AliMeeting Test, headset near-field"},
    "mtg_ali_far": {"slice": "B", "metric": "CER", "desc": "AliMeeting Test, far-field array ch0"},
    "mtg_aishell4": {"slice": "B", "metric": "CER", "desc": "AISHELL-4 test, far-field array ch0"},
    "long_ali": {"slice": "B", "metric": "CER", "long": True, "desc": "AliMeeting Test, 2 whole sessions far-field ch0"},
    "read_aishell1": {"slice": "C", "metric": "CER", "desc": "AISHELL-1 test (read Mandarin)"},
    "read_fleurs": {"slice": "C", "metric": "CER", "desc": "FLEURS cmn_hans_cn test (read Mandarin)"},
    "en_libri_clean": {"slice": "D", "metric": "WER", "desc": "LibriSpeech test-clean"},
    "en_libri_other": {"slice": "D", "metric": "WER", "desc": "LibriSpeech test-other"},
}
SLICES = {"A": "code-switching", "B": "meetings", "C": "read Mandarin", "D": "English"}

SOURCES: dict[str, dict] = {
    "ascend": {
        "kind": "hf_parquet", "repo": "CAiRE/ASCEND", "rev": "737e9800ae31be9932ba8464c80366559bd28424",
        "files": {"test": "main/test-00000-of-00001.parquet", "validation": "main/validation-00000-of-00001.parquet"},
        "text_col": "transcription", "subsets": {"cs_ascend": None}, "t2s": True,
        "licence": "CC-BY-SA-4.0", "page": f"{HF}/CAiRE/ASCEND", "split": "test + validation",
    },
    "yodas": {
        "kind": "hf_parquet", "repo": "georgechang8/code_switch_yodas_zh", "rev": "6def75d98d5081bbe9aab08bcc48d9741ab6e7e9",
        "files": {"test": "clean/test-00000-of-00001.parquet"},
        "text_col": "text", "subsets": {"cs_yodas": None}, "t2s": True,
        "licence": "CC-BY-3.0", "page": f"{HF}/georgechang8/code_switch_yodas_zh", "split": "clean/test",
    },
    "alimeeting": {
        "kind": "alimeeting", "urls": [ALI_URL],
        "subsets": {"mtg_ali_near": 2.0, "mtg_ali_far": 1.5, "long_ali": 2},  # long: whole sessions
        "licence": "CC-BY-SA-4.0", "page": "https://www.openslr.org/119/", "split": "Test_Ali",
    },
    "aishell4": {
        "kind": "aishell4", "urls": ["https://openslr.elda.org/resources/111/test.tar.gz",
                                     "https://openslr.trmal.net/resources/111/test.tar.gz"],
        "subsets": {"mtg_aishell4": 1.0},
        "licence": "CC-BY-SA-4.0", "page": "https://www.openslr.org/111/", "split": "test",
    },
    "aishell1": {
        # The HF copy (AISHELL/AISHELL-1) has no test speakers, so this streams the official
        # 15 GB data_aishell.tgz and keeps only the 20 test speakers' nested tars.
        "kind": "aishell1", "urls": ["https://openslr.elda.org/resources/33/data_aishell.tgz",
                                     "https://openslr.trmal.net/resources/33/data_aishell.tgz"],
        "subsets": {"read_aishell1": 1.0},
        "licence": "Apache-2.0", "page": "https://www.openslr.org/33/", "split": "test (20 speakers)",
    },
    "fleurs": {
        "kind": "fleurs", "repo": "google/fleurs", "rev": None,
        "audio": "data/cmn_hans_cn/audio/test.tar.gz", "tsv": "data/cmn_hans_cn/test.tsv",
        "subsets": {"read_fleurs": 1.0},
        "licence": "CC-BY-4.0", "page": f"{HF}/google/fleurs", "split": "cmn_hans_cn test",
    },
    "librispeech": {
        "kind": "librispeech", "urls": {"en_libri_clean": ["https://openslr.elda.org/resources/12/test-clean.tar.gz",
                                                           "https://openslr.trmal.net/resources/12/test-clean.tar.gz"],
                                        "en_libri_other": ["https://openslr.elda.org/resources/12/test-other.tar.gz",
                                                           "https://openslr.trmal.net/resources/12/test-other.tar.gz"]},
        "subsets": {"en_libri_clean": 0.5, "en_libri_other": 0.5},
        "licence": "CC-BY-4.0", "page": "https://www.openslr.org/12/", "split": "test-clean, test-other",
    },
}


# --------------------------------------------------------------------------- selection (pure)
def sample_key(source: str, utt: str) -> str:
    """Stable per-utterance sort key: independent of file order, and adding
    utterances later never reshuffles the ones already picked."""
    return hashlib.sha1(f"{SALT}:{source}:{utt}".encode("utf-8")).hexdigest()


def take_by_hash(source: str, items: list[dict], budget_s: float | None) -> list[dict]:
    """Items in sample_key order until their durations reach budget_s (None = all)."""
    ordered = sorted(items, key=lambda it: sample_key(source, it["utt"]))
    if budget_s is None:
        return ordered
    out, total = [], 0.0
    for it in ordered:
        if total >= budget_s:
            break
        out.append(it)
        total += it["dur"]
    return out


def take_per_session(source: str, items: list[dict], budget_s: float) -> list[dict]:
    """An equal share of budget_s from every session, so each room/speaker set appears."""
    by_session: dict[str, list[dict]] = {}
    for it in items:
        by_session.setdefault(it["session"], []).append(it)
    if not by_session:
        return []
    share = budget_s / len(by_session)
    out: list[dict] = []
    for session in sorted(by_session):
        out += take_by_hash(source, by_session[session], share)
    return out


def split_sessions(source: str, sessions: list[str], n_long: int) -> tuple[list[str], list[str], list[str]]:
    """(long, near, far): the first n_long sessions in key order are the long-form
    ones; the rest alternate near/far, so the three pools never share a session."""
    ordered = sorted(set(sessions), key=lambda s: sample_key(source, "session:" + s))
    long_, rest = ordered[:n_long], ordered[n_long:]
    return sorted(long_), sorted(rest[0::2]), sorted(rest[1::2])


# --------------------------------------------------------------------------- TextGrid (pure)
def read_text_any(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


_TG_TIER = re.compile(r'class\s*=\s*"IntervalTier"\s*name\s*=\s*"([^"\r\n]*)"')
# text = "..." runs to the LAST quote on its line ("" is an escaped quote), never across lines
_TG_IV = re.compile(r'xmin\s*=\s*([\d.eE+-]+)\s*xmax\s*=\s*([\d.eE+-]+)\s*text\s*=\s*"(.*)"[ \t]*\r?$', re.M)


def parse_textgrid(text: str) -> dict[str, list[tuple[float, float, str]]]:
    """Praat long-format TextGrid -> {tier name: [(start, end, text), ...]}, non-empty texts only."""
    tiers: dict[str, list[tuple[float, float, str]]] = {}
    starts = [(m.start(), m.group(1)) for m in _TG_TIER.finditer(text)]
    for i, (pos, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        body = text[pos:end]
        ivs = []
        for m in _TG_IV.finditer(body):
            t = m.group(3).replace('""', '"').strip()
            if t:
                ivs.append((float(m.group(1)), float(m.group(2)), t))
        tiers.setdefault(name.strip(), []).extend(ivs)
    return tiers


def overlap_seconds(tiers: dict[str, list[tuple[float, float, str]]], tier: str, start: float, end: float) -> float:
    """Seconds of [start, end] during which another tier (speaker) has a labelled interval."""
    spans = sorted((max(s, start), min(e, end)) for name, ivs in tiers.items() if name != tier
                   for s, e, t in ivs if s < end and e > start and aq.tokens(t))
    total, cur_s, cur_e = 0.0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return round(total, 3)


def session_reference(tiers: dict[str, list[tuple[float, float, str]]]) -> str:
    """All speakers' texts in start-time order (long-form scoring ignores speakers)."""
    ivs = sorted((s, e, t) for ivs in tiers.values() for s, e, t in ivs)
    return " ".join(t for _, _, t in ivs)


# --------------------------------------------------------------------------- manifest (pure)
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ref_sha(ref: str) -> str:
    return sha256_bytes(ref.encode("utf-8"))


def load_manifest(path: Path) -> list[dict]:
    """Manifest rows; raises ValueError on a missing field, unknown subset/source or duplicate id."""
    rows, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [f for f in MANIFEST_FIELDS if f not in row]
        if missing:
            raise ValueError(f"{path}:{n}: missing {missing}")
        if row["subset"] not in SUBSETS or row["source"] not in SOURCES:
            raise ValueError(f"{path}:{n}: unknown subset/source {row['subset']}/{row['source']}")
        if row["subset"] not in SOURCES[row["source"]]["subsets"]:
            raise ValueError(f"{path}:{n}: subset {row['subset']} does not belong to {row['source']}")
        if row["id"] in seen:
            raise ValueError(f"{path}:{n}: duplicate id {row['id']}")
        seen.add(row["id"])
        rows.append(row)
    return rows


def manifest_hours(rows: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rows:
        out[r["subset"]] = out.get(r["subset"], 0.0) + r["dur"] / 3600
    return out


def make_id(subset: str, utt: str) -> str:
    return f"{subset}/" + re.sub(r"[^A-Za-z0-9._-]+", "_", utt)


# --------------------------------------------------------------------------- audio + download I/O
def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def check_disk(path: Path, label: str) -> None:
    free = free_gb(path)
    if free < MIN_FREE_GB:
        raise SystemExit(f"{label}: only {free:.1f} GB free under {path} (< {MIN_FREE_GB:.0f} GB); stopping")


def wav_bytes(pcm: bytes) -> bytes:
    """16 kHz mono 16-bit WAV with a fixed 44-byte header (deterministic hash)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    return buf.getvalue()


def pcm_if_native(data: bytes) -> bytes | None:
    """PCM frames if `data` is already a 16 kHz mono 16-bit WAV, else None."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SR, 1, 2):
                return w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        pass
    return None


FFMPEG_ARGS = ["-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-map_metadata", "-1", "-bitexact",
               "-af", "pan=mono|c0=c0", "-ar", str(SR), "-sample_fmt", "s16", "-f", "wav"]


def to_stage_wav(fileobj, dest: Path, size_hint: int = 0) -> None:
    """Decode any audio stream (wav/flac/...) to 16 kHz mono 16-bit WAV, channel 0 only."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if size_hint and size_hint < 64_000_000:
        data = fileobj.read()
        pcm = pcm_if_native(data)
        if pcm is not None:
            dest.write_bytes(wav_bytes(pcm))
            return
        fileobj = io.BytesIO(data)
    tmp = dest.with_name(dest.name + ".part.wav")
    proc = subprocess.Popen(["ffmpeg", "-y", *FFMPEG_ARGS, str(tmp)], stdin=subprocess.PIPE)
    try:
        while True:
            chunk = fileobj.read(1 << 20)
            if not chunk:
                break
            proc.stdin.write(chunk)
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed (rc={rc}) for {dest.name}")
    with wave.open(str(tmp), "rb") as w:  # normalise the header (ffmpeg adds a LIST chunk)
        pcm = w.readframes(w.getnframes())
    dest.write_bytes(wav_bytes(pcm))
    tmp.unlink()


def wav_info(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def cut_pcm(path: Path, start: float, end: float) -> bytes:
    with wave.open(str(path), "rb") as w:
        n = w.getnframes()
        a = max(0, min(n, int(round(start * SR))))
        b = max(a, min(n, int(round(end * SR))))
        w.setpos(a)
        return w.readframes(b - a)


class HashReader:
    """File-like wrapper that hashes and counts everything read through it."""

    def __init__(self, raw):
        self.raw, self.sha, self.n = raw, hashlib.sha256(), 0

    def read(self, n: int = -1) -> bytes:
        b = self.raw.read(n)
        self.sha.update(b)
        self.n += len(b)
        return b


def stream_tar(urls: list[str], on_member, label: str) -> dict:
    """curl one of `urls` straight into tarfile (stream mode, no extraction to disk);
    on_member(tarfile, member) handles each regular file. Retries the next mirror."""
    last = None
    for attempt, url in enumerate(urls * 2):
        print(f"  {label}: streaming {url}", flush=True)
        proc = subprocess.Popen(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "30", url],
                                stdout=subprocess.PIPE)
        reader = HashReader(proc.stdout)
        try:
            with tarfile.open(fileobj=reader, mode="r|*") as tf:
                for m in tf:
                    if m.isfile():
                        on_member(tf, m)
            while reader.read(1 << 20):  # drain trailing padding so the hash covers the file
                pass
            if proc.wait():
                raise RuntimeError(f"curl exited {proc.returncode}")
            return {"url": url, "sha256": reader.sha.hexdigest(), "bytes": reader.n}
        except (tarfile.TarError, RuntimeError, OSError, EOFError) as exc:
            last = exc
            proc.kill()
            proc.wait()
            print(f"  {label}: attempt {attempt + 1} failed: {exc!r}", flush=True)
    raise SystemExit(f"{label}: all downloads failed ({last!r})")


def download(url: str, dest: Path) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        rc = subprocess.call(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "30", "-o", str(dest), url])
        if rc == 0:
            data = dest.read_bytes()
            return {"url": url, "sha256": sha256_bytes(data), "bytes": len(data)}
        print(f"  download attempt {attempt + 1} failed (curl rc={rc}): {url}", flush=True)
    raise SystemExit(f"download failed: {url}")


def hf_rev(repo: str) -> str:
    import urllib.request

    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=60) as r:
        return json.load(r)["sha"]


def hf_url(repo: str, rev: str, path: str) -> str:
    return f"{HF}/{repo}/resolve/{rev}/{path}"


# --------------------------------------------------------------------------- per-source download -> staging
# Every source is downloaded into its own fresh directory <data>/work/<source>/
# and staged there as 16 kHz mono WAV (+ the transcripts). A .complete marker
# lets a later run re-cut from the staging copy without downloading again.
def _stage_audio(stage: Path, sub: str):
    def handler(tf: tarfile.TarFile, m: tarfile.TarInfo, stem: str) -> None:
        f = tf.extractfile(m)
        if f is not None:
            to_stage_wav(f, stage / sub / f"{stem}.wav", m.size)
    return handler


def _safe_stem(name: str) -> str:
    stem = Path(name).name
    for ext in (".TextGrid", ".trans.txt", ".flac", ".wav", ".txt"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem)


def stage_source(name: str, src: dict, work: Path) -> list[dict]:
    """Download + stage one source into `work`; returns what was downloaded (url, sha256, bytes)."""
    kind = src["kind"]
    got: list[dict] = []
    if kind == "hf_parquet":
        for split, path in src["files"].items():
            got.append(download(hf_url(src["repo"], src["rev"], path), work / f"{split}.parquet"))
    elif kind in ("alimeeting", "aishell4"):
        audio = _stage_audio(work, "wav")

        def on_member(tf, m):
            parts = m.name.split("/")
            stem = _safe_stem(m.name)
            field = "near" if any(p.endswith("_near") for p in parts) else "far"
            if m.name.endswith(".TextGrid"):
                (work / "tg" / field).mkdir(parents=True, exist_ok=True)
                (work / "tg" / field / f"{stem}.TextGrid").write_bytes(tf.extractfile(m).read())
            elif m.name.endswith((".wav", ".flac")):
                audio(tf, m, f"{field}/{stem}")
        got.append(stream_tar(src["urls"], on_member, name))
    elif kind == "aishell1":
        audio = _stage_audio(work, "wav")
        test = {f"{spk}.tar.gz" for spk in AISHELL1_TEST_SPEAKERS}

        def on_member(tf, m):
            base = Path(m.name).name
            if base == "aishell_transcript_v0.8.txt":
                (work / "transcript.txt").write_bytes(tf.extractfile(m).read())
            elif base in test:  # nested per-speaker tar: read it from memory, never from disk
                with tarfile.open(fileobj=io.BytesIO(tf.extractfile(m).read()), mode="r:*") as inner:
                    for im in inner:
                        if im.isfile() and im.name.endswith(".wav"):
                            audio(inner, im, _safe_stem(im.name))
        got.append(stream_tar(src["urls"], on_member, name))
    elif kind == "fleurs":
        got.append(download(hf_url(src["repo"], src["rev"], src["tsv"]), work / "test.tsv"))
        audio = _stage_audio(work, "wav")
        got.append(stream_tar([hf_url(src["repo"], src["rev"], src["audio"])],
                              lambda tf, m: m.name.endswith(".wav") and audio(tf, m, _safe_stem(m.name)), name))
    elif kind == "librispeech":
        for pool, urls in src["urls"].items():
            audio = _stage_audio(work, pool)

            def on_member(tf, m, pool=pool, audio=audio):
                if m.name.endswith(".trans.txt"):
                    (work / "trans").mkdir(parents=True, exist_ok=True)
                    (work / "trans" / f"{pool}__{_safe_stem(m.name)}.txt").write_bytes(tf.extractfile(m).read())
                elif m.name.endswith(".flac"):
                    audio(tf, m, _safe_stem(m.name))
            got.append(stream_tar(urls, on_member, f"{name} {pool}"))
    else:
        raise SystemExit(f"{name}: unknown kind {kind}")
    return got


# --------------------------------------------------------------------------- staging -> candidate items
def _meeting_items(src_name: str, wav: Path, tiers: dict, pool: str, session: str,
                   only_tier: str | None = None, overlap_tiers: dict | None = None,
                   overlap_tier: str | None = None) -> list[dict]:
    items = []
    for tier, ivs in sorted(tiers.items()):
        if only_tier is not None and tier != only_tier:
            continue
        for s, e, t in ivs:
            dur = round(e - s, 3)
            if not (MIN_DUR <= dur <= MAX_DUR) or not aq.tokens(t):
                continue
            ot = overlap_tiers if overlap_tiers is not None else tiers
            ov = overlap_seconds(ot, overlap_tier if overlap_tier is not None else tier, s, e)
            items.append({"utt": f"{session}:{pool}:{tier}:{s:.3f}", "session": session, "pool": pool,
                          "dur": dur, "ref": t, "overlap": ov, "wav": wav, "start": s, "end": e,
                          "file": wav.stem})
    return items


def _tiers(path: Path) -> dict:
    return parse_textgrid(read_text_any(path.read_bytes()))


def _session_of(stem: str) -> str:
    return "_".join(stem.split("_")[:2])


def items_from_stage(name: str, src: dict, work: Path) -> list[dict]:
    kind = src["kind"]
    items: list[dict] = []
    if kind == "hf_parquet":
        import pyarrow.parquet as pq  # only this source kind needs it

        for split in src["files"]:
            table = pq.read_table(work / f"{split}.parquet")
            for row in table.to_pylist():
                data = row["audio"]["bytes"]
                pcm = pcm_if_native(data)
                if pcm is None:
                    tmp = work / "tmp.wav"
                    to_stage_wav(io.BytesIO(data), tmp)
                    pcm = cut_pcm(tmp, 0, 1e9)
                items.append({"utt": f"{split}/{row['id']}", "session": str(row.get("session_id", "")),
                              "dur": round(len(pcm) / 2 / SR, 3), "ref": row[src["text_col"]] or "",
                              "pcm": pcm, "file": row["audio"].get("path") or ""})
        return [it for it in items if aq.tokens(it["ref"])]
    if kind in ("alimeeting", "aishell4"):
        far_tg = {p.stem: p for p in (work / "tg" / "far").glob("*.TextGrid")}
        near_tg = {p.stem: p for p in (work / "tg" / "near").glob("*.TextGrid")}
        for wav in sorted((work / "wav" / "far").glob("*.wav")):
            session = _session_of(wav.stem) if kind == "alimeeting" else wav.stem
            tg = far_tg.get(session) or next((p for s, p in far_tg.items() if s.startswith(session)), None)
            if tg is None:
                print(f"  {name}: no TextGrid for {wav.name}; skipped", flush=True)
                continue
            tiers = _tiers(tg)
            items += _meeting_items(name, wav, tiers, "far", session)
            if kind == "alimeeting":
                items.append({"utt": f"{session}:long", "session": session, "pool": "long",
                              "dur": round(wav_info(wav), 3), "ref": session_reference(tiers),
                              "wav": wav, "start": None, "end": None, "file": wav.stem, "overlap": None})
        for wav in sorted((work / "wav" / "near").glob("*.wav")):
            session = _session_of(wav.stem)
            spk = wav.stem.split("_")[-1]
            far = _tiers(far_tg[session]) if session in far_tg else {}
            far_tier = next((t for t in far if spk in t or t in wav.stem), None)
            if wav.stem in near_tg:
                tiers = _tiers(near_tg[wav.stem])
                only = None
            elif far_tier is not None:
                tiers, only = far, far_tier
            else:
                print(f"  {name}: no transcript for near-field {wav.name}; skipped", flush=True)
                continue
            for it in _meeting_items(name, wav, tiers, "near", session, only_tier=only,
                                     overlap_tiers=far if far_tier else None, overlap_tier=far_tier):
                it["utt"] = f"{session}:near:{spk}:{it['start']:.3f}"
                items.append(it)
        return items
    if kind == "aishell1":
        refs = {}
        for line in (work / "transcript.txt").read_text(encoding="utf-8").splitlines():
            k, _, v = line.strip().partition(" ")
            refs[k] = v.strip()
        for wav in sorted((work / "wav").glob("*.wav")):
            if wav.stem in refs and aq.tokens(refs[wav.stem]):
                items.append({"utt": wav.stem, "session": wav.stem[6:11], "dur": round(wav_info(wav), 3),
                              "ref": refs[wav.stem], "wav": wav, "start": None, "end": None, "file": wav.stem})
        return items
    if kind == "fleurs":
        for line in (work / "test.tsv").read_text(encoding="utf-8").splitlines():
            cols = line.split("\t")
            if len(cols) < 3:
                continue
            wav = work / "wav" / f"{_safe_stem(cols[1])}.wav"
            if wav.exists() and aq.tokens(cols[2]):
                items.append({"utt": wav.stem, "session": cols[0], "dur": round(wav_info(wav), 3),
                              "ref": cols[2], "wav": wav, "start": None, "end": None, "file": wav.stem})
        return items
    if kind == "librispeech":
        for tr in sorted((work / "trans").glob("*.txt")):
            pool = tr.name.split("__", 1)[0]
            for line in tr.read_text(encoding="utf-8").splitlines():
                k, _, v = line.strip().partition(" ")
                wav = work / pool / f"{k}.wav"
                if wav.exists() and aq.tokens(v):
                    items.append({"utt": k, "session": k.split("-")[0], "pool": pool, "dur": round(wav_info(wav), 3),
                                  "ref": v.strip(), "wav": wav, "start": None, "end": None, "file": k})
        return items
    raise SystemExit(f"{name}: unknown kind {kind}")


def select_items(name: str, src: dict, items: list[dict]) -> list[tuple[str, dict]]:
    """Deterministic hash sampling (see module doc): [(subset, item), ...]."""
    kind, subs = src["kind"], src["subsets"]
    if kind == "hf_parquet":
        (subset, budget), = subs.items()
        return [(subset, it) for it in take_by_hash(name, items, budget and budget * 3600)]
    if kind == "alimeeting":
        sessions = sorted({it["session"] for it in items if it.get("pool") == "long"})
        long_, near, far = split_sessions(name, sessions, int(subs["long_ali"]))
        out = [("long_ali", it) for it in items if it.get("pool") == "long" and it["session"] in long_]
        out += [("mtg_ali_near", it) for it in take_per_session(
            name, [it for it in items if it.get("pool") == "near" and it["session"] in near], subs["mtg_ali_near"] * 3600)]
        out += [("mtg_ali_far", it) for it in take_per_session(
            name, [it for it in items if it.get("pool") == "far" and it["session"] in far], subs["mtg_ali_far"] * 3600)]
        return out
    if kind == "aishell4":
        return [("mtg_aishell4", it) for it in take_per_session(name, items, subs["mtg_aishell4"] * 3600)]
    if kind == "librispeech":
        out = []
        for subset, budget in subs.items():
            out += [(subset, it) for it in take_by_hash(name, [i for i in items if i["pool"] == subset], budget * 3600)]
        return out
    (subset, budget), = subs.items()
    return [(subset, it) for it in take_by_hash(name, items, budget * 3600)]


# --------------------------------------------------------------------------- fetch
def materialize(data: Path, name: str, src: dict, subset: str, it: dict) -> tuple[dict, dict]:
    """Write one benchmark WAV; returns (index row with the reference, manifest row without it)."""
    pcm = it["pcm"] if "pcm" in it else cut_pcm(it["wav"], it["start"] or 0.0, it["end"] if it["end"] is not None else 1e12)
    blob = wav_bytes(pcm)
    uid = make_id(subset, it["utt"])
    rel = Path("audio") / f"{uid}.wav"
    (data / rel).parent.mkdir(parents=True, exist_ok=True)
    (data / rel).write_bytes(blob)
    dur = round(len(pcm) / 2 / SR, 3)
    man = {"id": uid, "subset": subset, "source": name, "utt": it["utt"], "session": it.get("session", ""),
           "file": it.get("file", ""), "start": it.get("start"), "end": it.get("end"), "dur": dur,
           "overlap": it.get("overlap"), "wav_sha256": sha256_bytes(blob), "ref_sha256": ref_sha(it["ref"])}
    idx = dict(man, ref=it["ref"], wav=str(rel), t2s=bool(src.get("t2s")))
    return idx, man


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def fetch_source(name: str, args: argparse.Namespace, manifest_rows: list[dict], sources_meta: dict) -> list[dict]:
    src = dict(SOURCES[name])
    data: Path = args.data
    index_path = data / "index" / f"{name}.jsonl"
    wanted = [r for r in manifest_rows if r["source"] == name]
    if not args.select and not wanted:
        print(f"{name}: no rows in the manifest; skipped")
        return []
    if not args.select and not args.force and index_path.exists():
        have = read_jsonl(index_path)
        if len(have) == len(wanted) and all((data / r["wav"]).exists() for r in have):
            print(f"{name}: already built ({len(have)} utterances); --force to rebuild")
            return [m for m in wanted]
    if src.get("repo") and not src.get("rev"):
        src["rev"] = sources_meta.get(name, {}).get("rev") if not args.select else None
        src["rev"] = src["rev"] or hf_rev(src["repo"])
    work = data / "work" / name
    marker = work / ".complete"
    if marker.exists():
        got = json.loads(marker.read_text())
        print(f"{name}: reusing staged download in {work}", flush=True)
    else:
        check_disk(data, name)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)  # a fresh, empty directory for this download only
        t0 = time.time()
        got = stage_source(name, src, work)
        marker.write_text(json.dumps(got, indent=1) + "\n")
        print(f"{name}: downloaded + staged in {time.time() - t0:.0f} s", flush=True)
    check_disk(data, name)
    items = items_from_stage(name, src, work)
    print(f"{name}: {len(items)} candidate utterances", flush=True)
    if args.select:
        picks = select_items(name, src, items)
    else:
        by_utt = {it["utt"]: it for it in items}
        picks, missing = [], []
        for r in wanted:
            (picks.append((r["subset"], by_utt[r["utt"]])) if r["utt"] in by_utt else missing.append(r["utt"]))
        if missing:
            raise SystemExit(f"{name}: {len(missing)} manifest utterances not found in the download, e.g. {missing[:3]}")
    index, man_rows, bad_ref, bad_wav = [], [], [], 0
    expect = {r["utt"]: r for r in wanted}
    for subset, it in picks:
        idx, man = materialize(data, name, src, subset, it)
        if not args.select:
            exp = expect[it["utt"]]
            if exp["ref_sha256"] != man["ref_sha256"]:
                bad_ref.append(it["utt"])
            if exp.get("wav_sha256") and exp["wav_sha256"] != man["wav_sha256"]:
                bad_wav += 1
        index.append(idx)
        man_rows.append(man)
    if bad_ref:
        raise SystemExit(f"{name}: {len(bad_ref)} references differ from the manifest, e.g. {bad_ref[:3]}")
    if bad_wav:
        print(f"  WARNING {name}: {bad_wav} WAVs differ from the manifest hash (resampler/ffmpeg version?)")
    write_jsonl(index_path, index)
    hours = manifest_hours(man_rows)
    print(f"{name}: {len(index)} utterances, " + ", ".join(f"{k} {v:.2f} h" for k, v in sorted(hours.items())),
          flush=True)
    sources_meta[name] = {k: v for k, v in src.items() if k not in ("kind",)}
    sources_meta[name].update({"downloads": got, "utterances": len(index),
                               "hours": {k: round(v, 3) for k, v in hours.items()}})
    if not args.keep_stage:
        shutil.rmtree(work, ignore_errors=True)
    return man_rows


def cmd_fetch(args: argparse.Namespace) -> int:
    args.data = args.data.expanduser()
    args.data.mkdir(parents=True, exist_ok=True)
    check_disk(args.data, "fetch")
    names = args.sources or list(SOURCES)
    rows = [] if args.select and not args.manifest.exists() else (load_manifest(args.manifest) if args.manifest.exists() else [])
    if not rows and not args.select:
        raise SystemExit(f"no manifest at {args.manifest}; run with --select to build one")
    meta = json.loads(args.sources_file.read_text()) if args.sources_file.exists() else {}
    meta_sources = meta.get("sources", {})
    new_rows: dict[str, list[dict]] = {}
    for name in names:
        new_rows[name] = fetch_source(name, args, rows, meta_sources)
    if args.select:
        kept = [r for r in rows if r["source"] not in names]
        for name in names:
            kept += new_rows[name]
        kept.sort(key=lambda r: (list(SUBSETS).index(r["subset"]), r["id"]))
        write_jsonl(args.manifest, kept)
        meta = {"version": VERSION, "salt": SALT, "subsets": SUBSETS, "sources": meta_sources,
                "hours": {k: round(v, 3) for k, v in manifest_hours(kept).items()},
                "total_hours": round(sum(r["dur"] for r in kept) / 3600, 3), "utterances": len(kept)}
        args.sources_file.parent.mkdir(parents=True, exist_ok=True)
        args.sources_file.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str) + "\n")
        print(f"manifest: {len(kept)} rows, {meta['total_hours']:.2f} h -> {args.manifest}")
    return 0


# --------------------------------------------------------------------------- bench
def load_index(data: Path, subsets: list[str] | None = None) -> list[dict]:
    rows = []
    for f in sorted((Path(data) / "index").glob("*.jsonl")):
        rows += read_jsonl(f)
    if subsets:
        rows = [r for r in rows if r["subset"] in subsets]
    rows.sort(key=lambda r: (list(SUBSETS).index(r["subset"]), r["id"]))
    return rows


def plan(data: Path, subsets: list[str] | None, limit: int | None, long_: bool) -> list[dict]:
    rows = [r for r in load_index(data, subsets) if bool(SUBSETS[r["subset"]].get("long")) == long_]
    if limit:
        per: dict[str, int] = {}
        keep = []
        for r in rows:
            per[r["subset"]] = per.get(r["subset"], 0) + 1
            if per[r["subset"]] <= limit:
                keep.append(r)
        rows = keep
    return rows


def parse_model(spec: str) -> tuple[str, str]:
    label, sep, path = spec.partition("=")
    if not sep or not label or not path:
        raise SystemExit(f"--model wants LABEL=PATH_OR_HF_REPO, got {spec!r}")
    if path.startswith(("~", "/", ".")):
        path = str(Path(path).expanduser().resolve())
    return label, path


def cmd_bench(args: argparse.Namespace) -> int:
    data, out = args.data.expanduser(), args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if not load_index(data):
        raise SystemExit(f"no benchmark under {data} (run fetch first)")
    py = args.python or sys.executable
    env = dict(os.environ, HF_HUB_OFFLINE="1", MYNAH_FP16_DECODE="1", PYTHONDONTWRITEBYTECODE="1")
    want_long = args.subsets is None or any(SUBSETS[s].get("long") for s in args.subsets)
    for spec in args.model:
        label, path = parse_model(spec)
        mdir = out / label
        mdir.mkdir(parents=True, exist_ok=True)
        common = [str(data), str(mdir)] + (["--subsets", *args.subsets] if args.subsets else []) + \
                 (["--limit", str(args.limit)] if args.limit else [])
        phases = [("_worker", [])] + ([("_long", ["--aligner", args.aligner])] if want_long and not args.no_long else [])
        for phase, extra in phases:
            level, free = aq.wait_for_pressure(f"{label} {phase}")
            print(f"{label} {phase}: {path} (pressure level {level}, free {free}%)", flush=True)
            t0 = time.time()
            rc = subprocess.call([py, "-I", str(Path(__file__).resolve()), phase, label, path, *common, *extra], env=env)
            after = aq.pressure()
            with open(mdir / "runs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"phase": phase, "rc": rc, "wall_s": round(time.time() - t0, 1),
                                    "pressure_before": [level, free], "pressure_after": list(after),
                                    "machine": aq.machine_info(), "ended": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            print(f"{label} {phase}: rc={rc} in {time.time() - t0:.0f} s", flush=True)
    return cmd_report(args)


def read_wav_np(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def _worker_setup():
    """Import MLX + the repo's own patches (not the installed mynah), exactly the
    two the dictation engine installs."""
    sys.path.insert(0, str(REPO / "src"))
    import mlx.core as mx
    from mlx_qwen3_asr import __version__

    from mynah import fp16_decode, silence_guard

    patches = {"fp16_decode": bool(fp16_decode.install()), "silence_guard": bool(silence_guard.install())}
    return mx, __version__, patches


def worker_short(a: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    mx, version, patches = _worker_setup()
    from mlx_qwen3_asr import Session

    data, mdir = Path(a.data), Path(a.outdir)
    rows = plan(data, a.subsets, a.limit, long_=False)
    res_path = mdir / "utts.jsonl"
    done = {r["id"] for r in read_jsonl(res_path)}
    todo = [r for r in rows if r["id"] not in done]
    print(f"  {a.label}: {len(todo)} to do ({len(done)} already done)", flush=True)
    if not todo:
        return 0
    t0 = time.perf_counter()
    session = Session(a.path, dtype=mx.float16)
    mx.eval(session.model.parameters())
    load_s = time.perf_counter() - t0
    metal_after_load, metal_peak_load = mx.get_active_memory(), mx.get_peak_memory()
    t0 = time.perf_counter()
    session.transcribe(read_wav_np(data / todo[0]["wav"]), context="")  # main-thread warmup (CLAUDE.md #1)
    first_call_s = time.perf_counter() - t0
    mx.reset_peak_memory()
    n_err = 0
    with open(res_path, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            x = read_wav_np(data / r["wav"])
            t0 = time.perf_counter()
            rec = {"id": r["id"], "subset": r["subset"], "dur": r["dur"]}
            try:
                res = session.transcribe(x, context="")
                rec.update(text=res.text, lang=res.language)
            except Exception as exc:  # noqa: BLE001 - one bad clip must not end a multi-hour run
                n_err += 1
                rec.update(text="", lang="", error=repr(exc)[:300])
            rec["sec"] = round(time.perf_counter() - t0, 4)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 500 == 0:
                print(f"  {a.label}: {i}/{len(todo)}", flush=True)
    run = {"phase": "short", "label": a.label, "path": a.path, "mlx_qwen3_asr": version, "mlx": mx.__version__,
           **patches, "load_s": round(load_s, 2), "first_call_s": round(first_call_s, 2),
           "metal_active_after_load": metal_after_load, "metal_peak_load": metal_peak_load,
           "metal_peak_infer": mx.get_peak_memory(), "peak_rss": aq.peak_rss(), "n": len(todo), "errors": n_err,
           "wall_s": round(time.perf_counter() - t_start, 1)}
    with open(mdir / "worker.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(run) + "\n")
    return 0


def worker_long(a: argparse.Namespace) -> int:
    """Whole meetings through Mynah's recording path (ASR + forced aligner; speakers off)."""
    t_start = time.perf_counter()
    mx, version, patches = _worker_setup()
    import numpy as np
    from mlx_qwen3_asr import Session

    data, mdir = Path(a.data), Path(a.outdir)
    rows = plan(data, a.subsets, None, long_=True)
    res_path = mdir / "long.jsonl"
    done = {r["id"] for r in read_jsonl(res_path)}
    todo = [r for r in rows if r["id"] not in done]
    if not todo:
        return 0
    session = Session(a.path, dtype=mx.float16)
    mx.eval(session.model.parameters())
    path_kind = "plain"
    try:
        from mlx_qwen3_asr.forced_aligner import ForcedAligner

        from mynah.recording_pipeline import RecordingPipeline, aligner_missing

        aligner = ForcedAligner(model_path=a.aligner, dtype=mx.float16, backend="mlx")
        if not aligner_missing(aligner):
            def no_speakers():
                raise ImportError("speakers are off for the benchmark")
            pipe = RecordingPipeline(session, aligner, load_speaker_pipeline=no_speakers)
            path_kind = "recording_pipeline"
    except Exception as exc:  # noqa: BLE001
        print(f"  {a.label}: recording pipeline unavailable ({exc!r}); plain Session.transcribe", flush=True)
    session.transcribe(np.zeros(SR, dtype=np.float32), context="")  # main-thread warmup
    for r in todo:
        x = read_wav_np(data / r["wav"])
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        if path_kind == "recording_pipeline":
            res = pipe.run(x)
            text = " ".join(s.text for s in res.segments)
        else:
            text = session.transcribe(x, context="").text
        rec = {"id": r["id"], "subset": r["subset"], "dur": r["dur"], "text": text, "path": path_kind,
               "sec": round(time.perf_counter() - t0, 2), "metal_peak": mx.get_peak_memory(),
               "mlx_qwen3_asr": version, **patches}
        with open(res_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {a.label}: long {r['id']} {r['dur']:.0f} s in {rec['sec']:.0f} s ({path_kind})", flush=True)
    print(f"  {a.label}: long-form done in {time.perf_counter() - t_start:.0f} s", flush=True)
    return 0


# --------------------------------------------------------------------------- scoring (pure)
_LATIN = re.compile(r"[a-z]")


def get_t2s():
    """OpenCC traditional->simplified, or None when OpenCC is not installed."""
    try:
        from opencc import OpenCC
    except ImportError:
        return None
    cc = OpenCC("t2s")
    return cc.convert


def max_run(toks: list[str], max_n: int = 6) -> int:
    """Longest stretch (in tokens) made of one n-gram repeated back to back, n <= max_n."""
    best = 0
    for n in range(1, max_n + 1):
        i = 0
        while i + 2 * n <= len(toks):
            gram, reps, j = toks[i:i + n], 1, i + n
            while toks[j:j + n] == gram:
                reps += 1
                j += n
            if reps > 1:
                best = max(best, reps * n)
            i += 1 if reps == 1 else (reps - 1) * n
    return best


def utt_stats(hyp: str, ref: str, t2s=None) -> dict:
    """Per-utterance counts: edits/ref tokens, empty, loop flag, English-term hits."""
    if t2s is not None:
        hyp, ref = t2s(hyp or ""), t2s(ref or "")
    h, r = aq.tokens(hyp), aq.tokens(ref)
    loop = bool(h) and (len(h) > 2 * len(r) + 10
                        or (len(h) >= 20 and aq.compression_ratio(hyp) > 2.4 and len(h) > 1.5 * len(r))
                        or (max_run(h) >= 12 and max_run(h) > max_run(r) + 4))
    en_r = Counter(t for t in r if _LATIN.search(t))
    en_h = Counter(t for t in h if _LATIN.search(t))
    return {"edits": aq.edit_distance(h, r), "n": len(r), "empty": not h and bool(r), "loop": loop,
            "en_ref": sum(en_r.values()), "en_hit": sum(min(c, en_h[t]) for t, c in en_r.items())}


def aggregate(stats: list[dict]) -> dict:
    n = sum(s["n"] for s in stats)
    en = sum(s["en_ref"] for s in stats)
    return {"utts": len(stats), "ref_tokens": n, "err": (sum(s["edits"] for s in stats) / n) if n else None,
            "empty": sum(s["empty"] for s in stats), "loops": sum(s["loop"] for s in stats),
            "en_ref": en, "en_recall": (sum(s["en_hit"] for s in stats) / en) if en else None}


# --------------------------------------------------------------------------- report
def model_dirs(out: Path) -> list[str]:
    return sorted(d.name for d in out.iterdir() if d.is_dir() and
                  ((d / "utts.jsonl").exists() or (d / "long.jsonl").exists()))


def score_model(index: dict[str, dict], mdir: Path, t2s) -> dict:
    hyps = {r["id"]: r for r in read_jsonl(mdir / "utts.jsonl") + read_jsonl(mdir / "long.jsonl")}
    per: dict[str, list[dict]] = {}
    sec: dict[str, float] = {}
    dur: dict[str, float] = {}
    ov: dict[str, dict[str, list[dict]]] = {}
    for uid, h in hyps.items():
        row = index.get(uid)
        if row is None:
            continue
        s = utt_stats(h.get("text", ""), row["ref"], t2s if row.get("t2s") else None)
        sub = row["subset"]
        per.setdefault(sub, []).append(s)
        sec[sub] = sec.get(sub, 0.0) + h.get("sec", 0.0)
        dur[sub] = dur.get(sub, 0.0) + row["dur"]
        if row.get("overlap") is not None and sub.startswith("mtg_"):
            ov.setdefault(sub, {}).setdefault("overlap" if row["overlap"] > 0 else "clean", []).append(s)
    total = Counter(r["subset"] for r in index.values())
    subsets = {}
    for sub in SUBSETS:
        if sub not in per:
            continue
        agg = aggregate(per[sub])
        agg.update(hours=round(dur[sub] / 3600, 3), rtf=sec[sub] / dur[sub] if dur[sub] else None,
                   coverage=f"{len(per[sub])}/{total[sub]}")
        if sub in ov:
            agg["overlap_split"] = {k: aggregate(v)["err"] for k, v in ov[sub].items()}
        subsets[sub] = agg
    short = [s for sub, v in per.items() if not SUBSETS[sub].get("long") for s in v]
    slices = {sl: aggregate([s for sub, v in per.items() if SUBSETS[sub]["slice"] == sl
                             and not SUBSETS[sub].get("long") for s in v]) for sl in SLICES}
    short_subs = [v["err"] for k, v in subsets.items() if not SUBSETS[k].get("long") and v["err"] is not None]
    short_dur = sum(dur[k] for k in subsets if not SUBSETS[k].get("long"))
    short_sec = sum(sec[k] for k in subsets if not SUBSETS[k].get("long"))
    workers = read_jsonl(mdir / "worker.jsonl")
    longs = read_jsonl(mdir / "long.jsonl")
    return {"subsets": subsets, "slices": slices, "overall": aggregate(short),
            "macro_err": sum(short_subs) / len(short_subs) if short_subs else None,
            "rtf_short": short_sec / short_dur if short_dur else None,
            "metal_peak_short": max((w["metal_peak_infer"] for w in workers), default=None),
            "metal_peak_long": max((x.get("metal_peak", 0) for x in longs), default=None),
            "load_s": workers[0]["load_s"] if workers else None,
            "patches": {k: workers[0].get(k) for k in ("fp16_decode", "silence_guard")} if workers else {},
            "texts": {uid: h.get("text", "") for uid, h in hyps.items()}}


def pair_diff(index: dict[str, dict], a: dict, b: dict, t2s) -> dict:
    """How often model B's text differs from model A's (token level), and the token disagreement."""
    common = [u for u in a["texts"] if u in b["texts"] and u in index]
    changed = [u for u in common if aq.tokens(a["texts"][u]) != aq.tokens(b["texts"][u])]
    e = n = 0
    for u in common:
        ta, tb = aq.tokens(a["texts"][u]), aq.tokens(b["texts"][u])
        e += aq.edit_distance(tb, ta)
        n += len(ta)
    by_sub = Counter(index[u]["subset"] for u in changed)
    return {"compared": len(common), "changed": len(changed), "disagreement": e / n if n else None,
            "changed_by_subset": dict(by_sub)}


def fmt_pct(x) -> str:
    return "-" if x is None else f"{100 * x:.2f}%"


def fmt_gb(x) -> str:
    return "-" if not x else f"{x / 2**30:.2f} GiB"


def cmd_report(args: argparse.Namespace) -> int:
    data, out = args.data.expanduser(), args.out.expanduser()
    index = {r["id"]: r for r in load_index(data)}
    t2s = get_t2s()
    labels = model_dirs(out)
    if not labels:
        print("no results yet")
        return 1
    scores = {lab: score_model(index, out / lab, t2s) for lab in labels}
    hours = manifest_hours(list(index.values()))
    L = [f"# Mynah ASR benchmark {VERSION} ({out})", "",
         f"Benchmark: {len(index)} items, {sum(hours.values()):.2f} h. OpenCC t2s: "
         f"{'on (ASCEND, CS-YODAS)' if t2s else 'NOT INSTALLED - traditional characters count as errors'}.", ""]
    hdr = ["subset", "metric", "hours"] + labels
    L += ["Error rate by subset (corpus-level token edit rate):", "", "| " + " | ".join(hdr) + " |",
          "|" + "---|" * len(hdr)]
    for sub, meta in SUBSETS.items():
        if not any(sub in s["subsets"] for s in scores.values()):
            continue
        cells = [fmt_pct(s["subsets"].get(sub, {}).get("err")) for s in scores.values()]
        L.append(f"| {sub} | {meta['metric']} | {hours.get(sub, 0):.2f} | " + " | ".join(cells) + " |")
    for sl, nm in SLICES.items():
        L.append(f"| slice {sl} ({nm}) | pooled | | " + " | ".join(fmt_pct(s["slices"][sl]["err"]) for s in scores.values()) + " |")
    L.append("| **overall (short utterances)** | pooled MER | | " +
             " | ".join(f"**{fmt_pct(s['overall']['err'])}**" for s in scores.values()) + " |")
    L.append("| overall, mean of subsets | macro | | " + " | ".join(fmt_pct(s["macro_err"]) for s in scores.values()) + " |")
    L += ["", "Speed, memory, failures:", "", "| model | RTF (short) | Metal peak short | Metal peak long-form | "
          "empty | loops | coverage | fp16_decode | silence_guard |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, s in scores.items():
        cov = sum(int(v["coverage"].split("/")[0]) for v in s["subsets"].values())
        L.append(f"| {lab} | {s['rtf_short'] and round(s['rtf_short'], 4)} | {fmt_gb(s['metal_peak_short'])} | "
                 f"{fmt_gb(s['metal_peak_long'])} | {s['overall']['empty']} | {s['overall']['loops']} | "
                 f"{cov}/{len(index)} | {s['patches'].get('fp16_decode')} | {s['patches'].get('silence_guard')} |")
    L += ["", "Per subset detail (empty / loops / English-term recall / RTF / overlap split):", "",
          "| model | subset | utts | empty | loops | EN recall | RTF | err clean / overlap |", "|---|---|---|---|---|---|---|---|"]
    for lab, s in scores.items():
        for sub, v in s["subsets"].items():
            osp = v.get("overlap_split")
            L.append(f"| {lab} | {sub} | {v['coverage']} | {v['empty']} | {v['loops']} | "
                     f"{fmt_pct(v['en_recall']) if SUBSETS[sub].get('cs') else '-'} | "
                     f"{v['rtf'] and round(v['rtf'], 4)} | "
                     f"{(fmt_pct(osp.get('clean')) + ' / ' + fmt_pct(osp.get('overlap'))) if osp else '-'} |")
    pairs = {}
    for p in args.pair or []:
        a, _, b = p.partition(":")
        if a in scores and b in scores:
            pairs[p] = pair_diff(index, scores[a], scores[b], t2s)
            d = pairs[p]
            L += ["", f"{b} vs {a}: {d['changed']}/{d['compared']} utterances differ (token level), "
                      f"token disagreement {fmt_pct(d['disagreement'])}; by subset {d['changed_by_subset']}"]
    L.append("")
    md = "\n".join(L)
    (out / "summary.md").write_text(md + "\n", encoding="utf-8")
    js = {lab: {k: v for k, v in s.items() if k != "texts"} for lab, s in scores.items()}
    (out / "summary.json").write_text(json.dumps({"models": js, "pairs": pairs, "t2s": bool(t2s), "hours": hours},
                                                 indent=1, ensure_ascii=False) + "\n")
    print(md)
    return 0


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("_worker", "_long"):
        p = argparse.ArgumentParser()
        for name in ("label", "path", "data", "outdir"):
            p.add_argument(name)
        p.add_argument("--subsets", nargs="+")
        p.add_argument("--limit", type=int)
        p.add_argument("--aligner", default="Qwen/Qwen3-ForcedAligner-0.6B")
        a = p.parse_args(argv[1:])
        return worker_short(a) if argv[0] == "_worker" else worker_long(a)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download + cut the benchmark described by the manifest")
    f.add_argument("--data", type=Path, required=True, help="data dir outside the repo")
    f.add_argument("--sources", nargs="+", choices=list(SOURCES))
    f.add_argument("--manifest", type=Path, default=MANIFEST)
    f.add_argument("--sources-file", type=Path, default=SOURCES_FILE)
    f.add_argument("--select", action="store_true", help="(re)build the manifest by hash sampling")
    f.add_argument("--force", action="store_true", help="rebuild sources that are already built")
    f.add_argument("--keep-stage", action="store_true", help="keep <data>/work/<source> after cutting")
    b = sub.add_parser("bench", help="run models over the benchmark, one fresh process each")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--model", action="append", required=True, metavar="LABEL=PATH_OR_HF_REPO")
    b.add_argument("--python", help="interpreter for the workers (default: this one)")
    b.add_argument("--subsets", nargs="+", choices=list(SUBSETS))
    b.add_argument("--limit", type=int, help="at most N utterances per subset (smoke test)")
    b.add_argument("--no-long", action="store_true", help="skip the long-form meetings")
    b.add_argument("--aligner", default="Qwen/Qwen3-ForcedAligner-0.6B")
    b.add_argument("--pair", action="append", metavar="A:B", help="also report how B's text differs from A's")
    r = sub.add_parser("report", help="score saved results")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--pair", action="append", metavar="A:B")
    a = ap.parse_args(argv)
    return {"fetch": cmd_fetch, "bench": cmd_bench, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
