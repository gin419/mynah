#!/usr/bin/env python3
"""Qwen3-ASR quantization experiment (TASK-193): convert, benchmark, compare.

Research tool only. It never touches the running Mynah service, the model
registry, the mirror, or ~/.mynah. Converted weights go to a directory outside
the repo (default ~/.cache/mynah-asr-quant/<variant>/).

Variants, for each of Qwen3-ASR-0.6B and -1.7B:
    bf16   the shipped HF weights, loaded the way the service loads them (fp16)
    q8     8-bit affine, group 64, every Linear/Embedding (encoder + decoder)
    q4     4-bit affine, group 64, every Linear/Embedding
    q4dec  4-bit affine, group 64, text decoder + lm_head only; the audio
           encoder stays at the service's float precision (fp16)
Variant names are "<model>-<variant>", e.g. "0.6b-q4dec".

Runtime: any Python that has mlx-qwen3-asr (tested with 0.3.5 / mlx 0.32), e.g.
the bundled one, run isolated so nothing is imported from the clip folder:

    PY="/usr/local/mynah/python/bin/python3 -I"

1) Convert (once; ~6.9 GB for all six quantized variants):

    $PY scripts/asr_quant_experiment.py convert            # all models, q8 q4 q4dec

2) Benchmark a folder of clips (wav/m4a/mp3/flac/... - anything ffmpeg reads):

    $PY scripts/asr_quant_experiment.py bench --clips ~/clips --out ~/asr-quant-results \
        [--refs ~/clips-refs] [--drafts ~/clips-refs] [--quiet CLIPSTEM ...] [--repeat 2] \
        [--fp16-activations]

   * Every variant runs in its own fresh subprocess, one model at a time, so
     RSS / Metal peaks are clean. Each model is warmed on the main thread with
     its first clip before timing (MLX per-thread stream gotcha, CLAUDE.md #1).
   * Memory pressure is checked before each variant; the run stops (and keeps
     what it has) if macOS reports CRITICAL pressure.
   * --refs DIR: <clipstem>.txt reference transcripts. Clips with a ref get a
     real error rate; all clips also get disagreement vs. bf16.
   * --drafts DIR: writes the bf16 1.7B text (or --draft-variant) as one
     <clipstem>.txt per clip, for hand correction into a ground-truth set.
     Existing files are NEVER overwritten, so corrected refs are safe; the
     drafts dir can therefore be the same dir you later pass to --refs.
   * --fp16-activations: research patch that keeps the decoder in fp16 (see
     patch_fp16_activations); text was identical on every Phase A clip.
   * --quiet STEM (repeatable) adds a copy of that clip scaled to peak
     --quiet-peak (default 0.04), named "<stem>@quiet", same reference.

3) Re-render the tables from saved results (e.g. after correcting refs):

    $PY scripts/asr_quant_experiment.py report --out ~/asr-quant-results [--refs DIR]

Metric: text is lower-cased, punctuation and spaces dropped, then split into
tokens = single CJK characters + Latin/digit words. The token edit rate is CER
on Chinese, WER on English and MER on mixed text. Against references it is an
error rate; between variants it is disagreement, not accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import shutil
import statistics
import subprocess
import sys
import time
import unicodedata
import zlib
from pathlib import Path

MODELS = {"0.6b": "Qwen/Qwen3-ASR-0.6B", "1.7b": "Qwen/Qwen3-ASR-1.7B"}
# name -> (bits, group_size, scope) ; None = original weights
QUANTS: dict[str, tuple[int, int, str] | None] = {
    "bf16": None,
    "q8": (8, 64, "all"),
    "q4": (4, 64, "all"),
    "q4dec": (4, 64, "decoder"),
}
ALL_VARIANTS = [f"{m}-{q}" for m in MODELS for q in QUANTS]
DEFAULT_WEIGHTS = Path.home() / ".cache" / "mynah-asr-quant"
AUDIO_EXT = {".wav", ".m4a", ".mp3", ".flac", ".aac", ".ogg", ".opus", ".caf", ".aiff", ".aif", ".mp4", ".webm"}
SR = 16_000


# --------------------------------------------------------------------------- utils
def split_variant(name: str) -> tuple[str, str]:
    model, _, quant = name.partition("-")
    if model not in MODELS or quant not in QUANTS:
        raise SystemExit(f"unknown variant {name!r}; known: {', '.join(ALL_VARIANTS)}")
    return model, quant


def hf_snapshot(repo: str) -> Path:
    """Local snapshot dir of an HF repo, without network (stdlib only)."""
    hub = Path(os.environ.get("HF_HUB_CACHE")
               or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    base = hub / ("models--" + repo.replace("/", "--"))
    ref = base / "refs" / "main"
    if ref.exists():
        snap = base / "snapshots" / ref.read_text().strip()
        if (snap / "config.json").exists():
            return snap
    snaps = sorted((base / "snapshots").glob("*/config.json"))
    if snaps:
        return snaps[-1].parent
    raise SystemExit(f"{repo} not found in {hub} (download it first; this script never downloads)")


def variant_path(name: str, weights: Path) -> Path:
    model, quant = split_variant(name)
    return hf_snapshot(MODELS[model]) if QUANTS[quant] is None else weights / name


def dir_bytes(path: Path) -> tuple[int, int]:
    """(weights bytes, total bytes), following HF-cache symlinks."""
    w = t = 0
    for p in path.iterdir():
        if p.is_file():
            n = p.stat().st_size  # stat follows symlinks
            t += n
            if p.suffix == ".safetensors":
                w += n
    return w, t


def pressure() -> tuple[int, int | None]:
    """(kern.memorystatus_vm_pressure_level: 1 normal / 2 warn / 4 critical, free %)."""
    try:
        level = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                                   capture_output=True, text=True, timeout=10).stdout.strip() or 0)
    except Exception:  # noqa: BLE001
        level = 0
    free = None
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r"free percentage:\s*(\d+)%", out)
        free = int(m.group(1)) if m else None
    except Exception:  # noqa: BLE001
        pass
    return level, free


def wait_for_pressure(label: str) -> tuple[int, int | None]:
    """Proceed on NORMAL/WARN (WARN is logged); on CRITICAL wait up to 60 s, then stop."""
    for _ in range(7):
        level, free = pressure()
        if level < 4:
            if level >= 2:
                print(f"  note: memory pressure WARN before {label} (free {free}%)", flush=True)
            return level, free
        print(f"  memory pressure CRITICAL before {label} (free {free}%); waiting 10 s", flush=True)
        time.sleep(10)
    raise SystemExit(f"memory pressure stayed CRITICAL before {label}; stopping")


def rss_now() -> int:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out.strip() or 0) * 1024


def peak_rss() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def list_clips(clips: Path, quiet: bool = False) -> list[Path]:
    """Audio files in `clips`, sorted; byte-identical duplicates are skipped (first name wins)."""
    import hashlib

    files = sorted(p for p in clips.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXT)
    if not files:
        raise SystemExit(f"no audio files in {clips}")
    seen: dict[str, Path] = {}
    out = []
    for p in files:
        h = hashlib.sha1(p.read_bytes()).hexdigest()
        if h in seen:
            if not quiet:
                print(f"  skipping {p.name}: identical to {seen[h].name}", flush=True)
            continue
        seen[h] = p
        out.append(p)
    return out


# --------------------------------------------------------------------------- text metric
_CJK = r"㐀-䶿一-鿿豈-﫿\U00020000-\U0002a6df"
_TOKEN = re.compile(rf"[{_CJK}]|[a-z0-9']+")
_ANNOTATION = re.compile(r"\[[^\]]*\]|<[^>]*>")


def tokens(text: str) -> list[str]:
    """CJK chars + lower-cased Latin/digit words; punctuation, case and spaces ignored."""
    t = unicodedata.normalize("NFKC", text or "").lower().replace("’", "'")
    t = _ANNOTATION.sub(" ", t)  # reference-set markers such as ASCEND's [UNK]
    toks = _TOKEN.findall(t)
    return [x for x in (tok.strip("'") for tok in toks) if x]


def edit_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def kind_of(text: str) -> str:
    toks = tokens(text)
    cjk = sum(1 for t in toks if re.fullmatch(rf"[{_CJK}]", t))
    latin = sum(1 for t in toks if re.search(r"[a-z]", t))
    if cjk and latin:
        return "mixed"
    return "zh" if cjk else ("en" if latin else "none")


def compression_ratio(text: str) -> float:
    b = (text or "").encode("utf-8")
    return len(b) / max(1, len(zlib.compress(b)))


# --------------------------------------------------------------------------- convert
def cmd_convert(args: argparse.Namespace) -> int:
    names = [f"{m}-{q}" for m in args.models for q in args.variants]
    args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        dest = args.out / name
        if (dest / "quantization_config.json").exists() and not args.force:
            print(f"{name}: exists, skipping ({dest})")
            continue
        wait_for_pressure(f"convert {name}")
        print(f"{name}: converting -> {dest}", flush=True)
        rc = subprocess.call([sys.executable, "-I", __file__, "_convert", name, str(dest)])
        if rc:
            print(f"{name}: convert FAILED (rc={rc})")
            return rc
        w, t = dir_bytes(dest)
        print(f"{name}: {w:,} B weights, {t:,} B total", flush=True)
    return 0


def worker_convert(name: str, dest: str) -> int:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_qwen3_asr.load_models import load_model

    model_key, quant = split_variant(name)
    bits, group, scope = QUANTS[quant]
    src = hf_snapshot(MODELS[model_key])
    t0 = time.perf_counter()
    # fp16 = the dtype the service runs at; non-quantized tensors keep it.
    model, config = load_model(str(src), dtype=mx.float16)
    skipped: list[str] = []

    def pred(path: str, module) -> bool:
        if not hasattr(module, "to_quantized"):
            return False
        if scope == "decoder" and path.startswith("audio_tower"):
            return False
        if module.weight.shape[-1] % group:
            skipped.append(path)
            return False
        return True

    nn.quantize(model, group_size=group, bits=bits, class_predicate=pred)
    weights = dict(tree_flatten(model.parameters()))
    tied = all(k in weights for k in ("model.embed_tokens.weight", "lm_head.weight")) and \
        weights["lm_head.weight"].shape == weights["model.embed_tokens.weight"].shape and \
        bool(mx.array_equal(weights["lm_head.weight"], weights["model.embed_tokens.weight"]).item())
    if tied:  # the loader re-materialises lm_head.* from embed_tokens.* (tie_word_embeddings)
        for suffix in ("weight", "scales", "biases"):
            weights.pop(f"lm_head.{suffix}", None)
    n_q = sum(1 for k in weights if k.endswith(".scales"))
    out = Path(dest)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in src.iterdir():
        if f.suffix == ".safetensors" or f.name.endswith(".index.json") or f.name.startswith("."):
            continue
        shutil.copyfile(f, tmp / f.name)  # copies through HF-cache symlinks
    mx.save_safetensors(str(tmp / "model.safetensors"), weights, metadata={"format": "mlx"})
    (tmp / "quantization_config.json").write_text(json.dumps({
        "bits": bits, "group_size": group, "mode": "affine", "scope": scope,
        "quantized_modules": n_q, "skipped_not_divisible": skipped, "lm_head_tied": tied,
        "float_dtype": "float16", "source": f"{MODELS[model_key]}@{src.name}",
        "made_by": "mynah scripts/asr_quant_experiment.py (TASK-193)",
    }, indent=1) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"  {n_q} modules quantized ({bits}-bit g{group}, scope={scope}), tied lm_head={tied}, "
          f"skipped={skipped}, {time.perf_counter() - t0:.1f} s", flush=True)
    return 0


# --------------------------------------------------------------------------- bench
def cmd_bench(args: argparse.Namespace) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    clips = list_clips(args.clips)
    for stem in args.quiet:
        if not any(c.stem == stem for c in clips):
            raise SystemExit(f"--quiet {stem}: no such clip in {args.clips}")
    variants = args.variants
    for v in variants:
        p = variant_path(v, args.weights)
        if not (p / "config.json").exists():
            raise SystemExit(f"{v}: weights missing at {p} (run `convert` first)")
    level, free = pressure()
    meta = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "clips_dir": str(args.clips),
        "n_clips": len(clips), "quiet": args.quiet, "quiet_peak": args.quiet_peak,
        "repeat": args.repeat, "python": sys.executable, "pressure_at_start": [level, free],
        "machine": machine_info(),
    }
    (args.out / "run.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    for v in variants:
        res = args.out / f"{v}.json"
        if res.exists() and not args.force:
            print(f"{v}: results exist, skipping ({res}); --force to rerun")
            continue
        level, free = wait_for_pressure(v)
        print(f"{v}: benchmarking {len(clips) + len(args.quiet)} clips (pressure level {level}, free {free}%)",
              flush=True)
        cmd = [sys.executable, "-I", __file__, "_bench", v, str(variant_path(v, args.weights)),
               str(args.clips), str(res), "--repeat", str(args.repeat), "--quiet-peak", str(args.quiet_peak)]
        if args.fp16_activations:
            cmd.append("--fp16-activations")
        for q in args.quiet:
            cmd += ["--quiet", q]
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        rc = subprocess.call(cmd, env=env)
        if rc:
            print(f"{v}: FAILED (rc={rc}); continuing with the next variant")
        else:
            r = json.loads(res.read_text())
            r["pressure_before"] = [level, free]
            r["after_pressure"] = list(pressure())
            res.write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    if args.drafts:
        write_drafts(args.out, args.drafts, args.draft_variant)
    return cmd_report(args)


def machine_info() -> dict:
    def sh(*c):
        try:
            return subprocess.run(list(c), capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"cpu": sh("sysctl", "-n", "machdep.cpu.brand_string"),
            "mem_bytes": sh("sysctl", "-n", "hw.memsize"), "os": sh("sw_vers", "-productVersion")}


def worker_bench(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    import mlx.core as mx
    import numpy as np
    from mlx_qwen3_asr import Session, __version__
    from mlx_qwen3_asr.audio import load_audio_np

    items = []
    for p in list_clips(Path(args.clips), quiet=True):
        x = load_audio_np(str(p)).astype(np.float32)
        items.append((p.stem, x))
        if p.stem in args.quiet:
            peak = float(np.max(np.abs(x))) or 1.0
            items.append((p.stem + "@quiet", (x * (args.quiet_peak / peak)).astype(np.float32)))
    rss_before = rss_now()

    t0 = time.perf_counter()
    if args.fp16_activations:
        patch_fp16_activations(mx.float16)
    session = Session(args.path, dtype=mx.float16)
    mx.eval(session.model.parameters())
    load_s = time.perf_counter() - t0
    rss_after_load = rss_now()
    metal_after_load = mx.get_active_memory()
    metal_peak_load = mx.get_peak_memory()

    # Main-thread warmup on the first real clip (1 s of zeros decodes almost no
    # tokens and left the first timed clips slow). Its time is the "first call".
    t0 = time.perf_counter()
    session.transcribe(items[0][1] if items else np.zeros(SR, dtype=np.float32))
    first_call_s = time.perf_counter() - t0
    mx.reset_peak_memory()

    clips = []
    for stem, x in items:
        times, texts, lang = [], [], ""
        for _ in range(max(1, args.repeat)):
            t0 = time.perf_counter()
            r = session.transcribe(x)
            times.append(time.perf_counter() - t0)
            texts.append(r.text)
            lang = r.language
        clips.append({"clip": stem, "dur": len(x) / SR, "peak": float(np.max(np.abs(x))) if len(x) else 0.0,
                      "text": texts[0], "lang": lang, "seconds": statistics.median(times),
                      "stable": len(set(texts)) == 1})
    out = {
        "variant": args.variant, "path": args.path, "mlx_qwen3_asr": __version__,
        "fp16_activations": bool(args.fp16_activations),
        "mlx": mx.__version__, "load_s": load_s, "first_call_s": first_call_s,
        "rss_before_load": rss_before, "rss_after_load": rss_after_load, "peak_rss": peak_rss(),
        "metal_active_after_load": metal_after_load, "metal_peak_load": metal_peak_load,
        "metal_peak_infer": mx.get_peak_memory(), "wall_s": time.perf_counter() - t_start,
        "clips": clips,
    }
    Path(args.res).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return 0


def patch_fp16_activations(dtype) -> None:
    """Research-only monkeypatch (this process only; site-packages untouched).

    In mlx-qwen3-asr 0.3.5 the audio encoder returns float32 even when the model
    runs in fp16: its sinusoidal position table is a private float32 attribute
    that the load-time dtype cast skips, and adding it promotes the stream.
    The prefill then runs in float32, the KV cache is allocated float32, and every
    decode step stays float32, so each unquantized fp16 Linear upcasts its whole
    weight matrix on every token. Casting the encoder output back to the model
    dtype keeps the decoder in fp16. Quantized layers are hit far less, because
    quantized_matmul reads packed weights whatever the activation dtype.
    """
    from mlx_qwen3_asr.encoder import AudioEncoder

    orig = AudioEncoder.__call__

    def call(self, *a, **k):
        out = orig(self, *a, **k)
        if isinstance(out, tuple):
            return (out[0].astype(dtype),) + tuple(out[1:])
        return out.astype(dtype)

    AudioEncoder.__call__ = call


def write_drafts(out: Path, drafts: Path, variant: str) -> None:
    res = out / f"{variant}.json"
    if not res.exists():
        print(f"drafts: no results for {variant}; skipped")
        return
    drafts.mkdir(parents=True, exist_ok=True)
    new = kept = 0
    for c in json.loads(res.read_text())["clips"]:
        if "@" in c["clip"]:
            continue  # synthetic copies share the original's reference
        f = drafts / f"{c['clip']}.txt"
        if f.exists():
            kept += 1
            continue
        f.write_text(c["text"].strip() + "\n", encoding="utf-8")
        new += 1
    print(f"drafts ({variant}): {new} written, {kept} existing left untouched -> {drafts}")


# --------------------------------------------------------------------------- report
def load_refs(refs: Path | None) -> dict[str, str]:
    if not refs or not refs.is_dir():
        return {}
    return {p.stem: p.read_text(encoding="utf-8").strip() for p in refs.glob("*.txt")}


def ref_for(clip: str, refs: dict[str, str]) -> str | None:
    return refs.get(clip, refs.get(clip.split("@", 1)[0]))


def rate(pairs: list[tuple[str, str]]) -> tuple[float | None, int]:
    """Corpus-level token edit rate of (hyp, ref) pairs; returns (rate, ref tokens)."""
    e = n = 0
    for hyp, ref in pairs:
        rt = tokens(ref)
        e += edit_distance(tokens(hyp), rt)
        n += len(rt)
    return (e / n if n else None), n


def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def gb(n: int | float | None) -> str:
    return "-" if not n else f"{n / 1e9:.2f}"


def cmd_report(args: argparse.Namespace) -> int:
    out: Path = args.out
    refs = load_refs(getattr(args, "refs", None))
    weights = getattr(args, "weights", DEFAULT_WEIGHTS)
    results = {}
    for v in ALL_VARIANTS:
        f = out / f"{v}.json"
        if f.exists():
            results[v] = json.loads(f.read_text())
    if not results:
        print("no results yet")
        return 1
    texts = {v: {c["clip"]: c["text"] for c in r["clips"]} for v, r in results.items()}
    lines = [f"# Qwen3-ASR quantization results ({out})", ""]

    # --- size / speed / memory
    lines += ["| variant | weights on disk | load s | first call s | RSS after load | peak RSS | "
              "Metal active after load | Metal peak (inference) | speed (s per s of speech) | "
              "empty | unstable |", "|" + "---|" * 11]
    for v, r in results.items():
        try:
            w, _ = dir_bytes(variant_path(v, weights))
        except SystemExit:
            w = 0
        cl = r["clips"]
        speed = sum(c["seconds"] for c in cl) / max(1e-9, sum(c["dur"] for c in cl))
        empty = sum(1 for c in cl if not tokens(c["text"]))
        unstable = sum(1 for c in cl if not c.get("stable", True))
        lines.append(f"| {v} | {gb(w)} GB | {r['load_s']:.1f} | {r['first_call_s']:.2f} | "
                     f"{gb(r['rss_after_load'])} GB | {gb(r['peak_rss'])} GB | "
                     f"{gb(r['metal_active_after_load'])} GB | {gb(r['metal_peak_infer'])} GB | "
                     f"{speed:.3f} | {empty}/{len(cl)} | {unstable} |")

    # --- error rate vs refs, by kind
    if refs:
        kinds = ["zh", "en", "mixed"]
        quiet = any("@" in c for t in texts.values() for c in t)
        hdr = ["variant"] + [f"{k} ({'CER' if k == 'zh' else 'WER' if k == 'en' else 'MER'})" for k in kinds]
        hdr += ["all refs"] + (["quiet copies"] if quiet else [])
        lines += ["", "Error rate against reference transcripts (tokens: CJK chars + English words; "
                  "case, punctuation and spaces ignored; corpus-level):", "",
                  "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for v, t in texts.items():
            row = [v]
            for k in kinds:
                pairs = [(h, ref_for(c, refs)) for c, h in t.items()
                         if "@" not in c and ref_for(c, refs) and kind_of(ref_for(c, refs)) == k]
                r_, n = rate(pairs)
                row.append(f"{pct(r_)} (n={len(pairs)})")
            r_, n = rate([(h, ref_for(c, refs)) for c, h in t.items() if "@" not in c and ref_for(c, refs)])
            row.append(pct(r_))
            if quiet:
                r_, n = rate([(h, ref_for(c, refs)) for c, h in t.items() if "@" in c and ref_for(c, refs)])
                row.append(pct(r_))
            lines.append("| " + " | ".join(row) + " |")

    # --- disagreement
    def disagree(v: str, base: str, which=lambda c: True) -> str:
        if base not in texts or v == base:
            return "-"
        pairs = [(texts[v][c], texts[base][c]) for c in texts[v] if c in texts[base] and which(c)]
        return pct(rate(pairs)[0])

    lines += ["", "Disagreement (same token metric; NOT accuracy) - all clips incl. quiet copies:", "",
              "| variant | vs own bf16 | vs 1.7b-bf16 | clips changed vs own bf16 | "
              "hyp/ref length outliers |", "|---|---|---|---|---|"]
    for v, t in texts.items():
        own = v.split("-")[0] + "-bf16"
        changed = "-"
        if own in texts and v != own:
            changed = str(sum(1 for c in t if tokens(t[c]) != tokens(texts[own].get(c, ""))))
        odd = []
        for c, h in t.items():
            ref = ref_for(c, refs) or texts.get("1.7b-bf16", {}).get(c)
            if not ref:
                continue
            nr, nh = len(tokens(ref)), len(tokens(h))
            if nr and (nh > 1.3 * nr + 3 or nh < 0.7 * nr - 3 or compression_ratio(h) > 2.4):
                odd.append(c)
        lines.append(f"| {v} | {disagree(v, own)} | {disagree(v, '1.7b-bf16')} | {changed} | "
                     f"{', '.join(odd) or '-'} |")
    lines.append("")
    md = "\n".join(lines)
    (out / "summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return 0


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_convert":
        return worker_convert(argv[1], argv[2])
    if argv and argv[0] == "_bench":
        p = argparse.ArgumentParser()
        p.add_argument("variant"); p.add_argument("path"); p.add_argument("clips"); p.add_argument("res")
        p.add_argument("--repeat", type=int, default=1)
        p.add_argument("--quiet", action="append", default=[])
        p.add_argument("--quiet-peak", type=float, default=0.04)
        p.add_argument("--fp16-activations", action="store_true")
        return worker_bench(p.parse_args(argv[1:]))

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="write quantized variants")
    c.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    c.add_argument("--variants", nargs="+", choices=[q for q in QUANTS if QUANTS[q]],
                   default=[q for q in QUANTS if QUANTS[q]])
    c.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    c.add_argument("--force", action="store_true")
    b = sub.add_parser("bench", help="benchmark variants on a clip folder")
    b.add_argument("--clips", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True, help="results dir (JSON per variant + summary.md)")
    b.add_argument("--refs", type=Path, help="dir of <clipstem>.txt reference transcripts")
    b.add_argument("--drafts", type=Path, help="write draft transcripts here (never overwrites)")
    b.add_argument("--draft-variant", default="1.7b-bf16", choices=ALL_VARIANTS)
    b.add_argument("--variants", nargs="+", default=ALL_VARIANTS, choices=ALL_VARIANTS)
    b.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    b.add_argument("--quiet", action="append", default=[], metavar="CLIPSTEM")
    b.add_argument("--quiet-peak", type=float, default=0.04)
    b.add_argument("--repeat", type=int, default=1, help="timing repeats per clip (median)")
    b.add_argument("--fp16-activations", action="store_true",
                   help="research patch: cast the audio encoder output to fp16 (see patch_fp16_activations)")
    b.add_argument("--force", action="store_true", help="rerun variants that already have results")
    r = sub.add_parser("report", help="re-render tables from saved results")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--refs", type=Path)
    r.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    a = ap.parse_args(argv)
    return {"convert": cmd_convert, "bench": cmd_bench, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
