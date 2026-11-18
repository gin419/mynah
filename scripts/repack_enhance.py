#!/usr/bin/env python3
"""Repack the Enhance checkpoint text-only and lay it out as a HF cache repo.

This is how Mynah builds the weights behind ``qwen3.5-4b`` (TASK-214). The
upstream ``lmstudio-community/Qwen3.5-4B-MLX-4bit`` (Apache-2.0) is an
image-text model: 0.67 GB of its 3.03 GB are a vision tower. Enhance only ever
sends text, and the mlx-lm loader for this architecture throws the vision
tensors away at load, so they are downloaded and stored for nothing.

The repack removes the ``vision_tower.*`` tensors and their configuration
(``vision_config`` in config.json, the image/video processor files) and copies
everything else unchanged: each remaining tensor's bytes are copied straight
from the source file (no framework loads or re-encodes them), and the tokenizer
and chat template files are the upstream ones. Text output is therefore the
same by construction; ``verify`` checks the copy tensor by tensor.

    # 1. repack (plain model dir; byte-identical for the same snapshot).
    #    --src / --revision default to the registry's pin (QWEN35_SOURCE @
    #    QWEN35_REVISION), the revision the NOTICES name; another revision of
    #    that repo is refused unless --unpinned.
    python scripts/repack_enhance.py repack --out ~/.cache/mynah-enhance-repack/text

    # 2. check it against the source (AC: no vision tensors, the rest identical)
    python scripts/repack_enhance.py verify --model-dir ~/.cache/mynah-enhance-repack/text

    # 3. lay it out as the HF cache dir the registry names, under a staging
    #    HF_HOME, so scripts/pack_mirror.py --hf-home can pack it
    python scripts/repack_enhance.py install \\
        --model-dir ~/.cache/mynah-enhance-repack/text \\
        --hf-home ~/.cache/mynah-enhance-repack/hf-home

Needs only the standard library (plus huggingface_hub to find a cached repo).
Owning the repack means Mynah must say it changed the checkpoint (Apache-2.0
§4(b)); the model card written here and ``notices._modifications`` both do.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

WEIGHTS_FILE = "model.safetensors"
# Tensor name prefixes that are removed, and the only prefix that may remain.
# Anything else in the source is unknown to this script: it stops rather than
# guess whether the text path needs it.
DROP_PREFIXES = ("vision_tower.",)
KEEP_PREFIXES = ("language_model.",)
# config.json keys that describe the removed module.
DROP_CONFIG_KEYS = ("vision_config",)
# Upstream files the text engine needs, copied byte for byte.
COPY_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
              "vocab.json")
# Upstream files left out: the image/video processors' settings, the weight
# index (it lists the removed tensors; a single-file checkpoint needs none),
# and upstream's own card (replaced by the one written here).
OMIT_FILES = ("preprocessor_config.json", "processor_config.json",
              "video_preprocessor_config.json", "model.safetensors.index.json",
              "README.md", ".gitattributes")
LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "src" / "mynah" / "assets"
                / "licenses" / "Apache-2.0.txt")
_COPY_BLOCK = 8 << 20

# The registry pins the upstream snapshot the build is made from; the notices
# and the model card name it, so the script defaults to (and holds to) it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mynah.models.registry import (  # noqa: E402
    QWEN35_REVISION, QWEN35_SOURCE, QWEN35_TEXT_REPO)
import quantize_asr as _layout  # noqa: E402  (cache layout shared with TASK-210)


class RepackError(RuntimeError):
    """The source is not the checkpoint this script knows how to repack."""


def check_pin(src: str, revision: str | None, unpinned: bool) -> str | None:
    """Why repacking `src` at `revision` would not be the build the notices
    describe, or None. Only the registry's source repo is pinned; a local dir
    or another repo is the caller's business."""
    if src != QWEN35_SOURCE or unpinned:
        return None
    if revision != QWEN35_REVISION:
        return (f"{src} must be repacked at the pinned revision {QWEN35_REVISION} "
                f"(got {revision or 'none'}): the NOTICES and model card name it. "
                f"Pass --unpinned to build another revision on purpose, and update "
                f"QWEN35_REVISION in src/mynah/models/registry.py to match.")
    return None


# --- safetensors, read and written by hand ----------------------------------
#
# Layout: 8 bytes (little-endian u64) = N, then N bytes of JSON, then the data.
# The JSON maps each tensor name to {dtype, shape, data_offsets: [begin, end]}
# (offsets relative to the start of the data), plus an optional "__metadata__".

def read_header(path: Path) -> tuple[dict, int]:
    """(header dict, absolute offset where the tensor data starts)."""
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise RepackError(f"{path}: not a safetensors file (too short)")
        (n,) = struct.unpack("<Q", raw_len)
        if n <= 0 or n > 100 << 20:
            raise RepackError(f"{path}: implausible safetensors header length {n}")
        raw = f.read(n)
        if len(raw) != n:
            raise RepackError(f"{path}: truncated safetensors header")
    try:
        header = json.loads(raw)
    except ValueError as exc:
        raise RepackError(f"{path}: unreadable safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise RepackError(f"{path}: safetensors header is not an object")
    return header, 8 + n


def tensor_entries(header: dict) -> dict[str, dict]:
    return {k: v for k, v in header.items() if k != "__metadata__"}


def _check_layout(path: Path, header: dict, data_start: int) -> None:
    """The data must be exactly the tensors, back to back: then every byte of
    the file is accounted for and a per-tensor copy loses nothing."""
    spans = sorted((v["data_offsets"][0], v["data_offsets"][1], k)
                   for k, v in tensor_entries(header).items())
    pos = 0
    for begin, end, name in spans:
        if begin != pos or end < begin:
            raise RepackError(f"{path}: tensor {name} is not contiguous with the one "
                              f"before it (starts at {begin}, expected {pos})")
        pos = end
    size = path.stat().st_size
    if data_start + pos != size:
        raise RepackError(f"{path}: {size - data_start - pos} bytes after the last tensor")


def split_names(header: dict) -> tuple[list[str], list[str]]:
    """(names kept, names dropped). Raises on a name that is neither."""
    keep, drop = [], []
    for name in tensor_entries(header):
        if name.startswith(DROP_PREFIXES):
            drop.append(name)
        elif name.startswith(KEEP_PREFIXES):
            keep.append(name)
        else:
            raise RepackError(
                f"unexpected tensor '{name}': this script only knows tensors under "
                f"{', '.join(KEEP_PREFIXES)} (kept) and {', '.join(DROP_PREFIXES)} (removed)")
    if not keep:
        raise RepackError("no language-model tensors found: nothing would be left")
    return keep, drop


def _copy_range(src, dst, begin: int, end: int) -> None:
    src.seek(begin)
    left = end - begin
    while left:
        block = src.read(min(_COPY_BLOCK, left))
        if not block:
            raise RepackError("source file ended in the middle of a tensor")
        dst.write(block)
        left -= len(block)


def repack_weights(src: Path, dst: Path) -> dict:
    """Write `dst` = `src` without the vision tensors. Tensor bytes are copied
    as they are, in the order they sit in the source; the new header lists the
    names sorted (as upstream does), compact, padded with spaces to 8 bytes.
    Deterministic: the same source gives the same file. Returns counts."""
    header, data_start = read_header(src)
    _check_layout(src, header, data_start)
    keep, drop = split_names(header)
    entries = tensor_entries(header)
    in_file_order = sorted(keep, key=lambda k: entries[k]["data_offsets"][0])
    new_offsets: dict[str, list[int]] = {}
    pos = 0
    for name in in_file_order:
        begin, end = entries[name]["data_offsets"]
        new_offsets[name] = [pos, pos + (end - begin)]
        pos += end - begin
    out: dict = {}
    if "__metadata__" in header:
        out["__metadata__"] = header["__metadata__"]
    for name in sorted(keep):
        out[name] = {"data_offsets": new_offsets[name],
                     "dtype": entries[name]["dtype"],
                     "shape": entries[name]["shape"]}
    raw = json.dumps(out, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(struct.pack("<Q", len(raw)))
        fout.write(raw)
        for name in in_file_order:
            begin, end = entries[name]["data_offsets"]
            _copy_range(fin, fout, data_start + begin, data_start + end)
    dropped_bytes = sum(entries[k]["data_offsets"][1] - entries[k]["data_offsets"][0]
                        for k in drop)
    return {"kept": len(keep), "dropped": len(drop), "kept_bytes": pos,
            "dropped_bytes": dropped_bytes}


def repack_config(src: Path, dst: Path) -> list[str]:
    """config.json without the removed module's settings; returns keys removed."""
    cfg = json.loads(src.read_text(encoding="utf-8"))
    removed = [k for k in DROP_CONFIG_KEYS if k in cfg]
    for k in removed:
        del cfg[k]
    dst.write_text(json.dumps(cfg, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    return removed


def _tensor_digest(f, begin: int, end: int) -> str:
    h = hashlib.sha256()
    f.seek(begin)
    left = end - begin
    while left:
        block = f.read(min(_COPY_BLOCK, left))
        if not block:
            raise RepackError("file ended in the middle of a tensor")
        h.update(block)
        left -= len(block)
    return h.hexdigest()


def verify_weights(src: Path, dst: Path) -> list[str]:
    """Every problem found comparing the repacked `dst` to its source `src`
    (empty = `dst` has no vision tensors and every other source tensor, each
    with the same dtype, shape and bytes, and nothing else)."""
    problems: list[str] = []
    s_header, s_start = read_header(src)
    d_header, d_start = read_header(dst)
    try:
        _check_layout(dst, d_header, d_start)
    except RepackError as exc:
        problems.append(str(exc))
    s_entries, d_entries = tensor_entries(s_header), tensor_entries(d_header)
    vision = [k for k in d_entries if k.startswith(DROP_PREFIXES)]
    if vision:
        problems.append(f"{len(vision)} vision tensors left, e.g. {vision[0]}")
    expected = {k for k in s_entries if not k.startswith(DROP_PREFIXES)}
    missing = sorted(expected - set(d_entries))
    extra = sorted(set(d_entries) - expected)
    if missing:
        problems.append(f"{len(missing)} source tensors missing, e.g. {missing[0]}")
    if extra:
        problems.append(f"{len(extra)} tensors not in the source, e.g. {extra[0]}")
    if s_header.get("__metadata__") != d_header.get("__metadata__"):
        problems.append("file metadata differs from the source")
    with src.open("rb") as fs, dst.open("rb") as fd:
        for name in sorted(expected & set(d_entries)):
            s, d = s_entries[name], d_entries[name]
            if s["dtype"] != d["dtype"] or s["shape"] != d["shape"]:
                problems.append(f"{name}: dtype/shape differs")
                continue
            a = _tensor_digest(fs, s_start + s["data_offsets"][0], s_start + s["data_offsets"][1])
            b = _tensor_digest(fd, d_start + d["data_offsets"][0], d_start + d["data_offsets"][1])
            if a != b:
                problems.append(f"{name}: bytes differ")
    return problems


def verify_dir(src_dir: Path, model_dir: Path) -> list[str]:
    """Everything wrong with the repacked `model_dir` against `src_dir`."""
    problems = verify_weights(src_dir / WEIGHTS_FILE, model_dir / WEIGHTS_FILE)
    for name in COPY_FILES:
        if not (src_dir / name).exists():
            continue
        if not (model_dir / name).exists():
            problems.append(f"{name}: missing")
        elif _layout._sha256(src_dir / name) != _layout._sha256(model_dir / name):
            problems.append(f"{name}: differs from the source")
    for name in OMIT_FILES:
        if name != "README.md" and (model_dir / name).exists():
            problems.append(f"{name}: should have been left out")
    try:
        s_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
        d_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        problems.append(f"config.json: {exc}")
    else:
        for k in DROP_CONFIG_KEYS:
            s_cfg.pop(k, None)
            if k in d_cfg:
                problems.append(f"config.json still has {k}")
        if s_cfg != d_cfg:
            problems.append("config.json differs from the source beyond the removed keys")
    return problems


def _model_card(src: str, revision: str | None, stats: dict) -> str:
    rev = f" (revision `{revision}`)" if revision else ""
    return f"""---
license: apache-2.0
base_model: {src}
tags: [mlx, qwen3.5, text-only, 4-bit]
---

# Qwen3.5-4B, MLX 4-bit, text-only (Mynah build)

A text-only repack of [{src}](https://huggingface.co/{src}){rev}: Qwen3.5-4B by
Qwen · Alibaba, quantized to MLX 4-bit by the LM Studio team (lmstudio-community),
licensed under the Apache License 2.0 (see LICENSE).

**Modified by Mynah:** the vision tower was removed. The {stats['dropped']} tensors
under `vision_tower.` ({stats['dropped_bytes']:,} bytes) are gone from
`model.safetensors`, `vision_config` is gone from `config.json`, and the image
and video processor files (`preprocessor_config.json`, `processor_config.json`,
`video_preprocessor_config.json`) and the weight index are not included. This
build cannot read images or video.

No other change: the {stats['kept']} language-model tensors are copied byte for
byte from the source file (same 4-bit quantization, nothing re-encoded), and
`tokenizer.json`, `tokenizer_config.json`, `vocab.json` and
`chat_template.jinja` are the upstream files. For text input it gives the same
output as the source checkpoint.

Built with `scripts/repack_enhance.py` in the Mynah backend; loads with
`mlx-lm` >= 0.31 (model type `qwen3_5`).
"""


def repack(args: argparse.Namespace) -> int:
    why = check_pin(args.src, args.revision, args.unpinned)
    if why:
        print(why, file=sys.stderr)
        return 2
    src_dir = _layout._resolve_src(args.src, args.revision)
    out = Path(args.out).expanduser()
    if out.exists():
        if not args.force:
            print(f"{out} exists (use --force to replace)", file=sys.stderr)
            return 1
        shutil.rmtree(out)
    known = set(COPY_FILES) | set(OMIT_FILES) | {WEIGHTS_FILE, "config.json"}
    unknown = sorted(p.name for p in src_dir.iterdir() if p.name not in known)
    if unknown:
        print(f"{src_dir} has files this script does not know: {', '.join(unknown)}. "
              f"Decide whether the text engine needs them (COPY_FILES / OMIT_FILES).",
              file=sys.stderr)
        return 1
    absent = [n for n in (*COPY_FILES, WEIGHTS_FILE, "config.json")
              if not (src_dir / n).exists()]
    if absent:
        print(f"{src_dir} lacks {', '.join(absent)}", file=sys.stderr)
        return 1
    out.mkdir(parents=True)
    try:
        print(f"repacking {src_dir} …")
        stats = repack_weights(src_dir / WEIGHTS_FILE, out / WEIGHTS_FILE)
        removed = repack_config(src_dir / "config.json", out / "config.json")
    except RepackError as exc:
        shutil.rmtree(out, ignore_errors=True)
        print(f"cannot repack: {exc}", file=sys.stderr)
        return 1
    if not stats["dropped"]:
        print("note: the source has no vision tensors; the weights are a plain copy",
              file=sys.stderr)
    print(f"kept {stats['kept']} tensors ({stats['kept_bytes']:,} bytes), removed "
          f"{stats['dropped']} vision tensors ({stats['dropped_bytes']:,} bytes); "
          f"config.json: removed {', '.join(removed) or 'nothing'}")
    for name in COPY_FILES:
        shutil.copyfile(src_dir / name, out / name)
    (out / "README.md").write_text(_model_card(args.src, args.revision, stats),
                                   encoding="utf-8")
    shutil.copyfile(LICENSE_TEXT, out / "LICENSE")

    manifest = {p.name: {"sha256": _layout._sha256(p), "bytes": p.stat().st_size}
                for p in sorted(out.iterdir()) if p.is_file()}
    (out / "SHA256SUMS").write_text(
        "".join(f"{v['sha256']}  {k}\n" for k, v in manifest.items()))
    total = sum(v["bytes"] for v in manifest.values())
    print(f"done: {out}  {total:,} bytes")
    return 0


def verify(args: argparse.Namespace) -> int:
    src_dir = _layout._resolve_src(args.src, args.revision)
    model_dir = Path(args.model_dir).expanduser()
    try:
        problems = verify_dir(src_dir, model_dir)
    except (RepackError, OSError) as exc:
        problems = [str(exc)]
    if problems:
        for p in problems:
            print(f"FAIL: {p}", file=sys.stderr)
        return 1
    header, _ = read_header(model_dir / WEIGHTS_FILE)
    n = len(tensor_entries(header))
    print(f"OK: {model_dir} has no vision tensors; all {n} tensors match {src_dir} "
          f"byte for byte (dtype, shape, data); tokenizer and chat template files "
          f"identical; config.json differs only by {', '.join(DROP_CONFIG_KEYS)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _src(p):
        p.add_argument("--src", default=QWEN35_SOURCE)
        p.add_argument("--revision", default=QWEN35_REVISION,
                       help=f"upstream snapshot (default and required for {QWEN35_SOURCE}: "
                            f"the registry's pin {QWEN35_REVISION[:7]})")

    r = sub.add_parser("repack", help="write the text-only checkpoint into a plain model dir")
    _src(r)
    r.add_argument("--unpinned", action="store_true",
                   help="allow another revision of the pinned repo")
    r.add_argument("--out", required=True)
    r.add_argument("--force", action="store_true")
    v = sub.add_parser("verify", help="check a repacked dir against its source")
    _src(v)
    v.add_argument("--model-dir", required=True)
    i = sub.add_parser("install", help="lay a repacked dir out as a HF cache repo")
    i.add_argument("--model-dir", required=True)
    i.add_argument("--hf-home", required=True)
    i.add_argument("--repo", default=QWEN35_TEXT_REPO,
                   help=f"cache repo name (default: the registry's {QWEN35_TEXT_REPO})")
    i.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "repack":
        return repack(args)
    if args.cmd == "verify":
        return verify(args)
    return _layout.install(args)


if __name__ == "__main__":
    raise SystemExit(main())
