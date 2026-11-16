#!/usr/bin/env python3
"""Quantize a Qwen3-ASR checkpoint to MLX 8-bit and lay it out as a HF cache repo.

This is how Mynah builds the weights behind ``qwen3-asr-1.7b`` (TASK-210): the
upstream ``Qwen/Qwen3-ASR-1.7B`` (Apache-2.0) with every Linear and Embedding
quantized to 8 bits (affine, group 64), everything else (norms, convolutions,
biases) kept in float16 — the dtype the engines run in. ``mlx_qwen3_asr`` loads
the result as is: it sees ``*.scales`` tensors, reads
``quantization_config.json`` and builds the matching quantized layers.

    # 1. convert (plain model dir; deterministic for the same inputs + MLX).
    #    --src / --revision default to the registry's pin (QWEN_17B_SOURCE @
    #    QWEN_17B_REVISION), the revision the NOTICES name; another revision
    #    of that repo is refused unless --unpinned.
    python scripts/quantize_asr.py convert --out ~/.cache/mynah-asr-quant/1.7b-q8

    # 2. lay it out as the HF cache dir the registry names (--repo defaults to
    #    it), under a staging HF_HOME, so scripts/pack_mirror.py --hf-home can
    #    pack it
    python scripts/quantize_asr.py install \\
        --model-dir ~/.cache/mynah-asr-quant/1.7b-q8 \\
        --hf-home ~/.cache/mynah-asr-quant/hf-home

Owning the conversion means Mynah must say it changed the weights (Apache-2.0
§4(b)); the model card written here and ``notices._modifications`` both do.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

BITS = 8
GROUP_SIZE = 64
MODE = "affine"
WEIGHTS_FILE = "model.safetensors"
# Small upstream files the engine (tokenizer, processor, config) needs.
COPY_FILES = ("config.json", "generation_config.json", "preprocessor_config.json",
              "tokenizer_config.json", "vocab.json", "merges.txt",
              "chat_template.json")
LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "src" / "mynah" / "assets"
                / "licenses" / "Apache-2.0.txt")

# The registry pins the upstream snapshot the build is made from; the notices
# and the model card name it, so the script defaults to (and holds to) it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mynah.models.registry import (  # noqa: E402
    QWEN_17B_8BIT_REPO, QWEN_17B_REVISION, QWEN_17B_SOURCE)


def check_pin(src: str, revision: str | None, unpinned: bool) -> str | None:
    """Why converting `src` at `revision` would not be the build the notices
    describe, or None. Only the registry's source repo is pinned; a local dir
    or another repo is the caller's business."""
    if src != QWEN_17B_SOURCE or unpinned:
        return None
    if revision != QWEN_17B_REVISION:
        return (f"{src} must be converted at the pinned revision {QWEN_17B_REVISION} "
                f"(got {revision or 'none'}): the NOTICES and model card name it. "
                f"Pass --unpinned to build another revision on purpose, and update "
                f"QWEN_17B_REVISION in src/mynah/models/registry.py to match.")
    return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _resolve_src(src: str, revision: str | None) -> Path:
    local = Path(src).expanduser()
    if (local / "config.json").exists():
        return local
    from huggingface_hub import snapshot_download
    # Local cache only: the conversion must start from the exact snapshot named.
    return Path(snapshot_download(repo_id=src, revision=revision, local_files_only=True))


def _model_card(src: str, revision: str | None) -> str:
    rev = f" (revision `{revision}`)" if revision else ""
    return f"""---
license: apache-2.0
base_model: {src}
tags: [mlx, qwen3-asr, 8-bit]
---

# Qwen3-ASR-1.7B, MLX 8-bit (Mynah build)

A quantized copy of [{src}](https://huggingface.co/{src}){rev} by Qwen · Alibaba,
licensed under the Apache License 2.0 (see LICENSE).

**Modified by Mynah:** every Linear and Embedding weight was quantized to
{BITS}-bit (MLX affine quantization, group size {GROUP_SIZE}); all other tensors
(norms, convolutions, biases) were cast to float16. The tied output projection
(`lm_head`) is not stored; the loader rebuilds it from the token embedding.
No other change: config, tokenizer and processor files are the upstream ones.

Built with `scripts/quantize_asr.py` in the Mynah backend; loads with
`mlx-qwen3-asr` >= 0.3.
"""


def convert(args: argparse.Namespace) -> int:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_qwen3_asr.load_models import load_model

    why = check_pin(args.src, args.revision, args.unpinned)
    if why:
        print(why, file=sys.stderr)
        return 2
    src_dir = _resolve_src(args.src, args.revision)
    out = Path(args.out).expanduser()
    if out.exists():
        if not args.force:
            print(f"{out} exists (use --force to replace)", file=sys.stderr)
            return 1
        shutil.rmtree(out)
    out.mkdir(parents=True)

    print(f"loading {src_dir} as float16 …")
    model, config = load_model(str(src_dir), dtype=mx.float16)
    nn.quantize(model, bits=BITS, group_size=GROUP_SIZE, mode=MODE)
    weights = dict(tree_flatten(model.parameters()))

    tied = bool(config.text_config.tie_word_embeddings)
    if tied and "lm_head.weight" in weights:
        same = all(
            mx.array_equal(weights[f"lm_head.{s}"], weights[f"model.embed_tokens.{s}"]).item()
            for s in ("weight", "scales", "biases") if f"lm_head.{s}" in weights)
        if same:
            for s in ("weight", "scales", "biases"):
                weights.pop(f"lm_head.{s}", None)
            print("dropped tied lm_head (identical to embed_tokens)")
        else:
            print("lm_head differs from embed_tokens: kept")

    n_q = sum(1 for k in weights if k.endswith(".scales"))
    print(f"saving {len(weights)} tensors ({n_q} quantized modules) …")
    mx.save_safetensors(str(out / WEIGHTS_FILE), {k: weights[k] for k in sorted(weights)},
                        metadata={"format": "mlx"})
    for name in COPY_FILES:
        if (src_dir / name).exists():
            shutil.copyfile(src_dir / name, out / name)
    (out / "quantization_config.json").write_text(
        json.dumps({"bits": BITS, "group_size": GROUP_SIZE, "mode": MODE}, indent=2) + "\n")
    (out / "README.md").write_text(_model_card(args.src, args.revision))
    shutil.copyfile(LICENSE_TEXT, out / "LICENSE")

    manifest = {p.name: {"sha256": _sha256(p), "bytes": p.stat().st_size}
                for p in sorted(out.iterdir()) if p.is_file()}
    (out / "SHA256SUMS").write_text(
        "".join(f"{v['sha256']}  {k}\n" for k, v in manifest.items()))
    total = sum(v["bytes"] for v in manifest.values())
    print(f"done: {out}  {total:,} bytes")
    return 0


def _revision_of(model_dir: Path) -> str:
    """40-hex snapshot name derived from the files' content: same files, same name."""
    h = hashlib.sha1()
    for p in sorted(model_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            h.update(p.name.encode() + b"\0" + _sha256(p).encode() + b"\n")
    return h.hexdigest()


def install(args: argparse.Namespace) -> int:
    """Copy a converted dir into ``<hf_home>/hub/models--<org>--<name>`` (blobs +
    snapshot symlinks + refs/main), the layout download.status() and the mirror
    tarball expect."""
    model_dir = Path(args.model_dir).expanduser()
    hub = Path(args.hf_home).expanduser() / "hub"
    cdir = hub / ("models--" + args.repo.replace("/", "--"))
    if cdir.exists():
        if not args.force:
            print(f"{cdir} exists (use --force to replace)", file=sys.stderr)
            return 1
        shutil.rmtree(cdir)
    rev = _revision_of(model_dir)
    blobs, snap = cdir / "blobs", cdir / "snapshots" / rev
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    (cdir / "refs").mkdir()
    (cdir / "refs" / "main").write_text(rev)
    for p in sorted(model_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        digest = _sha256(p)
        blob = blobs / digest
        if not blob.exists():
            shutil.copyfile(p, blob)
        os.symlink(os.path.join("..", "..", "blobs", digest), snap / p.name)
    print(f"installed {model_dir} -> {cdir} (snapshot {rev})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="quantize a checkpoint into a plain model dir")
    c.add_argument("--src", default=QWEN_17B_SOURCE)
    c.add_argument("--revision", default=QWEN_17B_REVISION,
                   help=f"upstream snapshot (default and required for {QWEN_17B_SOURCE}: "
                        f"the registry's pin {QWEN_17B_REVISION[:7]})")
    c.add_argument("--unpinned", action="store_true",
                   help="allow another revision of the pinned repo")
    c.add_argument("--out", required=True)
    c.add_argument("--force", action="store_true")
    i = sub.add_parser("install", help="lay a converted dir out as a HF cache repo")
    i.add_argument("--model-dir", required=True)
    i.add_argument("--hf-home", required=True)
    i.add_argument("--repo", default=QWEN_17B_8BIT_REPO,
                   help=f"cache repo name (default: the registry's {QWEN_17B_8BIT_REPO})")
    i.add_argument("--force", action="store_true")
    args = ap.parse_args()
    return convert(args) if args.cmd == "convert" else install(args)


if __name__ == "__main__":
    raise SystemExit(main())
