#!/usr/bin/env python3
"""Pack locally-cached models into tarballs + manifest.json for a self-hosted
model mirror (e.g. a Cloudflare R2 bucket).

Each model is packed exactly the way `download_from_mirror` expects: a gzip
tarball whose single top-level entry is the HuggingFace cache dir
`models--<org>--<name>/…`. A manifest.json records each tarball's filename,
sha256, and size.

    python scripts/pack_mirror.py --out ./mirror-out            # all cached models
    python scripts/pack_mirror.py --out ./mirror-out --ids qwen3-asr-0.6b,qwen3.5-4b

Then upload the *contents* of the output dir (manifest.json + the .tar.gz files)
to your bucket, and point Mynah's "Self-hosted model mirror" at the bucket's
public base URL (the dir that contains manifest.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path, PurePosixPath

# Allow running straight from the repo without installing.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mynah import config as config_mod  # noqa: E402
from mynah import paths  # noqa: E402
from mynah.models import notices, registry, status  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _drop_unsafe_links(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    """Exclude symlinks that point OUTSIDE the archived model dir.

    A model imported via LM Studio can leave an extra HF-cache snapshot whose
    files symlink to an absolute path (e.g. ~/.lmstudio/models/…). Those links
    (a) dangle on any other machine and (b) make Python 3.12's tar `data` filter
    refuse to extract the whole tarball ("is a link to an absolute path"), which
    is exactly what broke the qwen3.5-4b mirror download. The real HF snapshot
    (the one refs/main points at) uses relative `../../blobs/…` links that stay
    inside the dir — those are kept; only escaping/absolute links are dropped.
    """
    if tarinfo.issym() or tarinfo.islnk():
        target = tarinfo.linkname
        escapes = os.path.isabs(target) or os.path.normpath(
            str(PurePosixPath(tarinfo.name).parent / target)).startswith("..")
        if escapes:
            print(f"    drop unsafe link {tarinfo.name} -> {target}", file=sys.stderr)
            return None
    return tarinfo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--ids", default="",
                    help="comma-separated model ids (default: every cached model)")
    args = ap.parse_args()

    cfg = config_mod.load() if config_mod.exists() else None
    hf = cfg.hf_home() if cfg else paths.default_hf_home()
    hub = hf / "hub"

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    want = {s for s in args.ids.split(",") if s} or None

    manifest: dict = {"models": {}}
    packed = skipped = 0
    for spec in registry.all_models():
        if want and spec.id not in want:
            continue
        cache_name = "models--" + spec.hf_repo.replace("/", "--")
        cache_dir = hub / cache_name
        if not status(spec, hf).present or not cache_dir.exists():
            print(f"  skip {spec.id}: not cached locally", file=sys.stderr)
            skipped += 1
            continue
        tar = out / f"{spec.id}.tar.gz"
        print(f"  packing {spec.id} -> {tar.name} …")
        with tarfile.open(tar, "w:gz") as tf:
            tf.add(cache_dir, arcname=cache_name, filter=_drop_unsafe_links)
        digest, size = _sha256(tar), tar.stat().st_size
        manifest["models"][spec.id] = {
            "file": tar.name,
            "sha256": digest,
            "bytes": size,
            "hf_repo": spec.hf_repo,
            "license": spec.license,
            "license_url": spec.license_url,
            "attribution": spec.attribution,
        }
        print(f"    {size / 1e6:.1f} MB  sha256={digest[:12]}…")
        packed += 1

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    # Redistribution NOTICES + verbatim license texts, next to manifest.json so a
    # recipient of the mirror gets the required Apache-2.0/CC-BY-4.0 notices.
    for p in notices.write_bundle(out):
        print(f"  wrote {p.name}")
    print(f"\nwrote {out / 'manifest.json'} — {packed} packed, {skipped} skipped")
    if packed:
        total = sum(m["bytes"] for m in manifest["models"].values())
        print(f"total upload: {total / 1e9:.2f} GB")
        print(f"next: upload the contents of {out}/ to your bucket, then set Mynah's")
        print("      self-hosted model mirror to the bucket's public base URL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
