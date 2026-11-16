#!/usr/bin/env python3
"""Pack locally-cached models into tarballs + manifest.json for a self-hosted
model mirror (e.g. a Cloudflare R2 bucket).

Each model is packed exactly the way `download_from_mirror` expects: a gzip
tarball whose single top-level entry is the HuggingFace cache dir
`models--<org>--<name>/…`. A manifest.json records each tarball's filename,
sha256, and size.

    python scripts/pack_mirror.py --out ./mirror-out            # all cached models
    python scripts/pack_mirror.py --out ./mirror-out --ids qwen3-asr-0.6b,qwen3.5-4b

    # Mynah-built weights (scripts/quantize_asr.py install) live in a staging
    # HF_HOME; merge into the published manifest so older entries stay listed
    # (--manifest-base takes a file or the mirror's manifest URL):
    python scripts/pack_mirror.py --out ./mirror-out --ids qwen3-asr-1.7b \
        --hf-home ~/.cache/mynah-asr-quant/hf-home \
        --manifest-base https://dl.mynah.ginslife.uk/manifest.json

Each tarball is keyed in the manifest by the model's `manifest_key` (its id, or
its registry `mirror_key`): a model that changed weights gets a new key, and the
old key must stay in the published manifest for backends already shipped. So a
model's legacy builds (registry `legacy_repos`, TASK-210) are packed too, under
their old key, when cached — unless the base manifest already lists that key:
a published tarball of weights that never change is kept, not re-made.

Without --manifest-base the manifest holds only what was packed here; the
script refuses to write one that leaves out a key the registry still serves
(every model's key and its legacy key) unless --partial says that is intended
(e.g. a self-hosted mirror of a few models).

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
from mynah.models import current_whole, legacy_variants, notices, registry  # noqa: E402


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


def _load_base(ref: str) -> dict:
    """A manifest from a file or an http(s) URL (the published one)."""
    if ref.startswith(("http://", "https://")):
        import urllib.request
        req = urllib.request.Request(ref, headers={"User-Agent": "mynah-pack-mirror"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    return json.loads(Path(ref).expanduser().read_text())


def served_keys() -> list[str]:
    """Every manifest key a backend built from this registry may ask for:
    each model's key and each legacy build's (old) key."""
    keys: list[str] = []
    for spec in registry.all_models():
        for v in (spec, *legacy_variants(spec)):
            if v.manifest_key not in keys:
                keys.append(v.manifest_key)
    return keys


def pack(hf: Path, out: Path, *, want: set[str] | None, base: dict | None,
         partial: bool = False) -> tuple[dict, list[str], list[str]]:
    """Pack into `out`; return (manifest, keys packed, keys missing).

    Writes nothing (and returns the keys it would drop) when there is no base,
    not `partial`, and a served key would be missing from the manifest.
    """
    hub = hf / "hub"
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"models": {}}
    if base:
        manifest["models"].update(base.get("models") or {})
    based = set(manifest["models"])
    jobs = []
    for spec in registry.all_models():
        if want and spec.id not in want:
            continue
        jobs.append((spec, False))
        # The weights the id used to ship, under the key older backends know.
        jobs.extend((v, True) for v in legacy_variants(spec))
    todo = []
    for spec, legacy in jobs:
        key = spec.manifest_key
        cache_name = "models--" + spec.hf_repo.replace("/", "--")
        if legacy and key in based:
            print(f"  keep {key}: already in the base manifest ({spec.hf_repo})")
            continue
        # The variant's OWN weights only: legacy weights beside the current
        # ones (TASK-210) make a model present but are not what its key ships.
        # Whole is what counts here; the smoke-test proof (TASK-210 F1) is
        # about the Mac that runs the build, and never ships in a tarball.
        if not current_whole(spec, hf) or not (hub / cache_name).exists():
            print(f"  skip {key}: {spec.hf_repo} not cached locally", file=sys.stderr)
            continue
        todo.append((spec, key, cache_name))
    missing = [k for k in served_keys()
               if k not in manifest["models"] and k not in {t[1] for t in todo}]
    if missing and not base and not partial:
        return manifest, [], missing
    packed_keys: list[str] = []
    for spec, key, cache_name in todo:
        tar = out / f"{key}.tar.gz"
        print(f"  packing {key} ({spec.hf_repo}) -> {tar.name} …")
        with tarfile.open(tar, "w:gz") as tf:
            tf.add(hub / cache_name, arcname=cache_name, filter=_drop_unsafe_links)
        digest, size = _sha256(tar), tar.stat().st_size
        entry = {
            "file": tar.name,
            "sha256": digest,
            "bytes": size,
            "hf_repo": spec.hf_repo,
            "license": spec.license,
            "license_url": spec.license_url,
            "attribution": spec.attribution,
        }
        if spec.modification:
            entry["source_repo"] = spec.upstream_repo
            entry["modification"] = spec.modification
        manifest["models"][key] = entry
        print(f"    {size / 1e6:.1f} MB  sha256={digest[:12]}…")
        packed_keys.append(key)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    # Redistribution NOTICES + verbatim license texts, next to manifest.json so a
    # recipient of the mirror gets the required Apache-2.0/CC-BY-4.0 notices.
    for p in notices.write_bundle(out):
        print(f"  wrote {p.name}")
    return manifest, packed_keys, missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--ids", default="",
                    help="comma-separated model ids (default: every cached model)")
    ap.add_argument("--hf-home", default="",
                    help="HF_HOME to pack from (default: the config's / ~/.cache/huggingface)")
    ap.add_argument("--manifest-base", default="",
                    help="published manifest.json (file or URL) whose entries are kept "
                         "unless repacked")
    ap.add_argument("--partial", action="store_true",
                    help="without --manifest-base, allow a manifest that leaves out keys "
                         "the registry serves")
    args = ap.parse_args(argv)

    if args.hf_home:
        hf = Path(args.hf_home).expanduser()
    else:
        cfg = config_mod.load() if config_mod.exists() else None
        hf = cfg.hf_home() if cfg else paths.default_hf_home()
    out = Path(args.out).expanduser()
    want = {s for s in args.ids.split(",") if s} or None
    base = _load_base(args.manifest_base) if args.manifest_base else None

    manifest, packed_keys, missing = pack(hf, out, want=want, base=base, partial=args.partial)
    if missing and not base and not args.partial:
        print(f"refusing to write {out / 'manifest.json'}: it would leave out "
              f"{', '.join(missing)}, which backends ask the mirror for.\n"
              f"Pass --manifest-base <published manifest.json or its URL> to keep "
              f"those entries, or --partial if this mirror is meant to lack them.",
              file=sys.stderr)
        return 1
    if missing:
        print(f"note: the manifest has no entry for {', '.join(missing)}", file=sys.stderr)
    print(f"\nwrote {out / 'manifest.json'} — {len(packed_keys)} packed, "
          f"{len(manifest['models'])} listed")
    if packed_keys:
        total = sum(manifest["models"][k]["bytes"] for k in packed_keys)
        print(f"total upload: {total / 1e9:.2f} GB")
        print(f"next: upload the contents of {out}/ to your bucket, then set Mynah's")
        print("      self-hosted model mirror to the bucket's public base URL.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
