#!/usr/bin/env bash
# D7 — package the Mynah backend as a relocatable macOS .pkg.
#
# Ships a python-build-standalone interpreter (relocatable by design: it derives
# sys.prefix from the executable's own location) with the `mynah` package + all
# deps installed into it, plus a thin launcher that hard-codes the FINAL install
# path. That launcher sidesteps the classic venv/shebang-relocation problem: we
# never rely on a pip-generated console script (whose shebang would point at the
# build/staging dir) — the wrapper just runs `python3 -m mynah.cli`.
#
# Install layout (fixed, not a git clone):
#   /usr/local/mynah/python/…         relocatable CPython
#   /usr/local/mynah/bin/mynah        launcher (final path baked in)
#   /usr/local/bin/mynah -> …         symlink (postinstall) so it's on PATH
#
# The LaunchAgent is NOT installed by the pkg (a root postinstall can't cleanly
# target a per-user agent). The app wires it via the existing `mynah
# install-launchd` after install — matching how it already manages the service.
#
# Usage:
#   scripts/package-backend.sh all            # download → stage → pkg
#   scripts/package-backend.sh stage          # build the staged root only
#   scripts/package-backend.sh pkg            # pkgbuild from an existing stage
#   scripts/package-backend.sh test-mechanics # validate tooling with a stub (no big downloads)
#   scripts/package-backend.sh gpl-check PY   # fail if PY can import the GPL [aligner] extra
#
# D8 (scripts/sign-notarize.sh) signs + notarizes the produced .pkg.
set -euo pipefail

# ---- config (pin these for reproducible builds) -----------------------------
PY_VERSION="${MYNAH_PY_VERSION:-3.12.8}"
PBS_TAG="${MYNAH_PBS_TAG:-20250115}"   # python-build-standalone release tag
PBS_TRIPLE="aarch64-apple-darwin"
PBS_FILE="cpython-${PY_VERSION}+${PBS_TAG}-${PBS_TRIPLE}-install_only.tar.gz"
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}/${PBS_FILE}"

INSTALL_ROOT="/usr/local/mynah"        # fixed on-disk location
# The ONLY extras the .pkg installs. Never [aligner] (nagisa, soynlp: GPL-3.0,
# DECISIONS §14). This line is the single source for both the pkg build and CI:
# tests/test_package_extras.py pins it and walks uv.lock, and .github/workflows/ci.yml
# derives its `uv sync --extra …` arguments from it.
PKG_EXTRAS="diarize,fire"
# Modules of the GPL-3.0 [aligner] extra that must not import in the payload.
GPL_MODULES="nagisa soynlp"
PKG_ID="ai.mynah.backend"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Resolve VERSION from the repo, not the CWD — `manifest` is documented to run
# post-signing and may be invoked from anywhere; a CWD-relative read would
# silently stamp the 0.1.0 fallback into backend-pkg.json.
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/src/mynah/__init__.py" 2>/dev/null || echo 0.1.0)"
BUILD="$ROOT/build"
CACHE="$BUILD/cache"
STAGE="$BUILD/stage"                    # mirrors the target filesystem
SCRIPTS="$BUILD/scripts"                # pkg postinstall scripts
OUT="$BUILD/Mynah-backend-${VERSION}.pkg"

log() { printf '==> %s\n' "$*"; }

# Fail if the interpreter at $1 can import any GPL [aligner] module. Run on the
# staged interpreter by stage(); `gpl-check <python>` runs it alone (tests).
gpl_check() {
  local py="$1" gpl
  for gpl in $GPL_MODULES; do
    if "$py" -I -c "import $gpl" >/dev/null 2>&1; then
      echo "interpreter can import $gpl (GPL-3.0 [aligner] extra) — must not ship" >&2
      exit 1
    fi
  done
  log "GPL [aligner] extra absent: $GPL_MODULES do not import"
}

# ---- steps ------------------------------------------------------------------
download() {
  mkdir -p "$CACHE"
  if [ -f "$CACHE/$PBS_FILE" ]; then
    log "python-build-standalone already cached: $PBS_FILE"
  else
    log "downloading $PBS_URL"
    curl -fL --retry 3 -o "$CACHE/$PBS_FILE" "$PBS_URL"
  fi
}

stage() {
  download
  log "staging into $STAGE$INSTALL_ROOT"
  rm -rf "$STAGE"
  mkdir -p "$STAGE$INSTALL_ROOT" "$STAGE/usr/local/bin"
  tar -xzf "$CACHE/$PBS_FILE" -C "$STAGE$INSTALL_ROOT"     # → $INSTALL_ROOT/python
  local PY="$STAGE$INSTALL_ROOT/python/bin/python3"

  log "installing mynah + deps into the bundled interpreter"
  "$PY" -m pip install --upgrade pip >/dev/null
  # [fire] adds the sherpa-onnx runtime (~12 MB) for the OPTIONAL FireRedASR2 engine;
  # its 1.3 GB weights stay an on-demand download, never shipped in the pkg.
  # [diarize] is required: the default config enables diarize=true on the
  # meeting engine, and pyannote/torch live only in that extra — a pkg built
  # without it ships the silent meeting-500 trap. Constraints come from
  # uv.lock so pip can't re-resolve to versions we never tested.
  command -v uv >/dev/null || { echo "uv is required to export constraints from uv.lock" >&2; exit 1; }
  # --locked (not --frozen): assert uv.lock matches pyproject.toml, so a dep
  # added without re-locking fails the BUILD instead of sailing through
  # unconstrained into the pkg.
  local extra_args=() e
  for e in ${PKG_EXTRAS//,/ }; do extra_args+=(--extra "$e"); done
  (cd "$ROOT" && uv export --locked "${extra_args[@]}" --no-dev --no-emit-project --no-hashes \
      -o "$BUILD/constraints.txt")
  log "installing mynah[$PKG_EXTRAS] (the only extras the pkg ships)"
  "$PY" -m pip install "$ROOT[$PKG_EXTRAS]" -c "$BUILD/constraints.txt"
  log "smoke-testing the staged interpreter (mynah + torch + pyannote import)"
  "$PY" -c "import mynah, torch, pyannote.audio, sherpa_onnx" \
    || { echo "staged interpreter failed the import smoke test" >&2; exit 1; }
  # The [aligner] extra (nagisa, soynlp: GPL-3.0) must never ship (DECISIONS §14).
  # Only the aligner's Apache-2.0 weights are used, fetched from the mirror; a
  # dependency that drags either module in fails the build here (TASK-182.09).
  gpl_check "$PY"

  # Redistribution NOTICES + verbatim license texts for the bundled model weights
  # (Apache-2.0 §4 / CC-BY-4.0). Generated from the registry via the staged
  # interpreter so it can never drift from the models actually shipped, and
  # placed under $INSTALL_ROOT/licenses so it lands in the pkg payload.
  log "emitting third-party model NOTICES + license texts"
  "$PY" -m mynah.cli models notices --dir "$STAGE$INSTALL_ROOT/licenses" \
    || { echo "failed to emit model NOTICES/license texts" >&2; exit 1; }
  for f in NOTICES.txt Apache-2.0.txt CC-BY-4.0.txt; do
    [ -f "$STAGE$INSTALL_ROOT/licenses/$f" ] \
      || { echo "expected $INSTALL_ROOT/licenses/$f in the payload but it is missing" >&2; exit 1; }
  done

  # THIRD-PARTY-LICENSES for the bundled Python DEPS (distinct from the model
  # NOTICES above). The pkg ships a relocatable interpreter with torch/pyannote/
  # numpy/… installed into it, so each wheel's own notice obligation attaches
  # (MIT/BSD/Apache reproduce license text; MPL/GPL/… reciprocal). Run the
  # generator WITH THE STAGED INTERPRETER so it inventories exactly the deps in
  # the payload (not the dev env) — captures the real versions, and excludes
  # dev-only tools that aren't installed here. --audit prints the family summary
  # + copyleft/unknown flags to the build log.
  log "emitting THIRD-PARTY-LICENSES for the bundled Python deps (from the staged interp)"
  "$PY" -m mynah.cli licenses thirdparty --audit \
      --out "$STAGE$INSTALL_ROOT/licenses/THIRD-PARTY-LICENSES.txt" \
    || { echo "failed to emit THIRD-PARTY-LICENSES.txt" >&2; exit 1; }
  # Hard-assert the generator actually produced a substantive inventory covering
  # the heavy redistributed wheels — a broken generator must FAIL THE BUILD, not
  # silently ship a pkg whose bundled deps carry no license notices.
  tpl="$STAGE$INSTALL_ROOT/licenses/THIRD-PARTY-LICENSES.txt"
  [ -f "$tpl" ] || { echo "expected $tpl in the payload but it is missing" >&2; exit 1; }
  tpl_bytes="$(wc -c < "$tpl" | tr -d ' ')"
  [ "$tpl_bytes" -ge 50000 ] \
    || { echo "THIRD-PARTY-LICENSES.txt looks trivial ($tpl_bytes bytes) — generator broken?" >&2; exit 1; }
  for dep in torch pyannote numpy; do
    grep -qi "$dep" "$tpl" \
      || { echo "THIRD-PARTY-LICENSES.txt does not mention '$dep' — generator broken?" >&2; exit 1; }
  done

  write_launcher "$STAGE$INSTALL_ROOT/bin/mynah"
  log "staged root ready ($(du -sh "$STAGE$INSTALL_ROOT" | cut -f1))"
}

# The launcher hard-codes the FINAL install path so it works regardless of where
# it was built. python-build-standalone resolves its own prefix relatively.
write_launcher() {
  local path="$1"
  mkdir -p "$(dirname "$path")"
  cat > "$path" <<EOF
#!/bin/sh
# Mynah backend launcher (D7 pkg). Runs the bundled relocatable interpreter.
exec "$INSTALL_ROOT/python/bin/python3" -m mynah.cli "\$@"
EOF
  chmod 0755 "$path"
}

sign_stage() {
  # Apple's notary rejects any pkg whose payload contains unsigned Mach-O
  # binaries — python-build-standalone + the wheels ship hundreds of them
  # (python3, libpython, every *.so/*.dylib incl. torch/mlx). Deep-sign the
  # stage in place: Developer ID + secure timestamp + hardened runtime.
  # Library validation stays happy because every dylib carries the same team
  # ID; the interpreter gets allow-unsigned-executable-memory (ctypes/ffi
  # allocate executable pages that carry no signature).
  [ -d "$STAGE$INSTALL_ROOT" ] || { echo "no stage — run 'stage' first" >&2; exit 1; }
  local id="${MYNAH_SIGN_ID:-}"
  if [ -z "$id" ]; then
    id="$(security find-identity -v -p codesigning 2>/dev/null \
      | grep -o '"Developer ID Application: [^"]*"' | head -1 | tr -d '"')"
  fi
  [ -n "$id" ] || { echo "no 'Developer ID Application' identity (or set MYNAH_SIGN_ID)" >&2; exit 3; }

  local ent="$BUILD/interp-entitlements.plist"
  cat > "$ent" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>com.apple.security.cs.allow-unsigned-executable-memory</key><true/>
</dict></plist>
PLIST

  log "deep-signing payload Mach-O files with: $id"
  # Apple's timestamp server flakes under hundreds of round trips ("A timestamp
  # was expected but was not found") and one miss used to abort the whole run —
  # retry each codesign batch up to 3× with backoff before giving up.
  # 1) every shared object / dylib (torch alone ships hundreds)
  find "$STAGE" -type f \( -name '*.so' -o -name '*.dylib' \) -print0 \
    | xargs -0 -n 32 -P 4 bash -c '
        for attempt in 1 2 3; do
          codesign --force --timestamp --options runtime --sign "$0" "$@" && exit 0
          echo "codesign batch failed (attempt $attempt/3), retrying…" >&2
          sleep $((attempt * 5))
        done
        exit 1' "$id"
  # 2) remaining Mach-O executables (python3 & friends) with the entitlements
  find "$STAGE" -type f -perm -111 ! -name '*.so' ! -name '*.dylib' -print0 \
    | while IFS= read -r -d '' f; do
        if file -b "$f" | grep -q 'Mach-O'; then
          for attempt in 1 2 3; do
            codesign --force --timestamp --options runtime \
              --entitlements "$ent" --sign "$id" "$f" && break
            [ "$attempt" = 3 ] && { echo "codesign failed 3× on $f" >&2; exit 1; }
            echo "codesign failed on $f (attempt $attempt/3), retrying…" >&2
            sleep $((attempt * 5))
          done
        fi
      done
  # Verify by DOING: the hardened-runtime interpreter must still import the
  # full stack — a signature that breaks torch/mlx should fail the build here,
  # not on a user's machine.
  log "post-sign smoke test (hardened runtime live)"
  "$STAGE$INSTALL_ROOT/python/bin/python3" -c "import mynah, torch, pyannote.audio, sherpa_onnx" \
    || { echo "signed interpreter failed the import smoke test" >&2; exit 1; }
  log "stage deep-signed"
}

write_pkg_scripts() {
  rm -rf "$SCRIPTS"; mkdir -p "$SCRIPTS"
  cat > "$SCRIPTS/postinstall" <<EOF
#!/bin/sh
set -e
# Put mynah on PATH. /usr/local/bin exists on macOS and is on the default PATH.
mkdir -p /usr/local/bin
ln -sf "$INSTALL_ROOT/bin/mynah" /usr/local/bin/mynah
exit 0
EOF
  chmod 0755 "$SCRIPTS/postinstall"
}

pkg() {
  [ -d "$STAGE$INSTALL_ROOT" ] || { echo "no stage — run 'stage' first" >&2; exit 1; }
  write_pkg_scripts
  log "pkgbuild → $OUT"
  pkgbuild \
    --root "$STAGE" \
    --scripts "$SCRIPTS" \
    --identifier "$PKG_ID" \
    --version "$VERSION" \
    --install-location "/" \
    "$OUT"
  log "built: $OUT"
  manifest "$OUT"
  echo "Next: scripts/sign-notarize.sh \"$OUT\"   (D8, needs a Developer ID)"
  echo "⚠️  productsign rewrites the pkg — after signing, regenerate the manifest:"
  echo "    scripts/package-backend.sh manifest <signed.pkg>"
}

# backend-pkg.json — the distribution manifest the app's one-click backend
# install reads from the download site (must sit next to the .pkg it names).
# Regenerate AFTER signing: productsign rewrites the file, so a manifest made
# from the unsigned pkg has the wrong sha256.
manifest() {
  local target="${1:-$OUT}"
  [ -f "$target" ] || { echo "no pkg at $target" >&2; exit 1; }
  # Warn (don't block — pkg() legitimately calls this on the unsigned build) if
  # the target isn't productsign'd: an unsigned pkg published to the site is
  # both a Gatekeeper failure and a sha256 that won't survive signing.
  if ! pkgutil --check-signature "$target" >/dev/null 2>&1; then
    echo "⚠️  $(basename "$target") is NOT signed — don't publish this one; sign then re-run manifest." >&2
  fi
  local sha size
  sha="$(shasum -a 256 "$target" | cut -d' ' -f1)"
  size="$(stat -f%z "$target")"
  cat > "$BUILD/backend-pkg.json" <<EOF
{
  "version": "$VERSION",
  "file": "$(basename "$target")",
  "sha256": "$sha",
  "size_bytes": $size
}
EOF
  log "manifest: $BUILD/backend-pkg.json ($(basename "$target"), $(du -h "$target" | cut -f1))"
}

# Validate the packaging pipeline (launcher + pkgbuild + symlink + payload)
# without the multi-GB python/mlx downloads: stage a stub, build, inspect.
test_mechanics() {
  log "MECHANICS TEST (stub payload, no downloads)"
  local T="$BUILD/mechtest"
  rm -rf "$T"
  mkdir -p "$T/stage$INSTALL_ROOT/python/bin" "$T/stage$INSTALL_ROOT/bin" \
           "$T/stage/usr/local/bin" "$T/scripts"
  printf '#!/bin/sh\necho "stub python $*"\n' > "$T/stage$INSTALL_ROOT/python/bin/python3"
  chmod +x "$T/stage$INSTALL_ROOT/python/bin/python3"
  cat > "$T/stage$INSTALL_ROOT/bin/mynah" <<EOF
#!/bin/sh
exec "$INSTALL_ROOT/python/bin/python3" -m mynah.cli "\$@"
EOF
  chmod 0755 "$T/stage$INSTALL_ROOT/bin/mynah"
  cat > "$T/scripts/postinstall" <<EOF
#!/bin/sh
ln -sf "$INSTALL_ROOT/bin/mynah" /usr/local/bin/mynah
EOF
  chmod 0755 "$T/scripts/postinstall"
  local pkg="$T/Mynah-backend-mechtest.pkg"
  pkgbuild --root "$T/stage" --scripts "$T/scripts" \
    --identifier "$PKG_ID.mechtest" --version "0.0.0" --install-location "/" "$pkg"
  log "built stub pkg: $pkg"
  log "payload:"; pkgutil --payload-files "$pkg" | sed 's/^/    /'
  log "launcher content:"; sed 's/^/    /' "$T/stage$INSTALL_ROOT/bin/mynah"
  log "MECHANICS TEST OK"
}

case "${1:-all}" in
  download)       download ;;
  stage)          stage ;;
  sign-stage)     sign_stage ;;
  pkg)            pkg ;;
  manifest)       manifest "${2:-}" ;;
  all)            stage; sign_stage; pkg ;;
  test-mechanics) test_mechanics ;;
  gpl-check)      gpl_check "${2:?usage: $0 gpl-check <python>}" ;;
  *) echo "usage: $0 {all|download|stage|sign-stage|pkg|manifest [pkg-path]|test-mechanics|gpl-check <python>}" >&2; exit 64 ;;
esac
