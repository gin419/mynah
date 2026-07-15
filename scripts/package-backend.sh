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
PKG_ID="ai.mynah.backend"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/mynah/__init__.py 2>/dev/null || echo 0.1.0)"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
CACHE="$BUILD/cache"
STAGE="$BUILD/stage"                    # mirrors the target filesystem
SCRIPTS="$BUILD/scripts"                # pkg postinstall scripts
OUT="$BUILD/Mynah-backend-${VERSION}.pkg"

log() { printf '==> %s\n' "$*"; }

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
  # [diarize] is required: the default config enables diarize=true on the
  # meeting engine, and pyannote/torch live only in that extra — a pkg built
  # without it ships the silent meeting-500 trap. Constraints come from
  # uv.lock so pip can't re-resolve to versions we never tested.
  command -v uv >/dev/null || { echo "uv is required to export constraints from uv.lock" >&2; exit 1; }
  # --locked (not --frozen): assert uv.lock matches pyproject.toml, so a dep
  # added without re-locking fails the BUILD instead of sailing through
  # unconstrained into the pkg.
  (cd "$ROOT" && uv export --locked --extra diarize --no-dev --no-emit-project --no-hashes \
      -o "$BUILD/constraints.txt")
  "$PY" -m pip install "$ROOT[diarize]" -c "$BUILD/constraints.txt"
  log "smoke-testing the staged interpreter (mynah + torch + pyannote import)"
  "$PY" -c "import mynah, torch, pyannote.audio" \
    || { echo "staged interpreter failed the import smoke test" >&2; exit 1; }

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
  echo "Next: scripts/sign-notarize.sh \"$OUT\"   (D8, needs a Developer ID)"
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
  pkg)            pkg ;;
  all)            stage; pkg ;;
  test-mechanics) test_mechanics ;;
  *) echo "usage: $0 {all|download|stage|pkg|test-mechanics}" >&2; exit 64 ;;
esac
