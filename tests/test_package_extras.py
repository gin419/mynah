"""The .pkg never ships the GPL-3.0 [aligner] extra (TASK-182.09, DECISIONS §14).

Only the aligner's Apache-2.0 weights are used, and they arrive from the mirror.
Its Python extra (nagisa, soynlp) is GPL-3.0 and must stay out of the payload.
These tests pin that without building a .pkg:

* the extras package-backend.sh installs are exactly diarize and fire, and CI
  installs the same ones;
* walking uv.lock from mynah with those extras never reaches nagisa or soynlp;
* the build's own guard (`gpl-check`) fails an interpreter that can import
  either module and passes one that can't.
"""

import os
import re
import stat
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "package-backend.sh"
GPL = {"nagisa", "soynlp"}


def _pkg_extras() -> list[str]:
    m = re.search(r'^PKG_EXTRAS="([^"]*)"$', SCRIPT.read_text(), re.M)
    assert m, "package-backend.sh must set PKG_EXTRAS on one line"
    return m.group(1).split(",")


def test_the_pkg_installs_only_diarize_and_fire():
    assert _pkg_extras() == ["diarize", "fire"]
    text = SCRIPT.read_text()
    assert '"$ROOT[$PKG_EXTRAS]"' in text, "pip must install exactly PKG_EXTRAS"
    installs = [ln for ln in text.splitlines()
                if re.search(r"pip install|uv export", ln)
                and not ln.lstrip().startswith(("#", "log "))]
    assert installs, "no install line found"
    assert not [ln for ln in installs if "aligner" in ln or "--all-extras" in ln]


def test_ci_installs_the_same_extras_as_the_pkg():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    # CI must derive extras from the same PKG_EXTRAS line the pkg build uses,
    # not repeat them literally. This keeps the two from drifting apart.
    assert '--extra diarize --extra fire' not in ci, \
        "CI must not hardcode the pkg extras; derive them from package-backend.sh"
    assert 'scripts/package-backend.sh' in ci
    assert 'uv sync --frozen' in ci
    assert '--extra dev' in ci


def _reachable(lock: dict, root: str, extras: list[str]) -> set[str]:
    """Package names reachable from ``root`` with ``extras``, following each
    dependency's own extras. Markers are ignored: an over-approximation, so a
    GPL module that could arrive on any platform still counts."""
    pkgs: dict[str, list[dict]] = {}
    for p in lock["package"]:
        pkgs.setdefault(p["name"], []).append(p)
    seen: set[tuple[str, str]] = set()
    todo = [(root, "")] + [(root, e) for e in extras]
    while todo:
        name, extra = todo.pop()
        if (name, extra) in seen:
            continue
        seen.add((name, extra))
        for p in pkgs.get(name, []):
            deps = (p.get("dependencies", []) if not extra
                    else p.get("optional-dependencies", {}).get(extra, []))
            for d in deps:
                todo.append((d["name"], ""))
                todo.extend((d["name"], e) for e in d.get("extra", []))
    return {name for name, _ in seen}


def test_uv_lock_with_the_pkg_extras_never_reaches_the_gpl_modules():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    shipped = _reachable(lock, "mynah", _pkg_extras())
    assert {"pyannote-audio", "sherpa-onnx", "mlx-qwen3-asr"} <= shipped
    assert not shipped & GPL, f"the .pkg would ship {shipped & GPL}"
    # The walk does find them through [aligner], so it is not vacuous.
    assert GPL <= _reachable(lock, "mynah", ["aligner"])


def _stub_python(tmp_path: Path, importable: set[str]) -> Path:
    """An "interpreter" whose `-I -c 'import X'` succeeds only for X in importable."""
    py = tmp_path / "python3"
    cases = "|".join(f"'import {m}'" for m in sorted(importable)) or "'__never__'"
    py.write_text(f'#!/bin/sh\ncase "$3" in {cases}) exit 0 ;; esac\nexit 1\n')
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    return py


def _gpl_check(py: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT), "gpl-check", str(py)],
                          capture_output=True, text=True, env=os.environ.copy())


def test_gpl_check_passes_an_interpreter_without_the_aligner_extra(tmp_path):
    r = _gpl_check(_stub_python(tmp_path, set()))
    assert r.returncode == 0, r.stderr
    assert "GPL [aligner] extra absent: nagisa soynlp do not import" in r.stdout


def test_gpl_check_fails_an_interpreter_that_can_import_either_module(tmp_path):
    for mod in sorted(GPL):
        d = tmp_path / mod
        d.mkdir()
        r = _gpl_check(_stub_python(d, {mod}))
        assert r.returncode == 1, (mod, r.stdout)
        assert f"can import {mod}" in r.stderr
