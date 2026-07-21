"""Third-party Python-dependency license inventory (legal compliance).

The backend ``.pkg`` bundles a relocatable CPython with EVERY runtime dependency
installed into it (torch, pyannote.audio, numpy, scikit-learn, …). Redistributing
those compiled wheels triggers each package's own notice obligation — MIT/BSD
require reproducing the copyright + license text; reciprocal/copyleft licenses
(MPL, GPL, LGPL, …) can require more (source availability, etc.). This module
enumerates the INSTALLED distributions of the interpreter it runs under (via the
stdlib :mod:`importlib.metadata` — no new dependency), collects each package's
license id + the verbatim license text embedded in its ``.dist-info``, and
renders a consolidated ``THIRD-PARTY-LICENSES.txt``.

CRUCIAL: it inspects the environment of the interpreter EXECUTING it. To capture
exactly what a distribution ships, run it WITH that interpreter::

    /path/to/staged/python -m mynah.cli licenses thirdparty \\
        --out /usr/local/mynah/licenses/THIRD-PARTY-LICENSES.txt --audit

Run against the dev ``.venv`` it also lists the dev-only deps (pytest/ruff); run
against the pkg's staged interpreter (installed ``--no-dev``) it lists exactly
the shipped set. ``scripts/package-backend.sh`` uses the staged interpreter so
the file can never drift from the payload.

``mynah licenses thirdparty --audit`` prints a per-family summary and
PROMINENTLY flags (a) STRONG copyleft (GPL/LGPL/AGPL/EPL/CDDL/CPL/OSL) and
(b) any package with no detectable license — the packages a human MUST review
before shipping. Weak/file-level reciprocal licenses (MPL-2.0) are an
informational note, not a blocker. A wheel that declares a permissive license
but ships no license file gets the vendored canonical SPDX text appended, so no
bundled package is redistributed without its license text.

Only the stdlib is used; the module never imports the packages it inventories.
The ``mynah`` package itself (the app's own code, Apache-2.0) is excluded.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

_SELF = "mynah"  # never self-report the app's own distribution

# Basename prefixes (case-insensitive) that mark a license/notice file.
_LICENSE_PREFIXES = ("license", "licence", "copying", "notice", "authors")

# setuptools writes these literal placeholders into the METADATA License field
# when a project declares no license text. They carry NO information — treat them
# as unspecified and fall through to the Trove classifiers / text-sniff.
_LICENSE_FIELD_PLACEHOLDERS = {"", "unknown", "unlicensed", "none"}

# Vendored canonical license texts (verbatim upstream), used to satisfy the
# reproduction requirement for wheels that DECLARE a permissive license but ship
# NO license file of their own. Resolved relative to this module so it works
# from a source checkout AND from the installed wheel (see pyproject.toml
# force-include). Keys are SPDX ids returned by `_canonical_spdx`.
_ASSETS_LICENSES = Path(__file__).resolve().parent / "assets" / "licenses"
_CANONICAL_TEXT_FILES = {
    "Apache-2.0": "Apache-2.0.txt",   # already vendored for the model NOTICES
    "MIT": "spdx/MIT.txt",            # standard SPDX MIT template
}

# Copyleft families that impose obligations beyond a notice — a human MUST
# review these before redistributing. Per the coordinator's call, LGPL is
# treated as strong here. MPL (file-level, notice-only when unmodified) is
# informational, NOT a blocker.
_STRONG_COPYLEFT_FAMILIES = {"GPL", "LGPL", "AGPL", "EPL", "CDDL", "CPL", "OSL"}
_WEAK_COPYLEFT_FAMILIES = {"MPL"}

# Reciprocal / copyleft markers -> family. Ordered most-specific-first because
# 'AGPL'/'LGPL' both contain the substring 'GPL'; the first match wins so the
# more specific family is reported. Matched case-insensitively as substrings of
# the resolved license id (ids are short SPDX-ish strings, so this is safe —
# no permissive id below contains any of these tokens).
_COPYLEFT: list[tuple[str, str]] = [
    ("affero", "AGPL"), ("agpl", "AGPL"),
    ("lesser general public", "LGPL"), ("lgpl", "LGPL"),
    ("general public license", "GPL"), ("gpl", "GPL"),
    ("mozilla public", "MPL"), ("mpl", "MPL"),
    ("eclipse public", "EPL"), ("epl", "EPL"),
    ("common development and distribution", "CDDL"), ("cddl", "CDDL"),
    ("common public license", "CPL"), ("cpl", "CPL"),
    ("open software license", "OSL"), ("osl", "OSL"),
]

# Permissive family markers, for the grouped inventory counts. First match wins.
_PERMISSIVE: list[tuple[str, str]] = [
    ("apache", "Apache"),
    ("bsd", "BSD"),
    ("mit", "MIT"),
    ("isc", "ISC"),
    ("python software foundation", "PSF/Python"),
    ("psf", "PSF/Python"),
    ("python-2", "PSF/Python"),
    ("cnri", "PSF/Python"),
    ("zlib", "Zlib"),
    ("0bsd", "BSD"),
    ("cc0", "Public-domain/CC0"),
    ("unlicense", "Public-domain/CC0"),
    ("wtfpl", "Public-domain/CC0"),
]

# License ids that carry no real information — trigger a fallback text-sniff.
_PLACEHOLDER_IDS = {"", "unknown", "unknown license", "none", "dual license",
                    "other/proprietary license"}

# Text-sniff markers: substring found near the top of a license text -> id. Used
# only when metadata gives no usable id (e.g. pyannote.* / torchcodec ship the
# license TEXT but omit the License field). First match wins; ordered so the
# specific reciprocal/BSD-clause markers beat the generic ones.
_SNIFF: list[tuple[str, str]] = [
    ("gnu affero general public", "AGPL (from license text)"),
    ("gnu lesser general public", "LGPL (from license text)"),
    ("gnu general public", "GPL (from license text)"),
    ("mozilla public license", "MPL-2.0 (from license text)"),
    ("apache license", "Apache-2.0 (from license text)"),
    ("bsd 3-clause", "BSD-3-Clause (from license text)"),
    ("bsd 2-clause", "BSD-2-Clause (from license text)"),
    ("the mit license", "MIT (from license text)"),
    ("mit license", "MIT (from license text)"),
    ("isc license", "ISC (from license text)"),
    # Generic BSD/permissive body, checked last.
    ("redistribution and use in source and binary", "BSD/permissive (from license text)"),
    ("permission is hereby granted, free of charge", "MIT/permissive (from license text)"),
]

_RULE = "=" * 78
_SUBRULE = "-" * 78


@dataclass
class PkgLicense:
    name: str
    version: str
    license_id: str                        # resolved id (may carry "(from license text)")
    id_source: str                         # where the id came from
    homepage: str = ""
    author: str = ""                       # author/copyright line from metadata
    texts: list[tuple[str, str]] = field(default_factory=list)  # (filename, verbatim text)
    # (spdx_id, canonical_text) — a vendored canonical license text used ONLY
    # when the wheel declares a license but embeds no license file of its own.
    canonical: tuple[str, str] | None = None
    kind: str = "unknown"                  # permissive | copyleft | other | unknown
    family: str = "Unknown"
    note: str = ""                         # non-fatal collection note (missing metadata, etc.)

    @property
    def has_text(self) -> bool:
        """True iff a VERBATIM license text was embedded in the wheel itself."""
        return bool(self.texts)

    @property
    def has_any_license_text(self) -> bool:
        """True if the block will reproduce license text (embedded OR canonical)."""
        return bool(self.texts or self.canonical)

    @property
    def copyleft(self) -> bool:
        return self.kind == "copyleft"

    @property
    def strong_copyleft(self) -> bool:
        return self.kind == "copyleft" and self.family in _STRONG_COPYLEFT_FAMILIES

    @property
    def weak_copyleft(self) -> bool:
        return self.kind == "copyleft" and self.family in _WEAK_COPYLEFT_FAMILIES


# ---------------------------------------------------------------- classification
def classify(license_id: str) -> tuple[str, str]:
    """Return ``(kind, family)`` for a license id string.

    kind is ``copyleft`` (reciprocal — needs human review), ``permissive``,
    ``other`` (a real id we didn't map to a family), or ``unknown`` (no usable
    id). Family is a coarse bucket for the grouped counts.
    """
    lid = (license_id or "").strip().lower()
    if lid in ("", "unknown", "unknown license", "none"):
        return "unknown", "Unknown"
    for marker, fam in _COPYLEFT:
        if marker in lid:
            return "copyleft", fam
    for marker, fam in _PERMISSIVE:
        if marker in lid:
            return "permissive", fam
    return "other", "Other"


def _sniff(text: str) -> str:
    head = (text or "")[:4000].lower()
    for marker, ident in _SNIFF:
        if marker in head:
            return ident
    return ""


# --------------------------------------------------------------- metadata access
def _norm(name: str | None) -> str:
    return (name or "").strip().lower().replace("_", "-").replace(".", "-")


def _license_id_from_metadata(m) -> tuple[str, str]:
    """Resolve an id from METADATA: License-Expression -> License -> classifiers."""
    le = m.get("License-Expression")
    if le and le.strip():
        return le.strip(), "License-Expression"
    lv = m.get("License")
    # Some old wheels dump the entire license into this field — a newline or a
    # very long value is TEXT, not an identifier. Only treat a short, single-line
    # value as an id; a long dump falls through to the Trove classifiers below
    # (e.g. matplotlib ships a multi-line License field but a PSF classifier).
    # setuptools also writes literal placeholders ("UNKNOWN"/"UNLICENSED"/"None")
    # when a project sets no license — those carry no information and MUST fall
    # through to the classifiers too (e.g. primePy has License: UNKNOWN but a
    # `License :: OSI Approved :: MIT License` classifier, so it is really MIT).
    if lv:
        lv1 = lv.strip()
        if lv1.lower() not in _LICENSE_FIELD_PLACEHOLDERS \
                and "\n" not in lv1 and len(lv1) <= 80:
            return lv1, "License"
    classes = [c.split("::")[-1].strip()
               for c in (m.get_all("Classifier") or []) if c.startswith("License ::")]
    classes = [c for c in classes if c and c.lower() != "osi approved"]
    if classes:
        return "; ".join(dict.fromkeys(classes)), "classifier"
    return "", "none"


def _canonical_spdx(license_id: str) -> str | None:
    """Map a resolved license id to an SPDX id we vendor a canonical text for.

    Only SIMPLE single-license ids are mapped — a compound expression ("A AND B",
    "A OR B", "A; B") can't be reproduced with one canonical text, so it is left
    alone (compound-licensed wheels in this dep set all embed their own text).
    MIT variants with materially different text (MIT-CMU, MIT-0) are excluded.
    """
    lid = (license_id or "").strip().lower()
    if not lid:
        return None
    if " and " in lid or " or " in lid or ";" in lid or "/" in lid:
        return None
    if "apache" in lid:
        return "Apache-2.0"
    if "cmu" in lid or lid in ("mit-0", "mit no attribution"):
        return None
    if "mit" in lid:
        return "MIT"
    return None


def _load_canonical(spdx: str) -> str | None:
    fn = _CANONICAL_TEXT_FILES.get(spdx)
    if not fn:
        return None
    try:
        return (_ASSETS_LICENSES / fn).read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001 — a missing canonical text must not abort
        return None


def _author_line(m) -> str:
    """A best-effort author/copyright line from the wheel metadata."""
    a = (m.get("Author") or "").strip()
    ae = (m.get("Author-email") or "").strip()
    if a and ae and "@" in ae and "<" not in a and ae not in a:
        return f"{a} <{ae}>"
    if a:
        return a
    if ae:
        return ae
    for key in ("Maintainer", "Maintainer-email"):
        v = (m.get(key) or "").strip()
        if v:
            return v
    return ""


def _homepage(m) -> str:
    hp = m.get("Home-page")
    if hp and hp.strip():
        return hp.strip()
    purls = m.get_all("Project-URL") or []
    for pu in purls:
        label, _, url = pu.partition(",")
        if label.strip().lower() in ("homepage", "home", "home-page", "source",
                                     "repository", "documentation") and url.strip():
            return url.strip()
    if purls:
        _, _, url = purls[0].partition(",")
        return url.strip()
    return ""


def _license_texts(dist) -> list[tuple[str, str]]:
    """Verbatim license/notice texts embedded in the distribution's .dist-info.

    Scans the RECORD (``dist.files``) for files that live inside the
    ``*.dist-info`` directory and whose basename looks like a license/notice
    (covers PEP 639 ``License-File`` entries — which land under
    ``dist-info/licenses/`` — as well as legacy top-of-dist-info license files).
    Package-internal license files (e.g. a vendored ``foo/bar/LICENSE``) are
    intentionally skipped: the dist-info set is the redistribution surface.
    """
    files = dist.files or []
    picked: list = []
    for f in files:
        s = str(f)
        if ".dist-info/" not in s and ".egg-info/" not in s:
            continue
        base = f.name.lower()
        if base.endswith((".py", ".pyc", ".so", ".dylib")):
            continue
        if any(base.startswith(p) for p in _LICENSE_PREFIXES):
            picked.append(f)
    # Shallowest / alphabetically-first path first, so the primary LICENSE leads.
    picked.sort(key=lambda f: (str(f).count("/"), str(f).lower()))

    out: list[tuple[str, str]] = []
    seen_text: set[str] = set()
    for f in picked:
        try:
            raw = Path(dist.locate_file(f)).read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 — a missing/unreadable license file must not abort
            continue
        key = raw.strip()
        if not key or key in seen_text:
            continue
        seen_text.add(key)
        out.append((f.name, raw))
    return out


def _collect(dist) -> PkgLicense | None:
    """Build a record for one distribution, or None to skip (mynah itself)."""
    try:
        m = dist.metadata
        name = m["Name"]
    except Exception as exc:  # noqa: BLE001
        # A distribution with no readable METADATA — record it as a flagged
        # unknown rather than crashing the whole inventory.
        try:
            ver = dist.version
        except Exception:  # noqa: BLE001
            ver = "?"
        rec = PkgLicense(name="<unreadable metadata>", version=ver, license_id="",
                         id_source="none", note=f"metadata unreadable: {type(exc).__name__}: {exc}")
        rec.kind, rec.family = "unknown", "Unknown"
        return rec

    if _norm(name) == _SELF:
        return None

    try:
        version = dist.version
    except Exception:  # noqa: BLE001
        version = "?"

    lic_id, src = _license_id_from_metadata(m)
    texts = _license_texts(dist)

    # Recover an id from the license TEXT when metadata gave none (pyannote.*,
    # torchcodec, pytorch-metric-learning ship the text but omit the field).
    if lic_id.strip().lower() in _PLACEHOLDER_IDS and texts:
        sniffed = _sniff(texts[0][1])
        if sniffed:
            lic_id, src = sniffed, "text-sniff"

    # NOTICE COMPLETENESS: a wheel that DECLARES a permissive license but ships
    # no license file still obligates us to reproduce the permission+copyright
    # text. Fall back to the vendored canonical SPDX text (e.g. sentencepiece /
    # tokenizers → Apache-2.0; primePy → MIT) so no bundled package is shipped
    # without its license text.
    canonical: tuple[str, str] | None = None
    if not texts:
        spdx = _canonical_spdx(lic_id)
        if spdx:
            ctext = _load_canonical(spdx)
            if ctext:
                canonical = (spdx, ctext)

    rec = PkgLicense(
        name=name, version=version, license_id=lic_id, id_source=src,
        homepage=_homepage(m), author=_author_line(m), texts=texts, canonical=canonical,
    )
    rec.kind, rec.family = classify(lic_id)
    return rec


# ------------------------------------------------------------------- public API
def build_inventory() -> list[PkgLicense]:
    """Enumerate every installed distribution of the CURRENT interpreter.

    Sorted case-insensitively by name. Excludes the ``mynah`` package itself.
    Robust to individual distributions with broken/missing metadata.
    """
    records: list[PkgLicense] = []
    seen: set[str] = set()
    for dist in metadata.distributions():
        rec = _collect(dist)
        if rec is None:
            continue
        # importlib can enumerate the same dist twice (e.g. duplicate path
        # entries); de-dupe on (normalized name, version).
        key = f"{_norm(rec.name)}=={rec.version}"
        if key in seen:
            continue
        seen.add(key)
        records.append(rec)
    records.sort(key=lambda r: _norm(r.name))
    return records


def copyleft_flags(records: list[PkgLicense]) -> list[PkgLicense]:
    """All reciprocal/copyleft records (strong + weak)."""
    return [r for r in records if r.kind == "copyleft"]


def strong_copyleft_flags(records: list[PkgLicense]) -> list[PkgLicense]:
    """Strong copyleft (GPL/LGPL/AGPL/EPL/CDDL/CPL/OSL) — REVIEW REQUIRED."""
    return [r for r in records if r.strong_copyleft]


def weak_copyleft(records: list[PkgLicense]) -> list[PkgLicense]:
    """Weak/file-level reciprocal (MPL) — informational, notice-only unmodified."""
    return [r for r in records if r.weak_copyleft]


def unknown_flags(records: list[PkgLicense]) -> list[PkgLicense]:
    """Genuinely unknown: no License field value, no classifier, no inferable text."""
    return [r for r in records if r.kind == "unknown"]


def _family_counts(records: list[PkgLicense]) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for r in records:
        counts[r.family] = counts.get(r.family, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def render_summary(records: list[PkgLicense]) -> str:
    """Human-readable license inventory summary + the red-line flags."""
    lines: list[str] = []
    lines.append(f"Third-party Python dependencies inventoried: {len(records)}")
    lines.append("")
    lines.append("By license family:")
    for fam, n in _family_counts(records):
        lines.append(f"  {n:4d}  {fam}")
    lines.append("")

    # (1) STRONG COPYLEFT — the real red line.
    strong = strong_copyleft_flags(records)
    lines.append(_SUBRULE)
    if strong:
        lines.append(f"!! STRONG COPYLEFT — REVIEW REQUIRED ({len(strong)}):")
        for r in strong:
            lines.append(f"   - {r.name} {r.version}  [{r.family}]  License: {r.license_id}")
        lines.append("   GPL/LGPL/AGPL/EPL/CDDL/CPL/OSL may impose obligations beyond a notice")
        lines.append("   (source availability, reciprocity). Confirm before redistributing.")
    else:
        lines.append("Strong copyleft (GPL/LGPL/AGPL/EPL/CDDL/CPL/OSL): none found.")
    lines.append("")

    # (2) NO DETECTABLE LICENSE — the other red line.
    unknown = unknown_flags(records)
    if unknown:
        lines.append(f"!! NO DETECTABLE LICENSE — REVIEW REQUIRED ({len(unknown)}):")
        for r in unknown:
            extra = " (license text IS embedded)" if r.has_text else " (no license text either)"
            lines.append(f"   - {r.name} {r.version}{extra}")
        lines.append("   No License field value, no classifier, no inferable text — chase upstream.")
    else:
        lines.append("Packages with no detectable license: none.")
    lines.append("")

    # (3) WEAK/reciprocal (MPL) — informational, NOT a blocker.
    weak = weak_copyleft(records)
    if weak:
        lines.append(f"Note — weak/file-level reciprocal licenses ({len(weak)}, informational):")
        for r in weak:
            lines.append(f"   - {r.name} {r.version}  [{r.family}]  License: {r.license_id}")
        lines.append("   MPL-2.0 is file-level, notice-only when the files are unmodified "
                     "(as bundled).")

    # (4) DECLARED-but-no-embedded-text — carried via vendored canonical text.
    canon = [r for r in records if not r.has_text and r.canonical]
    if canon:
        lines.append("")
        lines.append(f"Note — wheel ships no LICENSE file; canonical text supplied ({len(canon)}):")
        for r in canon:
            lines.append(f"   - {r.name} {r.version}  →  canonical {r.canonical[0]} text")

    other = [r for r in records if r.kind == "other"]
    if other:
        lines.append("")
        lines.append(f"Note — license id present but family not auto-classified ({len(other)}):")
        for r in other:
            lines.append(f"   - {r.name} {r.version}  License: {r.license_id}")
    lines.append(_SUBRULE)
    return "\n".join(lines) + "\n"


HEADER = (
    "THIRD-PARTY-LICENSES — bundled Python dependencies\n"
    "\n"
    "Mynah's backend .pkg bundles a relocatable CPython interpreter with the\n"
    "Python packages below installed into it. They are redistributed under their\n"
    "respective licenses; this file reproduces each package's license/notice text\n"
    "to satisfy the reproduction requirement of MIT/BSD/Apache-style licenses (and\n"
    "to disclose any reciprocal license present).\n"
    "\n"
    "Generated by `mynah licenses thirdparty` from the interpreter's own installed\n"
    "distributions (importlib.metadata) — do not edit by hand. The app's own code\n"
    "(the `mynah` package, Apache-2.0) is excluded; see the top-level LICENSE.\n"
)


def render(records: list[PkgLicense]) -> str:
    """Render the full ``THIRD-PARTY-LICENSES.txt`` — header, summary, per-package."""
    out: list[str] = [HEADER, _RULE, "SUMMARY", _RULE, "", render_summary(records), ""]
    out.append(_RULE)
    out.append("PER-PACKAGE LICENSES")
    out.append(_RULE)
    for r in records:
        out.append("")
        out.append(_SUBRULE)
        out.append(f"{r.name}  {r.version}")
        out.append(f"License: {r.license_id or 'UNKNOWN'}   [source: {r.id_source}]")
        if r.homepage:
            out.append(f"Homepage: {r.homepage}")
        if r.note:
            out.append(f"Note: {r.note}")
        out.append(_SUBRULE)
        if r.texts:
            for fname, text in r.texts:
                out.append("")
                if len(r.texts) > 1:
                    out.append(f">>> {fname} >>>")
                out.append(text.rstrip("\n"))
        elif r.canonical:
            spdx, ctext = r.canonical
            out.append("")
            if r.author:
                out.append(f"Copyright / author (from wheel metadata): {r.author}")
            out.append(f"Note: the upstream wheel ships no LICENSE file; the canonical "
                       f"{spdx} text for the declared license "
                       f"({r.license_id or spdx}) follows.")
            out.append("")
            out.append(ctext.rstrip("\n"))
        else:
            hp = f"; homepage: {r.homepage}" if r.homepage else ""
            out.append("")
            out.append(f"license text not embedded in the wheel, and no canonical text "
                       f"available; License: {r.license_id or 'UNKNOWN'}{hp}")
        out.append("")
    out.append(_RULE)
    return "\n".join(out) + "\n"


def write(out_path) -> Path:
    """Build the inventory and write ``THIRD-PARTY-LICENSES.txt`` to ``out_path``."""
    records = build_inventory()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render(records), encoding="utf-8")
    return dest
