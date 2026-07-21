"""THIRD-PARTY-LICENSES generator for the bundled Python deps (legal-compliance).

The backend .pkg redistributes a relocatable interpreter with every runtime
dependency installed into it, so each wheel's own notice obligation attaches.
These tests run the generator against THIS interpreter's environment — under
`uv run pytest` that is the repo .venv, which has the same deps as the pkg
(`uv sync --extra diarize`) — and assert the output actually covers the heavy
redistributed wheels, embeds real license text, and that the audit correctly
classifies permissive vs reciprocal/copyleft vs unknown.
"""

from mynah import licenses


def _norm(n: str) -> str:
    return n.strip().lower().replace("_", "-").replace(".", "-")


def test_inventory_covers_core_redistributed_packages():
    records = licenses.build_inventory()
    assert records, "inventory is unexpectedly empty"

    names = {_norm(r.name) for r in records}
    for want in ("torch", "pyannote-audio", "numpy", "scikit-learn", "certifi"):
        assert want in names, f"inventory missing {want}"

    # The app's own package must never be self-reported.
    assert "mynah" not in names

    # Every record carries a name + version.
    for r in records:
        assert r.name and r.version, f"record missing name/version: {r}"


def test_render_has_header_and_verbatim_license_text():
    records = licenses.build_inventory()
    text = licenses.render(records)

    assert "THIRD-PARTY-LICENSES" in text
    assert licenses.HEADER.splitlines()[0] in text

    # A permissive package that embeds its text -> the verbatim body is present.
    # torch ships a BSD-style LICENSE; numpy/torch bodies contain this clause.
    assert "Redistribution and use in source and binary forms" in text
    # An MIT body is embedded too (many deps, incl. the pyannote family).
    assert "Permission is hereby granted, free of charge" in text

    # Every package appears as a block header "name  version".
    for r in records:
        assert f"{r.name}  {r.version}" in text, f"no block for {r.name}"


def test_torch_block_embeds_its_actual_license_text():
    records = licenses.build_inventory()
    torch = next((r for r in records if _norm(r.name) == "torch"), None)
    assert torch is not None, "torch not installed in this environment"
    assert torch.has_text, "torch LICENSE text was not captured from its dist-info"
    joined = "\n".join(t for _, t in torch.texts)
    assert "Redistribution and use in source and binary forms" in joined
    assert licenses.classify(torch.license_id)[0] == "permissive"


def test_classify_families():
    # Known-permissive ids are permissive and NOT flagged copyleft.
    for pid in ("MIT", "MIT License", "BSD-3-Clause", "BSD License",
                "Apache-2.0", "Apache Software License", "ISC License",
                "Python Software Foundation License"):
        kind, _ = licenses.classify(pid)
        assert kind == "permissive", f"{pid!r} should be permissive, got {kind}"

    # Reciprocal / copyleft families are flagged copyleft (strong + weak).
    for pid, fam in (("MPL-2.0", "MPL"), ("MPL-2.0 AND MIT", "MPL"),
                     ("GPL-3.0-only", "GPL"), ("LGPL-2.1", "LGPL"),
                     ("AGPL-3.0", "AGPL"), ("EPL-2.0", "EPL")):
        kind, family = licenses.classify(pid)
        assert kind == "copyleft", f"{pid!r} should be copyleft, got {kind}"
        assert family == fam, f"{pid!r} family {family} != {fam}"

    # Empty / UNKNOWN -> unknown.
    for pid in ("", "UNKNOWN", "unknown", None):
        assert licenses.classify(pid)[0] == "unknown"


def test_primepy_resolves_to_mit_not_unknown():
    """primePy's License field is the setuptools placeholder 'UNKNOWN', but its
    Trove classifier declares MIT — the resolver must fall through to it."""
    records = licenses.build_inventory()
    prime = next((r for r in records if _norm(r.name) == "primepy"), None)
    if prime is None:
        import pytest
        pytest.skip("primePy not installed in this environment")
    assert prime.kind == "permissive", f"primePy classified {prime.kind}, expected permissive"
    assert licenses.classify(prime.license_id)[1] == "MIT"
    assert prime not in licenses.unknown_flags(records)
    # Having no embedded LICENSE, it must still carry the canonical MIT text.
    assert prime.canonical and prime.canonical[0] == "MIT"


def test_no_unknown_licenses_in_venv():
    """Against this .venv (== the pkg dep set), nothing should be un-licensed."""
    records = licenses.build_inventory()
    unknown = licenses.unknown_flags(records)
    assert unknown == [], f"unexpected no-license packages: {[r.name for r in unknown]}"


def test_declared_but_no_embedded_text_still_carries_license_text():
    """sentencepiece/tokenizers (Apache) & primePy (MIT) ship no LICENSE file —
    the rendered block must still reproduce the actual license text."""
    records = licenses.build_inventory()
    text = licenses.render(records)

    no_text = [r for r in records if not r.has_text]
    assert no_text, "expected at least one package with no embedded license text"
    covered = [r for r in no_text if r.canonical]
    assert covered, "no declared-but-no-text package got a canonical text"

    for r in covered:
        assert r.canonical[0] in ("MIT", "Apache-2.0")
        # The block for this package must contain the canonical body verbatim.
        blob = text.split(f"{r.name}  {r.version}", 1)[1][:20000]
        if r.canonical[0] == "MIT":
            assert "Permission is hereby granted, free of charge" in blob
        else:
            assert "Apache License" in blob and "Version 2.0" in blob
        assert "upstream wheel ships no LICENSE file" in blob


def test_mpl_is_weak_informational_not_a_strong_flag():
    """certifi/tqdm are MPL-2.0 — weak/notice-only, must NOT be a strong-copyleft
    blocker, but should surface as an informational note."""
    records = licenses.build_inventory()
    strong = {_norm(r.name) for r in licenses.strong_copyleft_flags(records)}
    weak = {_norm(r.name) for r in licenses.weak_copyleft(records)}

    assert "certifi" in weak, "certifi (MPL-2.0) should be weak/informational"
    assert "certifi" not in strong, "certifi must NOT be flagged strong copyleft"
    assert "torch" not in strong and "numpy" not in strong

    summary = licenses.render_summary(records)
    assert "By license family:" in summary
    assert "Strong copyleft" in summary          # section present (reports none)
    if weak:
        assert "weak/file-level reciprocal" in summary


def test_unknown_license_packages_have_no_text_at_all():
    """A package flagged 'no detectable license' lacks an id, embedded text, AND
    a canonical fallback — otherwise it would have been resolved/covered."""
    records = licenses.build_inventory()
    for r in licenses.unknown_flags(records):
        assert not r.has_any_license_text, (
            f"{r.name} is flagged unknown but has license text available — it "
            f"should have been resolved to a real license id"
        )


def test_write_emits_nontrivial_file_covering_heavy_wheels(tmp_path):
    dest = licenses.write(tmp_path / "THIRD-PARTY-LICENSES.txt")
    assert dest.is_file()
    body = dest.read_text(encoding="utf-8")
    # Non-trivial: the real inventory with embedded texts is hundreds of KB.
    assert len(body) > 50_000, f"generated file looks trivial ({len(body)} bytes)"
    for pkg in ("torch", "pyannote", "numpy"):
        assert pkg in body, f"generated file missing {pkg}"
