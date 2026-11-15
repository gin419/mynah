"""Redistribution NOTICES + vendored license texts (legal-compliance).

These tests are the guard that keeps the NOTICES output in lockstep with the
model registry: the coverage test loops over EVERY registry model, so a future
model added without license metadata (or dropped from the notices) fails here
rather than shipping a non-compliant redistribution.
"""

# Signature strings proving each vendored file is the real canonical license
# text (not an HTML error page or a truncated fetch).
APACHE_SIGNATURES = [
    "Apache License",
    "Version 2.0",
    "APPENDIX: How to apply the Apache License to your work",
]
CC_SIGNATURES = [
    "Creative Commons Attribution 4.0 International",
]


def test_notices_covers_every_registry_model():
    from mynah.models import notices, registry

    text = notices.render_notices()

    # Header is present verbatim.
    assert notices.HEADER in text

    models = registry.all_models()
    assert models, "registry is unexpectedly empty"

    for spec in models:
        # The source is the upstream repo; a Mynah-built repo (TASK-210) is
        # named beside it, not linked as if Hugging Face had it.
        hf_url = f"https://huggingface.co/{spec.upstream_repo}"
        assert hf_url in text, f"NOTICES missing source URL for {spec.id}"
        assert spec.hf_repo in text, f"NOTICES missing the repo {spec.id} ships"
        assert spec.attribution, f"registry model {spec.id} has no attribution"
        assert spec.attribution in text, f"NOTICES missing attribution for {spec.id}"
        assert spec.license_url, f"registry model {spec.id} has no license_url"
        assert spec.license_url in text, f"NOTICES missing license_url for {spec.id}"
        assert spec.license in text, f"NOTICES missing license name for {spec.id}"


def test_every_registry_license_has_a_vendored_text():
    """No registry model may cite a license we don't vendor a verbatim text for."""
    from mynah.models import notices, registry

    # This raises if any model's license is unmapped — assert it doesn't, and
    # that every mapped file actually exists on disk.
    files = notices.referenced_license_files()
    assert files, "no license files referenced by the registry"

    licenses_in_registry = {m.license for m in registry.all_models() if m.license}
    for lic in licenses_in_registry:
        assert lic in notices.LICENSE_FILES, f"license '{lic}' has no vendored text mapping"


def test_vendored_license_files_exist_and_are_the_real_texts():
    from mynah.models import notices

    apache = notices.LICENSE_DIR / "Apache-2.0.txt"
    ccby = notices.LICENSE_DIR / "CC-BY-4.0.txt"

    assert apache.is_file(), f"missing {apache}"
    assert ccby.is_file(), f"missing {ccby}"

    apache_text = apache.read_text(encoding="utf-8")
    ccby_text = ccby.read_text(encoding="utf-8")

    for sig in APACHE_SIGNATURES:
        assert sig in apache_text, f"Apache-2.0.txt missing signature: {sig!r}"
    for sig in CC_SIGNATURES:
        assert sig in ccby_text, f"CC-BY-4.0.txt missing signature: {sig!r}"

    # Guard against a truncated/HTML fetch sneaking in.
    assert len(apache_text) > 10_000, "Apache-2.0.txt looks truncated"
    assert len(ccby_text) > 10_000, "CC-BY-4.0.txt looks truncated"
    assert "<html" not in apache_text.lower(), "Apache-2.0.txt looks like HTML"
    assert "<html" not in ccby_text.lower(), "CC-BY-4.0.txt looks like HTML"


def test_write_bundle_emits_notices_and_license_texts(tmp_path):
    from mynah.models import notices

    written = notices.write_bundle(tmp_path)
    names = {p.name for p in written}

    assert "NOTICES.txt" in names
    assert "Apache-2.0.txt" in names
    assert "CC-BY-4.0.txt" in names

    for p in written:
        assert p.is_file(), f"write_bundle claimed {p} but it does not exist"

    bundled_notices = (tmp_path / "NOTICES.txt").read_text(encoding="utf-8")
    assert notices.HEADER in bundled_notices

    # The copied license texts must be byte-identical to the vendored originals.
    for fname in ("Apache-2.0.txt", "CC-BY-4.0.txt"):
        assert (tmp_path / fname).read_bytes() == (notices.LICENSE_DIR / fname).read_bytes()
