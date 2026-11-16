"""Accurate downloads: Mynah's 8-bit build first, the fp16 build as before
whenever it cannot be had (TASK-210, Gin 2026-11-15: "my app should download
it directly as the previous design", no public Hugging Face repo).

    1. The 8-bit build comes from Mynah's default mirror, whatever the source
       setting; Hugging Face is never asked for its mynah-ai/* name.
    2. If it cannot be had for any reason, the earlier fp16 build is fetched
       exactly as before: the configured source with its HF fallback.
    3. `--legacy-build` (the app's "Try HuggingFace instead?") goes straight to
       the fp16 build through the configured source.

Fakes stand in for the mirror and Hugging Face: no network.
"""
from __future__ import annotations

import hashlib
import types
from pathlib import Path

import pytest

from mynah import config as config_mod
from mynah.models import registry
from mynah.models.download import COMPLETE_MARKER, MirrorManifestError, _repo_cache_dir

DEFAULT = config_mod.DEFAULT_MIRROR_BASE_URL
CUSTOM = "https://my-own-mirror.test"
ACC = registry.get("qwen3-asr-1.7b")
Q8_KEY, FP16_KEY = "qwen3-asr-1.7b-8bit", "qwen3-asr-1.7b"
Q8_REPO, FP16_REPO = ACC.hf_repo, ACC.legacy_repos[0].hf_repo


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("MYNAH_MODEL_SOURCE", raising=False)
    monkeypatch.delenv("MYNAH_MODEL_MIRROR", raising=False)
    return tmp_path


class World:
    """The mirrors and Hugging Face as the download code sees them."""

    def __init__(self, monkeypatch, *, mirrors: dict[str, set[str] | None],
                 hf_up: bool = True):
        from mynah import models

        self.mirrors = mirrors  # base -> keys it serves, or None: unreachable
        self.hf_up = hf_up
        self.calls: list[tuple[str, str, str]] = []
        monkeypatch.setattr(models, "download_from_mirror", self.mirror)
        monkeypatch.setattr(models, "download", self.hf)

    def mirror(self, spec, base, hf, **_kw):
        self.calls.append(("mirror", base, spec.manifest_key))
        keys = self.mirrors.get(base)
        if keys is None:
            raise MirrorManifestError(f"cannot read mirror manifest ({base}/manifest.json)")
        if spec.manifest_key not in keys:
            from mynah.models import MirrorUnlistedError
            raise MirrorUnlistedError(f"'{spec.id}' ('{spec.manifest_key}') not found in mirror manifest")
        if spec.mirror_only:
            # Mynah's build lands whole, as a real mirror download leaves it:
            # the smoke test that follows (stubbed to pass) needs it on disk.
            _whole(hf, spec.hf_repo, spec.approx_bytes)
        return f"{hf}/{spec.hf_repo}"

    def hf(self, spec, hf, token=None):
        assert not spec.mirror_only and not spec.hf_repo.startswith("mynah-ai/"), \
            "Hugging Face must never be asked for the mirror-only repo"
        self.calls.append(("hf", "", spec.hf_repo))
        if not self.hf_up:
            raise TimeoutError("HF read timed out")
        return f"{hf}/{spec.hf_repo}"


def _whole(hf: Path, repo: str, size: int) -> Path:
    cdir = _repo_cache_dir(hf, repo)
    blob = cdir / "blobs" / hashlib.sha256(repo.encode()).hexdigest()
    blob.parent.mkdir(parents=True, exist_ok=True)
    with open(blob, "wb") as f:
        f.truncate(size)
    snap = cdir / "snapshots" / "rev1"
    snap.mkdir(parents=True, exist_ok=True)
    if not (snap / "model.safetensors").is_symlink():
        (snap / "model.safetensors").symlink_to(Path("..", "..", "blobs", blob.name))
    (cdir / "refs").mkdir(exist_ok=True)
    (cdir / "refs" / "main").write_text("rev1")
    (cdir / COMPLETE_MARKER).write_text("")
    return cdir


def _run(monkeypatch, *, source: str | None, mirror: str | None = None,
         no_fallback: bool = False, legacy_build: bool = False) -> int:
    from mynah import cli

    if source:
        monkeypatch.setenv("MYNAH_MODEL_SOURCE", source)
    if mirror:
        monkeypatch.setenv("MYNAH_MODEL_MIRROR", mirror)
    return cli.cmd_models(types.SimpleNamespace(
        models_cmd="download", id="qwen3-asr-1.7b", role=None, all=False,
        no_fallback=no_fallback, legacy_build=legacy_build))


# ------------------------------------------------------------- the 8-bit build
@pytest.mark.parametrize("source,mirror", [("mirror", DEFAULT), ("official", None),
                                           ("mirror", CUSTOM)])
def test_8bit_build_comes_from_mynahs_mirror_whatever_the_source(home, monkeypatch,
                                                                source, mirror):
    w = World(monkeypatch, mirrors={DEFAULT: {Q8_KEY, FP16_KEY}, CUSTOM: {FP16_KEY}})
    assert _run(monkeypatch, source=source, mirror=mirror) == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY)]


# ------------------------------------------- fallback: the fp16 build as before
def test_key_missing_on_mynahs_mirror_gets_fp16_from_it(home, monkeypatch):
    # Today's live mirror: the 8-bit tarball is not uploaded yet.
    w = World(monkeypatch, mirrors={DEFAULT: {FP16_KEY}})
    assert _run(monkeypatch, source="mirror", mirror=DEFAULT, no_fallback=True) == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY), ("mirror", DEFAULT, FP16_KEY)]


def test_mirror_unreachable_falls_back_to_hf_fp16_without_asking_it_twice(home, monkeypatch):
    w = World(monkeypatch, mirrors={DEFAULT: None})
    assert _run(monkeypatch, source="mirror", mirror=DEFAULT) == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY), ("hf", "", FP16_REPO)]


def test_mirror_unreachable_with_no_fallback_leaves_hf_to_the_app(home, monkeypatch, capsys):
    w = World(monkeypatch, mirrors={DEFAULT: None})
    assert _run(monkeypatch, source="mirror", mirror=DEFAULT, no_fallback=True) == 1
    assert w.calls == [("mirror", DEFAULT, Q8_KEY)]
    assert "cannot read mirror manifest" in capsys.readouterr().err


def test_custom_mirror_without_the_8bit_key_gets_fp16_from_it(home, monkeypatch):
    w = World(monkeypatch, mirrors={DEFAULT: {FP16_KEY}, CUSTOM: {FP16_KEY}})
    assert _run(monkeypatch, source="mirror", mirror=CUSTOM, no_fallback=True) == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY), ("mirror", CUSTOM, FP16_KEY)]


def test_custom_mirror_user_with_mynahs_mirror_down_still_gets_fp16(home, monkeypatch):
    # A self-hosted mirror often means Mynah's is out of reach: the user's own
    # mirror is still asked for the fp16 build.
    w = World(monkeypatch, mirrors={DEFAULT: None, CUSTOM: {FP16_KEY}})
    assert _run(monkeypatch, source="mirror", mirror=CUSTOM, no_fallback=True) == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY), ("mirror", CUSTOM, FP16_KEY)]


def test_custom_mirror_without_either_falls_back_to_hf_fp16(home, monkeypatch):
    w = World(monkeypatch, mirrors={DEFAULT: set(), CUSTOM: set()})
    assert _run(monkeypatch, source="mirror", mirror=CUSTOM) == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY), ("mirror", CUSTOM, FP16_KEY),
                       ("hf", "", FP16_REPO)]


def test_official_source_falls_back_to_hf_fp16(home, monkeypatch):
    w = World(monkeypatch, mirrors={DEFAULT: {FP16_KEY}})
    assert _run(monkeypatch, source="official") == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY), ("hf", "", FP16_REPO)]


def test_no_source_set_behaves_as_official(home, monkeypatch):
    w = World(monkeypatch, mirrors={DEFAULT: None})
    assert _run(monkeypatch, source=None) == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY), ("hf", "", FP16_REPO)]


def test_any_failure_of_the_8bit_build_falls_back(home, monkeypatch):
    from mynah import models

    w = World(monkeypatch, mirrors={DEFAULT: {FP16_KEY}})

    def disk_full(spec, base, hf, **kw):
        if spec.mirror_only:
            raise OSError(28, "No space left on device")
        return w.mirror(spec, base, hf, **kw)

    monkeypatch.setattr(models, "download_from_mirror", disk_full)
    assert _run(monkeypatch, source="mirror", mirror=DEFAULT) == 0
    assert w.calls == [("mirror", DEFAULT, FP16_KEY)]


def test_everything_down_names_both_sources(home, monkeypatch, capsys):
    w = World(monkeypatch, mirrors={DEFAULT: None, CUSTOM: None}, hf_up=False)
    assert _run(monkeypatch, source="mirror", mirror=CUSTOM) == 1
    err = capsys.readouterr().err
    assert "both download sources failed" in err and FP16_REPO in err
    assert ("hf", "", FP16_REPO) in w.calls


def test_fallback_drops_the_partial_8bit_tarball(home, monkeypatch):
    hf = Path(home / "hf")
    staging = _repo_cache_dir(hf, Q8_REPO).parent / (
        _repo_cache_dir(hf, Q8_REPO).name + ".incomplete.tar.gz")
    staging.parent.mkdir(parents=True)
    staging.write_bytes(b"x" * 1000)
    World(monkeypatch, mirrors={DEFAULT: {FP16_KEY}})
    assert _run(monkeypatch, source="mirror", mirror=DEFAULT) == 0
    assert not staging.exists()


def _whole_fp16(hf: Path) -> None:
    cdir = _repo_cache_dir(hf, FP16_REPO)
    blob = cdir / "blobs" / hashlib.sha256(b"w").hexdigest()
    blob.parent.mkdir(parents=True)
    with open(blob, "wb") as f:
        f.truncate(ACC.legacy_repos[0].approx_bytes)  # sparse
    snap = cdir / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").symlink_to(Path("..", "..", "blobs", blob.name))
    (cdir / "refs").mkdir()
    (cdir / "refs" / "main").write_text("rev1")
    (cdir / COMPLETE_MARKER).write_text("")


def test_upgrade_failure_with_fp16_whole_keeps_the_partial_tarball(home, monkeypatch):
    # The background upgrade on a flaky link: fp16 is whole and needs no room,
    # so the partial 8-bit tarball stays and the next day's try resumes it
    # instead of pulling all 2 GB again (TASK-210 review round 3).
    from mynah import models

    hf = Path(home / "hf")
    _whole_fp16(hf)
    staging = _repo_cache_dir(hf, Q8_REPO).parent / (
        _repo_cache_dir(hf, Q8_REPO).name + ".incomplete.tar.gz")
    staging.write_bytes(b"x" * 1000)
    w = World(monkeypatch, mirrors={DEFAULT: {Q8_KEY, FP16_KEY}})

    def link_drops(spec, base, hf_home, **kw):
        w.calls.append(("mirror", base, spec.manifest_key))
        from mynah.models import MirrorError
        raise MirrorError("mirror download failed after 6 attempts")

    monkeypatch.setattr(models, "download_from_mirror", link_drops)
    assert _run(monkeypatch, source="mirror", mirror=DEFAULT) == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY)]
    assert staging.exists() and staging.stat().st_size == 1000


@pytest.mark.parametrize("mirrors,outcome", [
    ({DEFAULT: {FP16_KEY}}, True),          # tarball not uploaded yet
    ({DEFAULT: None}, True),                # manifest will not load
    ("link_drops", False),                  # a real try that failed part way
])
def test_kept_fp16_says_when_nothing_was_fetched(home, monkeypatch, capsys, mirrors, outcome):
    # TASK-210 review: the app's background upgrade must not count "Mynah's
    # build is not on the mirror" towards giving up on it.
    from mynah import cli, models

    _whole_fp16(Path(home / "hf"))
    if mirrors == "link_drops":
        World(monkeypatch, mirrors={DEFAULT: {Q8_KEY, FP16_KEY}})

        def link_drops(spec, base, hf_home, **kw):
            raise models.MirrorError("mirror download failed after 6 attempts")

        monkeypatch.setattr(models, "download_from_mirror", link_drops)
    else:
        World(monkeypatch, mirrors=mirrors)
    assert _run(monkeypatch, source="mirror", mirror=DEFAULT) == 0
    assert (cli.OUTCOME_NOT_ON_MIRROR in capsys.readouterr().out) is outcome


def test_fp16_already_on_disk_is_kept_not_refetched(home, monkeypatch, capsys):
    hf = Path(home / "hf")
    cdir = _repo_cache_dir(hf, FP16_REPO)
    blob = cdir / "blobs" / hashlib.sha256(b"w").hexdigest()
    blob.parent.mkdir(parents=True)
    with open(blob, "wb") as f:
        f.truncate(ACC.legacy_repos[0].approx_bytes)  # sparse
    snap = cdir / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").symlink_to(Path("..", "..", "blobs", blob.name))
    (cdir / "refs").mkdir()
    (cdir / "refs" / "main").write_text("rev1")
    (cdir / COMPLETE_MARKER).write_text("")

    w = World(monkeypatch, mirrors={DEFAULT: {FP16_KEY}})
    assert _run(monkeypatch, source="mirror", mirror=DEFAULT) == 0
    assert w.calls == [("mirror", DEFAULT, Q8_KEY)]
    assert "keeping the earlier build" in capsys.readouterr().err


# ------------------------------------------------------------- --legacy-build
def test_legacy_build_with_official_source_is_a_plain_hf_fp16_download(home, monkeypatch):
    # What the app's "Try HuggingFace instead?" runs: it must reach HF for real.
    w = World(monkeypatch, mirrors={DEFAULT: {Q8_KEY, FP16_KEY}})
    assert _run(monkeypatch, source="official", legacy_build=True) == 0
    assert w.calls == [("hf", "", FP16_REPO)]


def test_legacy_build_with_mirror_source_uses_the_users_chain(home, monkeypatch):
    w = World(monkeypatch, mirrors={DEFAULT: {Q8_KEY}, CUSTOM: set()})
    assert _run(monkeypatch, source="mirror", mirror=CUSTOM, legacy_build=True) == 0
    assert w.calls == [("mirror", CUSTOM, FP16_KEY), ("hf", "", FP16_REPO)]


def test_legacy_build_leaves_other_models_alone(home, monkeypatch):
    from mynah import cli

    w = World(monkeypatch, mirrors={})
    monkeypatch.setenv("MYNAH_MODEL_SOURCE", "official")
    rc = cli.cmd_models(types.SimpleNamespace(
        models_cmd="download", id="qwen3-asr-0.6b", role=None, all=False,
        no_fallback=False, legacy_build=True))
    assert rc == 0
    assert w.calls == [("hf", "", "Qwen/Qwen3-ASR-0.6B")]


def test_legacy_build_flag_parses():
    from mynah import cli

    ns = cli.build_parser().parse_args(["models", "download", "qwen3-asr-1.7b",
                                        "--legacy-build", "--no-fallback"])
    assert ns.legacy_build and ns.no_fallback
