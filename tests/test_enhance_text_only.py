"""TASK-214: the Enhance model is Mynah's text-only repack of
lmstudio-community/Qwen3.5-4B-MLX-4bit (vision tower left out, every other
tensor copied byte for byte), served from Mynah's mirror only, with the
upstream checkpoint as its earlier build (the TASK-210 design).

Covered here: the registry entry and NOTICES (AC #4), an install holding only
the upstream cache (AC #5), the download order and fallback, the smoke test for
an mlx-lm build, the engine answering to every name of the model, and
scripts/repack_enhance.py on a tiny synthetic checkpoint. No network, no
weights.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

from mynah import config as config_mod
from mynah.config import Config, InstanceCfg
from mynah.models import mark_proven, registry, smoke
from mynah.models.download import COMPLETE_MARKER, _repo_cache_dir

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = config_mod.DEFAULT_MIRROR_BASE_URL
ENH = registry.get("qwen3.5-4b")
TEXT_REPO = ENH.hf_repo
UP_REPO = ENH.legacy_repos[0].hf_repo
TEXT_KEY, UP_KEY = "qwen3.5-4b-text", "qwen3.5-4b"
# Measured 2026-11-19 on the repack of snapshot c43ee1d6.
REAL_TEXT_SNAPSHOT_BYTES = 2_393_983_520
REAL_UPSTREAM_SNAPSHOT_BYTES = 3_061_139_393


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("MYNAH_MODEL_SOURCE", raising=False)
    monkeypatch.delenv("MYNAH_MODEL_MIRROR", raising=False)
    return tmp_path / "hf"


def _whole(hf: Path, repo: str, size: int) -> Path:
    """A finished HF cache dir for `repo` holding a sparse `size`-byte blob."""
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


def _upstream_only(hf: Path) -> None:
    _whole(hf, UP_REPO, REAL_UPSTREAM_SNAPSHOT_BYTES)


# ------------------------------------------------------------- AC #4 registry
def test_registry_names_the_text_only_repo_as_a_mirror_only_build():
    assert TEXT_REPO == "mynah-ai/Qwen3.5-4B-MLX-4bit-text"
    assert ENH.mirror_only and ENH.manifest_key == TEXT_KEY
    assert ENH.upstream_repo == UP_REPO == "lmstudio-community/Qwen3.5-4B-MLX-4bit"
    assert ENH.engine == "mlxlm" and ENH.role == "enhance" and ENH.quant == "4bit"
    old = ENH.legacy_repos[0]
    assert old.hf_repo == UP_REPO and old.quant == "4bit"


def test_approx_bytes_are_at_least_the_real_downloads():
    # The unpacked snapshot is larger than its tarball, so it bounds both.
    assert ENH.approx_bytes >= REAL_TEXT_SNAPSHOT_BYTES
    assert ENH.approx_bytes < REAL_UPSTREAM_SNAPSHOT_BYTES, "smaller than before"
    assert ENH.legacy_repos[0].approx_bytes >= REAL_UPSTREAM_SNAPSHOT_BYTES


def test_notices_say_mynah_removed_the_vision_weights():
    from mynah.models import notices

    text = notices.render_notices()
    block = text.split("qwen3.5-4b  (enhance)", 1)[1].split("-" * 74, 1)[0]
    assert f"Source:        https://huggingface.co/{UP_REPO}" in block
    assert f"Mynah build:   {TEXT_REPO} (distributed from Mynah's model mirror)" in block
    assert "MODIFIED BY MYNAH" in block and "vision tower" in block
    assert "removed" in block and "byte for byte" in block
    assert registry.QWEN35_REVISION[:7] in block
    assert f"Earlier build: https://huggingface.co/{UP_REPO}" in block
    assert "text-only repack by Mynah" in ENH.attribution


def test_a_new_config_pins_the_upstream_name_the_engine_always_answers_to(tmp_path,
                                                                          monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    config_mod.init()
    assert config_mod.load().cleanup.model == UP_REPO


def test_probe_hf_defaults_to_a_repo_hugging_face_has():
    import inspect

    from mynah import cli

    src = inspect.getsource(cli)
    assert 'registry.get("qwen3.5-4b").upstream_repo' in src


# ------------------------------------------- AC #5 an install with only upstream
def _row(hf: Path) -> dict:
    from mynah import appapi

    return next(m for m in appapi.models_report()["models"] if m["id"] == "qwen3.5-4b")


def test_upstream_cache_alone_still_reads_present_and_offers_the_repack(home):
    _upstream_only(home)
    from mynah.models import status

    st = status(ENH, home)
    assert st.present and st.serving_repo == UP_REPO and st.legacy_repo == UP_REPO
    row = _row(home)
    assert row["present"] and row["upgrade_available"] and row["mirror_only"]
    assert row["hf_download_repo"] == UP_REPO
    assert row["legacy_approx_bytes"] == ENH.legacy_repos[0].approx_bytes
    assert row["legacy_on_disk_bytes"] >= REAL_UPSTREAM_SNAPSHOT_BYTES


def _enhance_instance(monkeypatch, tmp_path, hf: Path):
    from mynah.supervisor.instance import ServeInstance

    seen = {}

    class _Proc:
        pid = 4242

        def poll(self):
            return None

    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    cfg = Config(instances=[InstanceCfg(role="enhance", engine="mlxlm",
                                        model="qwen3.5-4b", port=8767)])
    monkeypatch.setattr(cfg, "hf_home", lambda: hf)
    si = ServeInstance(cfg, cfg.instances[0])

    def serve(spec, **_kw):
        seen["spec"] = spec
        return _Proc()

    monkeypatch.setattr(si.backend, "serve", serve)
    return si, seen


def test_the_engine_runs_on_the_upstream_cache_until_the_repack_is_proven(
        home, monkeypatch, tmp_path):
    _upstream_only(home)
    si, seen = _enhance_instance(monkeypatch, tmp_path, home)
    si.start()
    si._log_fh.close()
    assert seen["spec"].model_repo == UP_REPO and si.state.model_repo == UP_REPO
    # Whole but untested on this Mac: still the upstream checkpoint.
    _whole(home, TEXT_REPO, REAL_TEXT_SNAPSHOT_BYTES)
    si.start()
    si._log_fh.close()
    assert seen["spec"].model_repo == UP_REPO
    mark_proven(ENH, home)
    si.start()
    si._log_fh.close()
    assert seen["spec"].model_repo == TEXT_REPO
    assert seen["spec"].env["HF_HUB_OFFLINE"] == "1"


def test_the_engine_is_told_every_name_of_its_model(home, monkeypatch, tmp_path):
    _upstream_only(home)
    si, seen = _enhance_instance(monkeypatch, tmp_path, home)
    si.start()
    si._log_fh.close()
    names = seen["spec"].env["MYNAH_LLM_MODEL_ALIASES"].split(",")
    assert set(names) == {TEXT_REPO, UP_REPO}


def test_speech_engines_get_no_alias_list(monkeypatch, tmp_path):
    from mynah.supervisor.instance import ServeInstance

    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    cfg = Config(instances=[InstanceCfg(role="dictation", model="qwen3-asr-0.6b", port=8765)])
    monkeypatch.setattr(cfg, "hf_home", lambda: tmp_path / "hf")
    si = ServeInstance(cfg, cfg.instances[0])
    seen = {}
    monkeypatch.setattr(si.backend, "serve",
                        lambda spec, **kw: seen.setdefault("spec", spec) and
                        types.SimpleNamespace(pid=1, poll=lambda: None))
    si.start()
    si._log_fh.close()
    assert "MYNAH_LLM_MODEL_ALIASES" not in seen["spec"].env


# ----------------------------------------------------------- download order
class World:
    """Mynah's mirror and Hugging Face as the download code sees them."""

    def __init__(self, monkeypatch, *, keys: set[str] | None, hf_up: bool = True):
        from mynah import models

        self.keys, self.hf_up, self.calls = keys, hf_up, []
        monkeypatch.setattr(models, "download_from_mirror", self.mirror)
        monkeypatch.setattr(models, "download", self.hf)

    def mirror(self, spec, base, hf, **_kw):
        from mynah.models import MirrorManifestError, MirrorUnlistedError

        self.calls.append(("mirror", base, spec.manifest_key))
        if self.keys is None:
            raise MirrorManifestError("cannot read mirror manifest")
        if spec.manifest_key not in self.keys:
            raise MirrorUnlistedError(f"'{spec.manifest_key}' not found in mirror manifest")
        _whole(hf, spec.hf_repo, spec.approx_bytes)
        return str(_repo_cache_dir(hf, spec.hf_repo))

    def hf(self, spec, hf, token=None):
        assert not spec.hf_repo.startswith("mynah-ai/"), "HF is never asked for the repack"
        self.calls.append(("hf", "", spec.hf_repo))
        if not self.hf_up:
            raise TimeoutError("HF read timed out")
        _whole(hf, spec.hf_repo, spec.approx_bytes)
        return str(_repo_cache_dir(hf, spec.hf_repo))


def _download(monkeypatch, *, source: str | None = None, legacy_build: bool = False) -> int:
    from mynah import cli

    if source:
        monkeypatch.setenv("MYNAH_MODEL_SOURCE", source)
    return cli.cmd_models(types.SimpleNamespace(
        models_cmd="download", id="qwen3.5-4b", role=None, all=False,
        no_fallback=False, legacy_build=legacy_build))


@pytest.mark.parametrize("source", [None, "official", "mirror"])
def test_a_fresh_install_gets_the_repack_from_mynahs_mirror(home, monkeypatch, source):
    w = World(monkeypatch, keys={TEXT_KEY, UP_KEY})
    assert _download(monkeypatch, source=source) == 0
    assert w.calls == [("mirror", DEFAULT, TEXT_KEY)]
    from mynah.models import status
    assert status(ENH, home).serving_repo == TEXT_REPO


def test_a_mirror_without_the_repack_gives_the_upstream_checkpoint(home, monkeypatch):
    w = World(monkeypatch, keys={UP_KEY})
    assert _download(monkeypatch, source="official") == 0
    assert w.calls == [("mirror", DEFAULT, TEXT_KEY), ("hf", "", UP_REPO)]
    from mynah.models import status
    assert status(ENH, home).serving_repo == UP_REPO


def test_upgrade_deletes_the_upstream_cache_only_after_the_repack_passes(home, monkeypatch,
                                                                        capsys):
    _upstream_only(home)
    World(monkeypatch, keys={TEXT_KEY, UP_KEY})
    assert _download(monkeypatch) == 0
    assert not _repo_cache_dir(home, UP_REPO).exists()
    row = _row(home)
    assert row["present"] and not row["upgrade_available"] and row["legacy_on_disk_bytes"] == 0


def test_a_repack_that_fails_its_test_keeps_the_upstream_cache(home, monkeypatch, capsys):
    from mynah import cli

    _upstream_only(home)
    World(monkeypatch, keys={TEXT_KEY, UP_KEY})
    monkeypatch.setattr(smoke, "run", lambda spec, hf, **kw: smoke.SmokeResult(
        False, "test process exited with status 1: ValueError: boom"))
    assert _download(monkeypatch) == 0
    assert cli.OUTCOME_FAILED_ON_THIS_MAC in capsys.readouterr().out
    assert _repo_cache_dir(home, UP_REPO).exists()
    assert not _repo_cache_dir(home, TEXT_REPO).exists()
    assert _row(home)["upgrade_available"]


def test_try_hugging_face_instead_fetches_the_upstream_checkpoint(home, monkeypatch):
    w = World(monkeypatch, keys={TEXT_KEY, UP_KEY})
    assert _download(monkeypatch, source="official", legacy_build=True) == 0
    assert w.calls == [("hf", "", UP_REPO)]


# ------------------------------------------------------- smoke test (mlx-lm)
@pytest.mark.real_smoke
def test_the_enhance_build_is_tested_with_the_llm_child():
    cmd = smoke._llm_child_cmd(TEXT_REPO)
    assert cmd[1:3] == ["-m", "mynah._smoke_llm"]
    assert cmd[cmd.index("--model") + 1] == TEXT_REPO
    assert cmd[cmd.index("--sentence") + 1] == smoke.LLM_SENTENCE
    assert smoke.is_llm(ENH) and not smoke.is_llm(registry.get("qwen3-asr-1.7b"))
    assert smoke.describe(ENH) == "a short answer"


def _fake_llm_child(monkeypatch, payload: dict, rc: int = 0) -> None:
    body = (f"import json,sys; print({smoke.RESULT_PREFIX!r} + json.dumps({payload!r})); "
            f"sys.exit({rc})")
    monkeypatch.setattr(smoke, "_llm_child_cmd", lambda repo: [sys.executable, "-c", body])
    monkeypatch.setattr(smoke, "_child_cmd", lambda *a: pytest.fail("speech child used"))


@pytest.mark.real_smoke
def test_runner_passes_when_the_model_repeats_the_sentence(tmp_path, monkeypatch):
    _fake_llm_child(monkeypatch, {"text": smoke.LLM_SENTENCE})
    res = smoke.run(ENH, tmp_path)
    assert res.ok and res.similarity == 1.0 and "repeated the test sentence" in res.detail


@pytest.mark.real_smoke
@pytest.mark.parametrize("text", ["", "OK.", "I'm sorry, I can't help with that request.",
                                  smoke.EXPECTED_TEXT])
def test_runner_fails_on_empty_or_unrelated_answers(tmp_path, monkeypatch, text):
    _fake_llm_child(monkeypatch, {"text": text})
    res = smoke.run(ENH, tmp_path)
    assert not res.ok and "test sentence" in res.detail


@pytest.mark.real_smoke
def test_runner_fails_when_the_llm_child_errors(tmp_path, monkeypatch):
    _fake_llm_child(monkeypatch, {"error": "LocalEntryNotFoundError: nope"}, rc=1)
    res = smoke.run(ENH, tmp_path)
    assert not res.ok and "status 1" in res.detail and "LocalEntryNotFoundError" in res.detail


def test_the_llm_child_asks_greedily_with_thinking_off(monkeypatch, capsys):
    import mlx_lm
    import mlx_lm.sample_utils as su

    from mynah import _smoke_llm

    seen = {}

    class Tok:
        def apply_chat_template(self, messages, **kw):
            seen["messages"], seen["template_kw"] = messages, kw
            return "PROMPT"

    monkeypatch.setattr(mlx_lm, "load", lambda repo: (seen.setdefault("repo", repo), Tok()))
    monkeypatch.setattr(su, "make_sampler", lambda temp, **kw: ("sampler", temp))

    def generate(model, tok, prompt, **kw):
        seen["prompt"], seen["gen_kw"] = prompt, kw
        return seen["messages"][-1]["content"]

    monkeypatch.setattr(mlx_lm, "generate", generate)
    assert _smoke_llm.main(["--model", TEXT_REPO, "--sentence", smoke.LLM_SENTENCE]) == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(line[len(smoke.RESULT_PREFIX):])["text"] == smoke.LLM_SENTENCE
    assert seen["repo"] == TEXT_REPO
    assert seen["template_kw"]["enable_thinking"] is False
    assert seen["gen_kw"]["sampler"] == ("sampler", 0.0)


# ------------------------------------------------- the engine's model aliases
def test_aliases_parse_in_order_without_blanks_or_repeats():
    from mynah._llm_serve import parse_aliases

    assert parse_aliases(" a/b, ,c/d,a/b,default_model ") == ["a/b", "c/d"]
    assert parse_aliases(None) == [] and parse_aliases("") == []


def test_an_alias_resolves_to_the_started_model_without_a_reload(monkeypatch):
    from mlx_lm import server

    from mynah import _llm_serve

    # Registered first so monkeypatch puts the real __init__ back afterwards,
    # whatever install_model_aliases wraps.
    monkeypatch.setattr(server.ModelProvider, "__init__", server.ModelProvider.__init__)
    loads = []

    def fake_init(self, cli_args):
        self.cli_args, self.model_key = cli_args, None
        self.model = self.tokenizer = None
        self._model_map = {"default_model": cli_args.model}
        self._adapter_map = {"default_model": None}
        self._draft_model_map = {"default_model": None}

    monkeypatch.setattr(server.ModelProvider, "__init__", fake_init)
    monkeypatch.setattr(server.ModelProvider, "_load",
                        lambda self, *key: (loads.append(key), setattr(self, "model_key", key)))
    assert _llm_serve.install_model_aliases([TEXT_REPO, UP_REPO])
    p = server.ModelProvider(types.SimpleNamespace(model=TEXT_REPO))
    p.load("default_model", None, "default_model")
    p.load(UP_REPO, None, "default_model")
    p.load(TEXT_REPO, None, "default_model")
    assert loads == [(TEXT_REPO, None, None)], "one load, the started model"
    # Aliases alone leave other names to upstream; install_model_guard (TASK-257,
    # test_llm_serve_auth) is what refuses them.
    p.load("someone/else", None, "default_model")
    assert loads[-1] == ("someone/else", None, None)


def test_no_aliases_change_nothing(monkeypatch):
    from mlx_lm import server

    from mynah import _llm_serve

    before = server.ModelProvider.__init__
    assert not _llm_serve.install_model_aliases([])
    assert server.ModelProvider.__init__ is before


# ------------------------------------------- scripts/repack_enhance.py
@pytest.fixture
def rp():
    spec = importlib.util.spec_from_file_location("repack_enhance_under_test",
                                                  ROOT / "scripts" / "repack_enhance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]],
                 metadata: dict | None = None, pad: bool = True) -> None:
    header: dict = {"__metadata__": metadata or {"format": "mlx"}}
    pos, data = 0, b""
    for name, dtype, shape, raw in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + len(raw)]}
        pos += len(raw)
        data += raw
    blob = json.dumps(header).encode()
    if pad:
        blob += b" " * (-len(blob) % 8)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)


TENSORS = [
    ("vision_tower.blocks.0.attn.weight", "BF16", [2, 2], bytes(range(8))),
    ("language_model.model.embed_tokens.weight", "U32", [1, 2], b"\x01" * 8),
    ("vision_tower.patch_embed.weight", "BF16", [4], b"\x09" * 8),
    ("language_model.model.norm.weight", "BF16", [3], b"\x02\x03\x04\x05\x06\x07"),
    ("language_model.lm_head.scales", "F32", [1], b"\x0a\x0b\x0c\x0d"),
]


def _src_dir(tmp_path: Path) -> Path:
    d = tmp_path / "src"
    d.mkdir(parents=True)
    _safetensors(d / "model.safetensors", TENSORS)
    cfg = {"model_type": "qwen3_5", "text_config": {"hidden_size": 8},
           "vision_config": {"depth": 2}, "tie_word_embeddings": True}
    (d / "config.json").write_text(json.dumps(cfg))
    for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
                 "vocab.json"):
        (d / name).write_text(f"upstream {name}")
    for name in ("preprocessor_config.json", "processor_config.json",
                 "video_preprocessor_config.json", "model.safetensors.index.json",
                 "README.md", ".gitattributes"):
        (d / name).write_text("{}")
    return d


def _repack(rp, src: Path, out: Path, *extra: str) -> int:
    return rp.main(["repack", "--src", str(src), "--out", str(out), *extra])


def test_repack_drops_vision_and_copies_every_other_tensor_byte_for_byte(rp, tmp_path):
    src = _src_dir(tmp_path)
    assert _repack(rp, src, tmp_path / "out") == 0
    out = tmp_path / "out"
    header, start = rp.read_header(out / "model.safetensors")
    names = [k for k in header if k != "__metadata__"]
    assert sorted(names) == names
    assert not [k for k in names if k.startswith("vision_tower.")]
    assert len(names) == 3 and header["__metadata__"] == {"format": "mlx"}
    raw = (out / "model.safetensors").read_bytes()
    for name, dtype, shape, data in TENSORS:
        if name.startswith("vision_tower."):
            continue
        b, e = header[name]["data_offsets"]
        assert raw[start + b:start + e] == data
        assert header[name]["dtype"] == dtype and header[name]["shape"] == shape
    assert rp.verify_dir(src, out) == []
    cfg = json.loads((out / "config.json").read_text())
    assert "vision_config" not in cfg and cfg["text_config"] == {"hidden_size": 8}
    assert (out / "tokenizer.json").read_text() == "upstream tokenizer.json"
    assert not (out / "preprocessor_config.json").exists()
    assert not (out / "model.safetensors.index.json").exists()
    assert "Modified by Mynah" in (out / "README.md").read_text()
    assert (out / "LICENSE").read_text().startswith(
        (ROOT / "src/mynah/assets/licenses/Apache-2.0.txt").read_text()[:40])


def test_two_repacks_of_the_same_source_are_byte_identical(rp, tmp_path):
    src = _src_dir(tmp_path)
    assert _repack(rp, src, tmp_path / "a") == 0
    assert _repack(rp, src, tmp_path / "b") == 0
    assert (tmp_path / "a/SHA256SUMS").read_text() == (tmp_path / "b/SHA256SUMS").read_text()
    for p in (tmp_path / "a").iterdir():
        assert p.read_bytes() == (tmp_path / "b" / p.name).read_bytes(), p.name


def test_verify_catches_a_changed_byte_and_a_left_vision_tensor(rp, tmp_path):
    src = _src_dir(tmp_path)
    out = tmp_path / "out"
    assert _repack(rp, src, out) == 0
    w = out / "model.safetensors"
    raw = bytearray(w.read_bytes())
    raw[-1] ^= 0xFF
    w.write_bytes(bytes(raw))
    assert any("bytes differ" in p for p in rp.verify_dir(src, out))
    _safetensors(w, TENSORS)  # the source itself: vision still in
    assert any("vision tensors left" in p for p in rp.verify_dir(src, out))


def test_an_unknown_tensor_or_file_stops_the_repack(rp, tmp_path):
    src = _src_dir(tmp_path)
    _safetensors(src / "model.safetensors", TENSORS + [("mtp.fc.weight", "BF16", [1], b"\0\0")])
    assert _repack(rp, src, tmp_path / "out") == 1
    assert not (tmp_path / "out").exists()
    src2 = _src_dir(tmp_path / "x")
    (src2 / "added_tokens.json").write_text("{}")
    assert _repack(rp, src2, tmp_path / "out2") == 1


def test_a_gap_in_the_source_data_is_refused(rp, tmp_path):
    src = _src_dir(tmp_path)
    w = src / "model.safetensors"
    w.write_bytes(w.read_bytes() + b"\0\0\0\0")
    assert _repack(rp, src, tmp_path / "out") == 1


def test_the_pinned_repo_is_held_to_its_revision(rp, capsys):
    assert rp.main(["repack", "--revision", "0" * 40, "--out", "/nonexistent"]) == 2
    assert registry.QWEN35_REVISION in capsys.readouterr().err
    assert rp.check_pin(registry.QWEN35_SOURCE, registry.QWEN35_REVISION, False) is None


def test_the_parity_prompt_set_is_fixed_and_well_formed():
    data = json.loads((ROOT / "scripts/data/enhance_parity_prompts.json").read_text())
    assert len(data["prompts"]) == 42
    for p in data["prompts"]:
        assert p["system"] is None or p["system"] in data["systems"]
        assert p["user"] and p["max_tokens"] > 0
