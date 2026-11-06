"""`mynah models remove <id>` — deleting ONE model's weights.

"Turn it off" and "delete it" are two different rights, and until this command
they were one: `mynah instance disable` stops a process but leaves every byte on
disk (the app's "frees disk space" copy was simply false), and the only real way
to reclaim space was `mynah uninstall --models`, which takes all five models and
the runtime home with it.

Everything here runs against a throwaway HF_HOME + MYNAH_HOME, so no test can
reach the developer's real ~/.cache/huggingface.
"""
import json
from argparse import Namespace

import pytest


@pytest.fixture
def tmp_env(tmp_path, monkeypatch):
    """Throwaway MYNAH_HOME + HF_HOME, with a populated fake HF cache.

    The cache holds more than our models on purpose: a `token` file (the user's
    HF login) and a stranger's model dir. Every deletion test asserts they
    survive — that is the difference between "removed a model" and "wiped the
    user's HuggingFace cache".
    """
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    hf = tmp_path / "hf"
    monkeypatch.setenv("HF_HOME", str(hf))
    hub = hf / "hub"
    hub.mkdir(parents=True)
    (hf / "token").write_text("hf_secret_login_token", encoding="utf-8")
    stranger = hub / "models--someone-else--their-model" / "snapshots" / "abc"
    stranger.mkdir(parents=True)
    (stranger / "weights.bin").write_bytes(b"x" * 4096)
    yield hf


def _seed(hf, repo_id: str, size: int) -> "object":
    """Write a fake cached model of exactly `size` bytes; return its dir."""
    cdir = hf / "hub" / ("models--" + repo_id.replace("/", "--"))
    snap = cdir / "snapshots" / "deadbeef"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"\0" * size)
    return cdir


def _assert_cache_intact(hf):
    assert (hf / "token").read_text(encoding="utf-8") == "hf_secret_login_token"
    assert (hf / "hub" / "models--someone-else--their-model" / "snapshots" / "abc"
            / "weights.bin").exists()


def _args(model_id, **kw):
    base = dict(models_cmd="remove", id=model_id, json=True, force=False)
    base.update(kw)
    return Namespace(**base)


def _run(cli, capsys, model_id, **kw):
    """Drop whatever the setup printed, run `models remove`, return (rc, stdout).

    The drain matters: these tests assert stdout is EXACTLY the JSON payload, and
    `config.init()` / `instance disable` are chatty.
    """
    capsys.readouterr()
    rc = cli.cmd_models(_args(model_id, **kw))
    return rc, capsys.readouterr().out


# --------------------------------------------------------------------- success
def test_removes_one_model_and_reports_exact_bytes(tmp_env, capsys):
    from mynah import cli, config

    config.init()
    cli.cmd_instance(Namespace(role="meeting", enable=False))  # not required
    cdir = _seed(tmp_env, "Qwen/Qwen3-ASR-1.7B", 12_345)

    rc, out = _run(cli, capsys, "qwen3-asr-1.7b")
    assert rc == 0
    assert json.loads(out) == {
        "removed": "qwen3-asr-1.7b", "freed_bytes": 12_345, "path": str(cdir)}
    assert not cdir.exists()
    _assert_cache_intact(tmp_env)


def test_removes_leftover_mirror_staging_tarball(tmp_env, capsys):
    """A cancelled mirror download leaves a multi-GB `.incomplete.tar.gz` beside
    the cache dir. Reclaiming disk has to mean that too, or the user deletes a
    model and watches their free space not move."""
    from mynah import cli, config

    config.init()
    cli.cmd_instance(Namespace(role="meeting", enable=False))
    cdir = _seed(tmp_env, "Qwen/Qwen3-ASR-1.7B", 1_000)
    staging = cdir.parent / (cdir.name + ".incomplete.tar.gz")
    staging.write_bytes(b"\0" * 500)

    rc, out = _run(cli, capsys, "qwen3-asr-1.7b")
    assert rc == 0
    assert json.loads(out)["freed_bytes"] == 1_500
    assert not staging.exists()


def test_removes_only_the_named_model(tmp_env, capsys):
    from mynah import cli, config

    config.init()
    cli.cmd_instance(Namespace(role="meeting", enable=False))
    keep = _seed(tmp_env, "Qwen/Qwen3-ForcedAligner-0.6B", 2_000)
    _seed(tmp_env, "Qwen/Qwen3-ASR-1.7B", 2_000)

    assert _run(cli, capsys, "qwen3-asr-1.7b")[0] == 0
    assert keep.exists(), "an unrelated registry model must survive"
    _assert_cache_intact(tmp_env)


# ------------------------------------------------------------------ idempotent
def test_absent_model_is_not_an_error(tmp_env, capsys):
    from mynah import cli, config

    config.init()
    cli.cmd_instance(Namespace(role="meeting", enable=False))

    rc, out = _run(cli, capsys, "qwen3-asr-1.7b")
    assert rc == 0
    assert json.loads(out) == {"removed": None, "freed_bytes": 0, "note": "not present"}


def test_removing_twice_is_safe(tmp_env, capsys):
    from mynah import cli, config

    config.init()
    cli.cmd_instance(Namespace(role="meeting", enable=False))
    _seed(tmp_env, "Qwen/Qwen3-ASR-1.7B", 4_096)

    assert _run(cli, capsys, "qwen3-asr-1.7b")[0] == 0
    rc, out = _run(cli, capsys, "qwen3-asr-1.7b")
    assert rc == 0
    assert json.loads(out)["removed"] is None


# --------------------------------------------------------------------- refusal
def test_refuses_a_model_an_enabled_instance_needs(tmp_env, capsys):
    """`required: true` in `models list --json` and this refusal are the same
    fact. Deleting it would park that role as failed on the next boot, and the
    user would have no idea why dictation stopped working."""
    from mynah import appapi, cli, config

    config.init()
    cdir = _seed(tmp_env, "Qwen/Qwen3-ASR-0.6B", 9_000)
    by_id = {m["id"]: m for m in appapi.models_report()["models"]}
    assert by_id["qwen3-asr-0.6b"]["required"] is True

    rc, out = _run(cli, capsys, "qwen3-asr-0.6b")
    assert rc != 0
    payload = json.loads(out)
    assert payload["error"] == "required"
    assert "dictation" in payload["detail"]
    assert cdir.exists(), "a refusal must not delete anything"


def test_refuses_the_aligner_while_the_meeting_instance_needs_it(tmp_env, capsys):
    """The aligner is required with the meeting instance (TASK-182.09) without
    being its model: the guard must follow the same rule as `required`, or the
    app's hidden button is the only thing between a user and a broken recording."""
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    cli.cmd_instance(Namespace(role="meeting", enable=True))
    cdir = _seed(tmp_env, "Qwen/Qwen3-ForcedAligner-0.6B", 9_000)

    rc, out = _run(cli, capsys, "qwen3-aligner")
    assert rc != 0
    payload = json.loads(out)
    assert payload["error"] == "required"
    assert "meeting" in payload["detail"] and "recordings" in payload["detail"]
    assert cdir.exists()


def test_the_aligner_can_go_once_the_meeting_instance_is_off(tmp_env, capsys):
    from mynah import cli, config

    config.init()  # meeting ships disabled
    cdir = _seed(tmp_env, "Qwen/Qwen3-ForcedAligner-0.6B", 9_000)
    rc, out = _run(cli, capsys, "qwen3-aligner")
    assert rc == 0, out
    assert not cdir.exists()
    _assert_cache_intact(tmp_env)


def test_force_overrides_the_refusal_and_says_so(tmp_env, capsys):
    from mynah import cli, config

    config.init()
    cdir = _seed(tmp_env, "Qwen/Qwen3-ASR-0.6B", 9_000)

    rc, out = _run(cli, capsys, "qwen3-asr-0.6b", force=True)
    assert rc == 0
    payload = json.loads(out)
    assert payload["removed"] == "qwen3-asr-0.6b"
    assert "dictation" in payload["warning"], "forcing must be recorded, not silent"
    assert not cdir.exists()


def test_force_warns_loudly_in_human_output(tmp_env, capsys):
    from mynah import cli, config

    config.init()
    _seed(tmp_env, "Qwen/Qwen3-ASR-0.6B", 9_000)

    capsys.readouterr()
    assert cli.cmd_models(_args("qwen3-asr-0.6b", json=False, force=True)) == 0
    cap = capsys.readouterr()
    assert "WARNING" in cap.err and "dictation" in cap.err
    assert "removed qwen3-asr-0.6b" in cap.out


def test_refuses_while_the_engine_is_still_running(tmp_env, capsys, monkeypatch):
    """Disabling an instance edits config; the engine keeps running until
    `mynah restart`. Deleting mapped weights looks fine and then kills the engine
    at its next cold load, so refuse and name the fix."""
    from mynah import cli, config
    from mynah.supervisor import state as sstate

    config.init()
    cli.cmd_instance(Namespace(role="meeting", enable=False))  # config says off…
    cdir = _seed(tmp_env, "Qwen/Qwen3-ASR-1.7B", 9_000)

    # …but the supervisor and the meeting engine are still alive.
    monkeypatch.setattr(cli, "_supervisor_running", lambda: (True, 4242))
    monkeypatch.setattr(sstate, "read", lambda: sstate.SupervisorState(
        pid=4242,
        instances=[sstate.InstanceState(role="meeting", port=8766,
                                        model="qwen3-asr-1.7b", child_pid=4243)]))
    monkeypatch.setattr(sstate, "pid_alive", lambda pid: True)

    rc, out = _run(cli, capsys, "qwen3-asr-1.7b")
    assert rc != 0
    payload = json.loads(out)
    assert payload["error"] == "running"
    assert "meeting" in payload["detail"] and "mynah restart" in payload["detail"]
    assert cdir.exists()

    # --force still gets through, for the user who knows what they are doing.
    assert _run(cli, capsys, "qwen3-asr-1.7b", force=True)[0] == 0
    assert not cdir.exists()


def test_stale_supervisor_state_does_not_block(tmp_env, capsys, monkeypatch):
    """A crashed supervisor leaves a state file full of PIDs the OS recycles.
    Trusting it would turn "delete" into an unfixable "can't delete"."""
    from mynah import cli, config
    from mynah.supervisor import state as sstate

    config.init()
    cli.cmd_instance(Namespace(role="meeting", enable=False))
    _seed(tmp_env, "Qwen/Qwen3-ASR-1.7B", 9_000)

    monkeypatch.setattr(cli, "_supervisor_running", lambda: (False, None))
    monkeypatch.setattr(sstate, "read", lambda: sstate.SupervisorState(
        pid=1, instances=[sstate.InstanceState(role="meeting", port=8766,
                                               model="qwen3-asr-1.7b", child_pid=2)]))
    monkeypatch.setattr(sstate, "pid_alive", lambda pid: True)

    rc, out = _run(cli, capsys, "qwen3-asr-1.7b")
    assert rc == 0
    assert json.loads(out)["removed"] == "qwen3-asr-1.7b"


# ------------------------------------------------------------------- unknown id
def test_unknown_id_lists_the_legal_ones(tmp_env, capsys):
    from mynah import cli, config

    config.init()
    rc, out = _run(cli, capsys, "qwen3-asr-70b")
    assert rc != 0
    payload = json.loads(out)
    assert payload["error"] == "unknown_model"
    assert "qwen3-asr-0.6b" in payload["detail"], "name the legal ids for the human"
    assert "qwen3-asr-0.6b" in payload["known"]


# ----------------------------------------------------------------- json purity
@pytest.mark.parametrize("case", ["success", "absent", "required", "unknown", "forced"])
def test_json_mode_stdout_is_exactly_one_json_object(tmp_env, capsys, case):
    """The app decodes stdout directly — one byte of noise greys out the UI.
    Every exit path, not just the happy one."""
    from mynah import cli, config

    config.init()
    ids = {"success": "qwen3-asr-1.7b", "absent": "qwen3-aligner",
           "required": "qwen3-asr-0.6b", "unknown": "nope", "forced": "qwen3-asr-0.6b"}
    if case in ("success",):
        cli.cmd_instance(Namespace(role="meeting", enable=False))
        _seed(tmp_env, "Qwen/Qwen3-ASR-1.7B", 1_024)
    if case in ("required", "forced"):
        _seed(tmp_env, "Qwen/Qwen3-ASR-0.6B", 1_024)

    _rc, out = _run(cli, capsys, ids[case], force=(case == "forced"))
    assert json.loads(out), "stdout must decode as a single JSON object"
    assert out.endswith("\n") and out.count("\n") == 1, f"extra stdout lines: {out!r}"


# -------------------------------------------------------------- flag placement
@pytest.mark.parametrize("argv", [
    ["models", "remove", "qwen3-asr-1.7b", "--json"],
    ["models", "--json", "remove", "qwen3-asr-1.7b"],
])
def test_json_is_honoured_before_or_after_the_subcommand(argv):
    """Both orders must reach JSON mode.

    argparse normally lets a subparser's default clobber the parent's parsed
    value (`models --json list` really does yield json=False), and for a
    read-only command that is merely annoying. For a delete it would mean prose
    on stdout while the caller waits for JSON — reading as "it failed" for an
    operation that already happened.
    """
    from mynah import cli

    args = cli.build_parser().parse_args(argv)
    assert getattr(args, "json", False) is True


# ---------------------------------------------------------------- safety fence
def test_never_deletes_the_cache_root(tmp_env, monkeypatch):
    """The hard boundary: `remove` may only delete `<hf_home>/hub/models--…`.

    Simulates the real hazard — a future edit to `_repo_cache_dir` that returns
    something one level too high. Without the guard this is `rmtree` over the
    user's whole HuggingFace cache: every other model plus their login token.
    """
    import sys

    from mynah.models import UnsafeCachePath, registry, remove

    # `mynah.models.download` the ATTRIBUTE is the download() function (re-exported
    # in models/__init__), so reach the module through sys.modules.
    dl = sys.modules["mynah.models.download"]
    spec = registry.get("qwen3-asr-1.7b")

    # A bare "models--" (an empty repo id) is in the fence too: it is a plausible
    # product of a bad id, and it is not a model anyone downloaded.
    bare = tmp_env / "hub" / "models--"
    bare.mkdir()
    (bare / "not-ours.bin").write_bytes(b"z")

    for bad in (tmp_env, tmp_env / "hub", tmp_env.parent, bare):
        monkeypatch.setattr(dl, "_repo_cache_dir", lambda hf, repo, _b=bad: _b)
        with pytest.raises(UnsafeCachePath):
            remove(spec, tmp_env)
        assert bad.exists(), f"{bad} must survive a refused delete"
    _assert_cache_intact(tmp_env)
    assert (bare / "not-ours.bin").exists()


def test_refuses_to_delete_through_a_symlink(tmp_env, tmp_path):
    """A cache dir replaced by a symlink must not become a delete of its target."""
    from mynah.models import UnsafeCachePath, registry, remove

    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "keep.txt").write_text("do not delete", encoding="utf-8")
    link = tmp_env / "hub" / "models--Qwen--Qwen3-ASR-1.7B"
    link.symlink_to(precious, target_is_directory=True)

    with pytest.raises(UnsafeCachePath):
        remove(registry.get("qwen3-asr-1.7b"), tmp_env)
    assert (precious / "keep.txt").exists()
    assert link.is_symlink(), "the link itself is left for the user to inspect"
