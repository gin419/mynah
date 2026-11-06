"""The app<->backend JSON contract (mynah … --json). Keep these shapes stable;
bump appapi.BACKEND_API on any breaking change."""
import argparse

import pytest


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    yield tmp_path


def test_version_info_shape():
    from mynah import appapi

    info = appapi.version_info()
    assert info["name"] == "Mynah"
    assert isinstance(info["version"], str) and info["version"]
    assert isinstance(info["backend_api"], int) and info["backend_api"] >= 1
    assert isinstance(info["min_app_api"], int)
    assert "home" in info


def _parser_commands(parser) -> list[str]:
    """Enumerate a parser's subcommands as "cmd" / "cmd sub" strings.

    Uses argparse internals (a test may; appapi.COMMANDS must not) so the
    published capability list is checked against the CLI that actually exists.
    """
    out: list[str] = []
    for action in parser._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue
        for name, sub in action.choices.items():
            if name.startswith("_"):  # argparse.SUPPRESS'd internals (_supervise)
                continue
            nested = _parser_commands(sub)
            out.extend(f"{name} {n}" for n in nested) if nested else out.append(name)
    return out


def test_version_info_publishes_commands():
    """The app feature-detects new subcommands from `version --json`'s `commands`.

    Backends older than the key omit it entirely (that absence IS the "not
    supported" signal), so the key must stay present and stay a list of strings.
    """
    from mynah import appapi

    cmds = appapi.version_info()["commands"]
    assert isinstance(cmds, list) and all(isinstance(c, str) for c in cmds)
    assert "models remove" in cmds
    assert "models download" in cmds  # the pre-existing ones stay listed


def test_published_commands_match_the_parser():
    """appapi.COMMANDS is hand-written; this pins it to the real parser so a new
    subcommand can never ship undetectable (or a removed one keep being promised)."""
    from mynah import appapi, cli

    assert sorted(appapi.COMMANDS) == sorted(_parser_commands(cli.build_parser()))
    assert list(appapi.COMMANDS) == sorted(appapi.COMMANDS), "keep COMMANDS sorted"


def test_models_report_shape(tmp_home):
    from mynah import appapi, config

    config.init()
    rep = appapi.models_report()
    assert "hf_home" in rep and "free_gb" in rep
    assert isinstance(rep["models"], list) and rep["models"], "registry should not be empty"
    m = rep["models"][0]
    for key in ("id", "role", "engine", "hf_repo", "quant", "approx_gb",
                "approx_bytes", "present", "on_disk_gb", "on_disk_bytes",
                "gated", "required"):
        assert key in m, f"missing key {key}"
    assert isinstance(m["on_disk_bytes"], int)
    assert isinstance(m["approx_bytes"], int)
    # the dictation model is referenced by a default enabled instance
    dictation = next(x for x in rep["models"] if x["id"] == "qwen3-asr-0.6b")
    assert dictation["required"] is True


def test_models_report_meeting_not_required_by_default(tmp_home):
    """Meetings ship in v2 — the default config disables the meeting instance,
    so its 1.7B model must not be marked required (the app skips it on first run)."""
    from mynah import appapi, config

    config.init()
    by_id = {m["id"]: m for m in appapi.models_report()["models"]}
    assert by_id["qwen3-asr-1.7b"]["required"] is False
    assert by_id["qwen3-asr-0.6b"]["required"] is True
    assert by_id["qwen3.5-4b"]["required"] is True  # enhance still ships enabled


# --- `required` follows the enabled instances (the app's whole download rule) ---
#
# `required` is the ONLY signal the app has for what to fetch on first run, and
# `mynah instance enable|disable` is the only lever it has to change that set.
# The two halves are unit-tested apart (test_instance_toggle.py flips the config;
# the tests above read the report) — but nothing pinned the CHAIN, and on
# 2026-07-27 that gap shipped: the 0.6B stayed `required` forever because its
# instance was never disabled, so the wizard billed every user 1.9 GB for a
# model an accurate-only setup never runs. The app now offers each ASR model as
# a free choice and leans entirely on this chain to make the choice real.
#
# These run the chain end to end (toggle -> config -> report). No engine, no
# downloads: `models_report` derives `required` from the config alone.


def _required_ids(tmp_home):
    from mynah import appapi

    return {m["id"] for m in appapi.models_report()["models"] if m["required"]}


def test_disabling_the_dictation_instance_clears_required_on_the_0_6b(tmp_home):
    """Accurate-only installs exist ONLY because of this line. If `required`
    stopped following the instance, the app would silently go back to forcing a
    1.9 GB download on users who picked the 1.7B."""
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    assert "qwen3-asr-0.6b" in _required_ids(tmp_home), "baseline: shipped enabled"

    assert cli.cmd_instance(Namespace(role="dictation", enable=False)) == 0
    assert "qwen3-asr-0.6b" not in _required_ids(tmp_home)


def test_accurate_only_selection_requires_the_1_7b_and_nothing_else_asr(tmp_home):
    """The full accurate-only combination the wizard writes: meeting on,
    dictation off. Exactly one ASR model may come out required — the wizard
    downloads the required set, so a stray one here is gigabytes of the user's
    bandwidth."""
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    assert cli.cmd_instance(Namespace(role="meeting", enable=True)) == 0
    assert cli.cmd_instance(Namespace(role="dictation", enable=False)) == 0

    required = _required_ids(tmp_home)
    assert "qwen3-asr-1.7b" in required
    assert "qwen3-asr-0.6b" not in required
    assert required & {"qwen3-asr-0.6b", "qwen3-asr-1.7b"} == {"qwen3-asr-1.7b"}


def test_reenabling_the_dictation_instance_restores_required(tmp_home):
    """Switching back must be a real switch, not a one-way door: a user who
    tries accurate-only and returns to the 0.6B has to get it downloaded again."""
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    cli.cmd_instance(Namespace(role="dictation", enable=False))
    assert cli.cmd_instance(Namespace(role="dictation", enable=True)) == 0
    assert "qwen3-asr-0.6b" in _required_ids(tmp_home)


def test_backend_does_not_police_an_empty_asr_selection(tmp_home):
    """Boundary marker, not an endorsement. With BOTH ASR instances off the
    report is simply quiet — no error, no fallback, nothing required. Dictation
    cannot come back from that state on its own, and the guard against it lives
    APP-side (`ASRSelection` makes it unrepresentable), not here. If this ever
    starts raising, the app's guard is no longer the only one and both sides
    need to agree on the error."""
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    assert cli.cmd_instance(Namespace(role="dictation", enable=False)) == 0
    assert cli.cmd_instance(Namespace(role="meeting", enable=False)) == 0

    assert _required_ids(tmp_home) & {"qwen3-asr-0.6b", "qwen3-asr-1.7b"} == set()


# --- the timestamp aligner comes with the meeting instance (TASK-182.09) ---
#
# Every recording asks the meeting engine for timestamps, so the aligner is
# needed whenever that instance is enabled (SPEC 7 Q3) and arrives from the
# mirror with Accurate. With the instance off nobody can record, and the 1.7 GB
# must not be pushed on a Fast-only install.
#
# It is reported as `needed_by: "meeting"`, never `required: true`. Every shipped
# app (0.5.0 and main) gates its service start on `required` being all present,
# including the restart after an in-place backend update (OnboardingController
# completeInstall -> startService). A required aligner would leave every
# Accurate user's freshly installed backend un-restarted behind "Download models
# first", for a model only recordings use.


def _by_id():
    from mynah import appapi
    return {m["id"]: m for m in appapi.models_report()["models"]}


def test_meeting_instance_enabled_needs_the_aligner(tmp_home):
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    assert cli.cmd_instance(Namespace(role="meeting", enable=True)) == 0
    by_id = _by_id()
    assert by_id["qwen3-aligner"]["needed_by"] == "meeting"
    assert by_id["qwen3-asr-1.7b"]["needed_by"] == "meeting"
    assert by_id["qwen3-asr-1.7b"]["required"] is True


def test_meeting_instance_disabled_does_not_need_the_aligner(tmp_home):
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    assert _by_id()["qwen3-aligner"]["needed_by"] is None, "default: meeting off"
    assert cli.cmd_instance(Namespace(role="meeting", enable=True)) == 0
    assert _by_id()["qwen3-aligner"]["needed_by"] == "meeting"
    assert cli.cmd_instance(Namespace(role="meeting", enable=False)) == 0
    aligner = _by_id()["qwen3-aligner"]
    assert aligner["needed_by"] is None and aligner["required"] is False


def test_the_aligner_never_enters_required_so_an_update_still_restarts(tmp_home):
    """The shipped app's restart gate (`required` all present) must still pass
    for an Accurate user who has every engine model but no aligner yet."""
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    assert cli.cmd_instance(Namespace(role="meeting", enable=True)) == 0
    assert "qwen3-aligner" not in _required_ids(tmp_home)
    assert _required_ids(tmp_home) == {
        inst.model for inst in config.load().enabled_instances()}


def test_companion_of_names_the_role_before_it_is_enabled(tmp_home):
    """A wizard that ticks Accurate before `instance enable meeting` lands
    needs to know the aligner comes with it; one that declines Accurate while
    the flag still lags needs to know the aligner goes with it."""
    from mynah import config

    config.init()  # meeting off
    by_id = _by_id()
    assert by_id["qwen3-aligner"]["companion_of"] == "meeting"
    assert by_id["qwen3-aligner"]["role"] == "aligner"
    assert all(m["companion_of"] is None for i, m in by_id.items() if i != "qwen3-aligner")


def test_accurate_only_needs_the_1_7b_and_the_aligner_and_no_other_asr(tmp_home):
    """The aligner is not an ASR choice: an Accurate-only install still gets
    exactly one ASR model, plus the aligner its recordings need."""
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    assert cli.cmd_instance(Namespace(role="meeting", enable=True)) == 0
    assert cli.cmd_instance(Namespace(role="dictation", enable=False)) == 0
    needed = {i for i, m in _by_id().items() if m["needed_by"]}
    assert {"qwen3-asr-1.7b", "qwen3-aligner"} <= needed
    assert "qwen3-asr-0.6b" not in needed


def test_the_needed_aligner_is_offered_not_hidden(tmp_home):
    """A needed model the report leaves out could never be downloaded by the
    app: the aligner's runtime ships in every install (qwen3-mlx), so it is
    always listed, with the mirror-safe size (approx >= the 1,566,463,066-byte
    tarball, the 07-19 false-100% rule)."""
    from argparse import Namespace

    from mynah import cli, config

    config.init()
    cli.cmd_instance(Namespace(role="meeting", enable=True))
    aligner = _by_id()["qwen3-aligner"]
    assert aligner["role"] == "aligner" and aligner["advanced"] is False
    assert aligner["approx_bytes"] >= 1_566_463_066
    assert aligner["license"] == "Apache-2.0"


def test_doctor_report_shape(tmp_home):
    from mynah import appapi

    rep = appapi.doctor_report()
    assert rep["overall"] in ("PASS", "WARN", "FAIL")
    assert isinstance(rep["checks"], list) and rep["checks"]
    c = rep["checks"][0]
    assert set(c.keys()) == {"level", "name", "detail"}


def test_version_json_lists_recordings_under_features_without_a_contract_bump(capsys):
    """TASK-182.07: the app detects recording mode from `features` before it uploads
    anything (an older backend ignores `mode` and runs a full diarized job). It is
    an additive key, so backend_api stays 1 — a bump would tell every older
    install that its backend is too old."""
    import json

    from mynah import appapi, cli

    assert cli.main(["version", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["features"] == list(appapi.FEATURES)
    assert "recordings" in info["features"]
    assert info["backend_api"] == 1 == appapi.BACKEND_API
    assert all(isinstance(f, str) for f in info["features"])
