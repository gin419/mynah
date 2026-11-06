"""A model that isn't on disk is not a doctor finding.

Amber means "this needs your attention". A model the user has not downloaded
yet belongs to the download surfaces (`mynah models list`, the wizard, the
Models section); a model the user declined belongs to nobody. Neither is a
fault, so neither may colour the health panel — the same cry-wolf rule the
wizard's false "not downloaded" red rows had to learn (Gin, on-device
2026-07-27).

What must NOT be lost in the process: the missing-byte total still has to
size the disk check, and a disk that genuinely cannot hold the download is
still a real FAIL.
"""
from argparse import Namespace

import pytest


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """Nothing downloaded: MYNAH_HOME and the HF cache both point at empty dirs.

    HF_HOME matters as much as MYNAH_HOME here — with only MYNAH_HOME isolated,
    `cfg.hf_home()` still resolves to the developer's real cache and every model
    reads as present, which would make these tests silently vacuous.
    """
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    return tmp_path


def _rows(checks):
    return {c.name: c for c in checks}


def test_absent_model_produces_no_check_row(isolated_home):
    from mynah import config, doctor

    config.init()   # stock config: dictation + enhance enabled, nothing cached
    checks = doctor.run_checks()

    assert not [c for c in checks if c.name.startswith("model ")], \
        "a not-yet-downloaded model must not appear as its own check row"
    assert not [c for c in checks if c.level == doctor.WARN and "download" in c.detail
                and c.name != "disk"], "…and must not warn anywhere else either"


def test_remaining_download_is_stated_on_the_disk_row_without_alarm(isolated_home):
    from mynah import config, doctor

    config.init()
    disk = _rows(doctor.run_checks())["disk"]
    # The information survives the removal of the per-model rows — it just
    # stops being an alarm.
    assert disk.level == doctor.PASS
    assert "still to download" in disk.detail
    assert "mynah models list" in disk.detail


def test_declined_model_drops_out_of_the_byte_total(isolated_home):
    from mynah import cli, config, doctor

    config.init()
    with_both = _rows(doctor.run_checks())["disk"].detail
    assert cli.cmd_instance(Namespace(role="enhance", enable=False)) == 0
    with_one = _rows(doctor.run_checks())["disk"].detail
    # Declining a model must not merely silence a row — the download it no
    # longer implies has to leave the total too, or the disk check keeps
    # reserving gigabytes for something that will never be fetched.
    assert with_both != with_one


def test_declining_everything_leaves_a_plain_disk_row(isolated_home):
    from mynah import cli, config, doctor

    config.init()
    for role in ("dictation", "enhance"):
        assert cli.cmd_instance(Namespace(role=role, enable=False)) == 0
    checks = doctor.run_checks()
    disk = _rows(checks)["disk"]
    assert disk.level == doctor.PASS and "still to download" not in disk.detail
    # And the whole report must be quiet about models — the state a user who
    # installed exactly one ASR model and nothing else lives in permanently.
    assert not [c for c in checks if c.name.startswith("model ")]


def test_disk_still_fails_when_the_download_would_not_fit(isolated_home, monkeypatch):
    from mynah import config, doctor

    config.init()
    monkeypatch.setattr(doctor, "free_disk_bytes", lambda _p: 1_000_000)
    disk = _rows(doctor.run_checks())["disk"]
    # Not being able to complete setup IS worth an alarm — the point of this
    # change is to stop crying wolf, not to go quiet about a real wall.
    assert disk.level == doctor.FAIL
    assert "needed for missing models" in disk.detail


def test_the_meeting_instances_aligner_counts_in_the_byte_total(isolated_home):
    """The aligner is required with the meeting instance (TASK-182.09), so the
    disk row sizes it with the 1.7B — still a PASS line, never a model row."""
    from mynah import cli, config, doctor
    from mynah.models import registry

    config.init()
    for role in ("dictation", "enhance"):
        assert cli.cmd_instance(Namespace(role=role, enable=False)) == 0
    assert cli.cmd_instance(Namespace(role="meeting", enable=True)) == 0
    checks = doctor.run_checks()
    disk = _rows(checks)["disk"]
    want = (registry.get("qwen3-asr-1.7b").approx_bytes
            + registry.get("qwen3-aligner").approx_bytes)
    assert disk.level == doctor.PASS
    assert f"~{want / 1e9:.1f} GB still to download" in disk.detail
    assert not [c for c in checks if c.name.startswith("model ")]
