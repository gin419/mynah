"""toolprobe verifies by EXECUTION — pin every branch `shutil.which` can't see.

Each failure mode below is a real machine state that satisfies `which` and then
fails at transcode time, which is exactly why the old probe told users who
already had ffmpeg to go install ffmpeg.
"""
from __future__ import annotations

import os
import stat

import pytest

from mynah import toolprobe
from mynah.toolprobe import FFMPEG_HINT, probe_ffmpeg, probe_tool


def test_missing_tool_reports_not_found_with_hint():
    p = probe_tool("mynah-definitely-not-a-real-tool", ["--version"],
                   missing_hint="install it")
    assert p.ok is False
    assert p.path is None
    assert p.version is None
    assert "not found on PATH" in p.detail
    assert "install it" in p.detail


def test_successful_tool_captures_version_and_path():
    p = probe_tool("echo", ["hello 1.2.3"], path="/bin/echo")
    assert p.ok is True
    assert p.path == "/bin/echo"
    assert p.version == "hello 1.2.3"
    assert "/bin/echo" in p.detail


def test_nonzero_exit_is_not_ok_but_keeps_the_path():
    """`which` says yes, running it says no — the distinction the app needs."""
    p = probe_tool("false", [], path="/usr/bin/false")
    assert p.ok is False
    assert p.path == "/usr/bin/false"          # "found at X but broken" ≠ "not installed"
    assert "exited 1" in p.detail


def test_present_but_not_executable(tmp_path):
    """Stands in for wrong-arch / quarantine / dangling symlink: exec fails."""
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\necho hi\n")
    fake.chmod(fake.stat().st_mode & ~stat.S_IXUSR & ~stat.S_IXGRP & ~stat.S_IXOTH)
    p = probe_tool("ffmpeg", ["-version"], path=str(fake))
    assert p.ok is False
    assert p.path == str(fake)
    assert "could not be executed" in p.detail


def test_hanging_tool_times_out_instead_of_blocking_the_report():
    p = probe_tool("sleep", ["5"], path="/bin/sleep", timeout=0.2)
    assert p.ok is False
    assert "timed out" in p.detail


def test_probe_never_raises_on_a_missing_binary_path():
    p = probe_tool("ffmpeg", ["-version"], path="/nonexistent/dir/ffmpeg")
    assert p.ok is False
    assert "could not be executed" in p.detail


def test_ffmpeg_probe_carries_the_optional_dependency_hint(monkeypatch):
    monkeypatch.setattr(toolprobe.shutil, "which", lambda _name: None)
    p = probe_ffmpeg()
    assert p.ok is False
    assert FFMPEG_HINT in p.detail
    assert "brew install ffmpeg" in p.detail


def test_as_dict_is_json_shaped_for_the_engine_route():
    d = probe_tool("echo", ["1.0"], path="/bin/echo").as_dict()
    assert set(d) == {"name", "ok", "path", "version", "detail"}
    assert d["ok"] is True


@pytest.mark.skipif(not os.path.exists("/bin/echo"), reason="needs /bin/echo")
def test_empty_output_still_succeeds():
    p = probe_tool("true", [], path="/usr/bin/true")
    assert p.ok is True
    assert p.version is None
