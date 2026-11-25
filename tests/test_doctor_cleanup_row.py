"""The cleanup endpoint check must follow the instance that serves it.

Gin, on-device 2026-08-01 (app 0.3.6 / backend 0.2.3): he installed the 0.6B
dictation model and declined Enhance, and the health panel then showed

    ⚠ cleanup (mlxlm)  http://127.0.0.1:8767/v1 NOT reachable (optional)

forever, badging the whole panel amber. :8767 is the `enhance` instance he had
just switched off — of course nothing answers there. Doctor was reporting the
user's own choice back to him as a warning.

Third in the family (declined models' rows, "not downloaded yet" as WARN, this),
so these tests pin both halves of the rule:
  * an endpoint served by a DISABLED instance of ours produces no row at all —
    not a green one, not a note; the probe isn't even attempted;
  * everything else is checked exactly as before. An endpoint the user chose to
    run themselves (LM Studio, another host) being down is a real finding, and
    an ENABLED enhance instance that isn't answering is a real outage.
"""
from __future__ import annotations

from argparse import Namespace

import pytest


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MYNAH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    return tmp_path


@pytest.fixture
def clean_machine(isolated_home, monkeypatch):
    """Neutralise every row that reports on the machine rather than the config.

    Arch, ffmpeg and port occupancy differ between Gin's Mac and CI's Linux
    runner, and `summarize()` is a single roll-up: without this the overall
    assertion below would be testing the runner, not the fix.
    """
    from mynah import doctor, toolprobe

    monkeypatch.setattr(doctor.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(doctor, "_port_free", lambda *_a, **_k: True)
    monkeypatch.setattr(doctor, "_import_check",
                        lambda mod, label: doctor.Check(doctor.PASS, label, "importable"))
    monkeypatch.setattr(toolprobe, "probe_ffmpeg",
                        lambda: toolprobe.ToolProbe(name="ffmpeg", ok=True, path="/stub/ffmpeg",
                                                    version="stub", detail="ffmpeg (stubbed)"))
    return isolated_home


def _cleanup_rows(checks):
    return [c for c in checks if c.name.startswith("cleanup")]


def _stub_cleaner(monkeypatch, *, available: bool):
    """Answer the reachability probe without touching the network.

    Nothing may depend on whether this developer happens to have LM Studio
    running on :1234 — and a test that reaches a remote address would pay the
    connect timeout on every run.
    """
    from mynah import cleanup as cleanup_mod

    calls = []

    class _Stub:
        def __init__(self, cfg):
            calls.append(cfg.endpoint)

        def available(self) -> bool:
            return available

    monkeypatch.setattr(cleanup_mod, "get_cleaner", lambda cfg, **kw: _Stub(cfg))
    return calls


def _set_cleanup(endpoint: str, backend: str = "mlxlm") -> None:
    from mynah import config

    p = config.paths.config_path()
    text = p.read_text(encoding="utf-8")
    text = text.replace('backend   = "mlxlm"', f'backend   = "{backend}"')
    text = text.replace('endpoint  = "http://127.0.0.1:8767/v1"', f'endpoint  = "{endpoint}"')
    p.write_text(text, encoding="utf-8")


# --- the reported bug ---------------------------------------------------------


def test_declined_enhance_instance_produces_no_cleanup_row(clean_machine, monkeypatch):
    from mynah import cli, config, doctor

    config.init()                                            # cleanup -> :8767 = enhance
    assert cli.cmd_instance(Namespace(role="enhance", enable=False)) == 0
    probed = _stub_cleaner(monkeypatch, available=False)

    checks = doctor.run_checks()
    assert _cleanup_rows(checks) == [], \
        "an endpoint served by an instance the user switched off must not be reported"
    assert probed == [], "…and must not even be probed"
    assert doctor.summarize(checks) == doctor.PASS, \
        "declining Enhance must leave the panel green, not permanently amber"


# --- what must NOT be silenced along with it ----------------------------------


def test_enabled_enhance_that_is_not_answering_still_warns(clean_machine, monkeypatch):
    from mynah import config, doctor

    config.init()                                            # enhance enabled by default
    _stub_cleaner(monkeypatch, available=False)

    row = _cleanup_rows(doctor.run_checks())
    assert len(row) == 1 and row[0].level == doctor.WARN, \
        "an instance the user KEPT but that isn't serving is a genuine outage"
    assert "NOT reachable" in row[0].detail


def test_enabled_enhance_that_answers_passes(clean_machine, monkeypatch):
    from mynah import config, doctor

    config.init()
    _stub_cleaner(monkeypatch, available=True)

    row = _cleanup_rows(doctor.run_checks())
    assert len(row) == 1 and row[0].level == doctor.PASS
    assert doctor.summarize(doctor.run_checks()) == doctor.PASS


def test_external_local_endpoint_is_still_checked(clean_machine, monkeypatch):
    """LM Studio on :1234 — local, but no instance of ours claims that port."""
    from mynah import cli, config, doctor

    config.init()
    _set_cleanup("http://127.0.0.1:1234/v1", backend="lmstudio")
    assert cli.cmd_instance(Namespace(role="enhance", enable=False)) == 0  # irrelevant to :1234
    probed = _stub_cleaner(monkeypatch, available=False)

    row = _cleanup_rows(doctor.run_checks())
    assert probed == ["http://127.0.0.1:1234/v1"]
    assert len(row) == 1 and row[0].level == doctor.WARN, \
        "a service the user runs themselves being down is a real finding"


def test_remote_endpoint_is_still_checked(clean_machine, monkeypatch):
    """Another host — even on a port number that matches one of our instances."""
    from mynah import cli, config, doctor

    config.init()
    _set_cleanup("http://10.0.0.9:8767/v1")
    assert cli.cmd_instance(Namespace(role="enhance", enable=False)) == 0
    _stub_cleaner(monkeypatch, available=False)

    row = _cleanup_rows(doctor.run_checks())
    assert len(row) == 1 and row[0].level == doctor.WARN, \
        "port 8767 on someone else's box is not our disabled instance"


def test_backend_none_reports_nothing_either_way(clean_machine, monkeypatch):
    from mynah import config, doctor

    config.init()
    _set_cleanup("http://127.0.0.1:8767/v1", backend="none")
    probed = _stub_cleaner(monkeypatch, available=True)

    assert _cleanup_rows(doctor.run_checks()) == [] and probed == []


# --- ownership resolution: the boundary between "ours" and "theirs" -----------


@pytest.mark.parametrize("endpoint, role", [
    ("http://127.0.0.1:8767/v1", "enhance"),
    ("http://localhost:8767/v1", "enhance"),
    ("http://0.0.0.0:8767/v1", "enhance"),
    ("http://[::1]:8767/v1", "enhance"),
    ("http://127.0.0.2:8767/v1", "enhance"),      # the whole 127/8 loopback net
    ("http://127.0.0.1:8767", "enhance"),         # no /v1 suffix
    ("127.0.0.1:8765/v1", "dictation"),           # no scheme
    ("http://127.0.0.1:18766/v1", "meeting"),     # relay's hidden engine port
])
def test_local_endpoints_resolve_to_the_instance_that_serves_them(isolated_home, endpoint, role):
    from mynah import config, doctor

    cfg = config.init()
    inst = doctor.managed_instance_for(cfg, endpoint)
    assert inst is not None and inst.role == role


@pytest.mark.parametrize("endpoint", [
    "http://10.0.0.9:8767/v1",         # another machine
    "https://api.example.com/v1",      # a cloud provider
    "http://mac-mini.local:8767/v1",   # a name we cannot prove is us
    "http://127.0.0.1:1234/v1",        # local, but no instance claims :1234
    "http://127.0.0.1/v1",             # port 80 — nobody's
    "",                                # blank
    "http://127.0.0.1:99999/v1",       # unparseable port
])
def test_everything_else_stays_external(isolated_home, endpoint):
    """Ambiguity must resolve to "external": one WARN too many beats a missed outage."""
    from mynah import config, doctor

    cfg = config.init()
    assert doctor.managed_instance_for(cfg, endpoint) is None
