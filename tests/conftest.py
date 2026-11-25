"""Shared fixtures."""
from __future__ import annotations

import pytest

FIRE_KEY = "test-fire-key"


@pytest.fixture()
def fire_key() -> str:
    """The key _fire_serve.main() would hand create_app from --api-key.

    Tests that build the FireRed app with create_app() never go through main(),
    so nothing installs a key for them. An empty key set rejects every request
    (TASK-189), so they take this fixture: `api_keys={fire_key}` plus the
    matching `Authorization: Bearer <fire_key>` header.
    """
    return FIRE_KEY


@pytest.fixture(autouse=True)
def _no_inherited_engine_key(monkeypatch):
    """Engines read their key from $MYNAH_API_KEY (TASK-256). A value left in
    the shell that runs pytest would hand a key to every engine main() a test
    expects to refuse, so no test inherits one; tests that need it set it."""
    monkeypatch.delenv("MYNAH_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _smoke_test_passes(request, monkeypatch):
    """No test has real weights, so the smoke test a Mynah-built model must
    pass before it replaces earlier weights (TASK-210 F1, models/smoke.py)
    would always fail. It passes by default; tests marked `real_smoke` keep
    the real runner, and tests that want a failure patch `smoke.run` again."""
    if request.node.get_closest_marker("real_smoke"):
        return
    from mynah.models import smoke

    monkeypatch.setattr(smoke, "run", lambda spec, hf_home, **_kw: smoke.SmokeResult(
        True, "stubbed pass (tests/conftest.py)", text=smoke.EXPECTED_TEXT, similarity=1.0))


def pytest_configure(config):
    config.addinivalue_line("markers", "real_smoke: keep the real models/smoke.py runner")
