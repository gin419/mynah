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
