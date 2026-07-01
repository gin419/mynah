"""API-key generation.

We never ship a placeholder key. On `init` we mint a strong random key once and
store it (0600) in config.toml. Both engine instances share it, and the same
value is pasted into VoiceInk / MacWhisper.
"""
from __future__ import annotations

import secrets

from . import PROJECT


def new_api_key() -> str:
    """A high-entropy key with a readable prefix, e.g. sk-mynah-<43 url-safe chars>."""
    return f"sk-{PROJECT}-{secrets.token_urlsafe(32)}"
