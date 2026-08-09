"""Loopback-aware proxy handling for Mynah's own HTTP calls.

Why loopback targets must be EXPLICITLY proxy-immune (incident 2026-08-09):

- The supervisor and its children run under launchd with no proxy env vars —
  but that does not mean "no proxy". On macOS, CPython's
  `urllib.request.getproxies()` falls back to `_scproxy` (the system proxy
  settings) whenever the environment defines none, and that fallback returns
  ONLY the proxy addresses: the system's ExceptionsList ("bypass proxy for
  these hosts", where 127.0.0.1 normally lives) is a separate API
  (`proxy_bypass()`) that the map never carries.
- httpx (`trust_env=True`, the default) consumes the `getproxies()` map and
  never calls `proxy_bypass()`. Net effect that day: health checks and
  transcription POSTs to http://127.0.0.1:876x were handed to the system
  proxy (Surge), whose remote hop cannot reach OUR loopback — every request
  returned a proxy 503 in ~0.6s regardless of engine health, so the
  supervisor force-killed perfectly healthy engines until the breaker
  tripped.
- stdlib urllib survived the same day only because its default opener DOES
  call `proxy_bypass()`, and the user's ExceptionsList happened to contain
  127.0.0.1. That list is a user-editable setting, not an invariant — remove
  the entry and urllib gets hijacked identically. So for loopback targets
  BOTH stacks must bypass every proxy source (env vars AND the macOS system
  proxy), unconditionally.

Non-loopback targets keep default proxy behavior on purpose: the cleanup
endpoint may legitimately live on another machine (LM Studio on a LAN box),
and reaching it through a configured proxy must keep working exactly as
before. Public-internet paths (models/download.py, `models probe-hf`) are
NOT routed through this module at all — China-network users depend on their
proxies there.
"""
from __future__ import annotations

import ipaddress
import urllib.request
from urllib.parse import urlsplit


def is_loopback_url(url: str) -> bool:
    """True when the URL's host is a loopback literal.

    Loopback = an IP literal in 127.0.0.0/8, the IPv6 ``::1``, or the names
    ``localhost`` / ``*.localhost`` (RFC 6761 reserves the whole TLD for
    loopback; doctor._is_local_host treats it the same way). Any other DNS
    name is NOT resolved — a lookup here would bolt a new failure mode onto
    every health check, and our loopback configs use literals.
    """
    try:
        host = urlsplit(url).hostname  # lowercases; strips IPv6 brackets
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def httpx_trust_env(url: str) -> bool:
    """`trust_env` value for an httpx call targeting `url`.

    Loopback target → False: httpx then never reads proxy env vars and never
    calls `getproxies()` — which is exactly the call that pulls in the macOS
    system proxy — so one flag closes both proxy sources (see module
    docstring). Anything else → True, httpx's documented default, i.e.
    byte-identical behavior for non-loopback targets.
    """
    return not is_loopback_url(url)


# ProxyHandler({}) pins "there are no proxies": with an explicit dict, urllib
# never consults getproxies(), so neither env vars nor the _scproxy fallback
# can inject one. build_opener() keeps every other default handler.
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def urlopen(req: urllib.request.Request | str, *, timeout: float):
    """`urllib.request.urlopen` with the same loopback rule as httpx_trust_env.

    Loopback target → opened via a private no-proxy opener (immune to env
    vars AND the macOS system proxy, and — unlike the default opener — not
    dependent on the user's ExceptionsList containing 127.0.0.1). Anything
    else → the module-level `urllib.request.urlopen`, untouched.
    """
    url = req.full_url if isinstance(req, urllib.request.Request) else req
    if is_loopback_url(url):
        return _NO_PROXY_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 — caller-built URL
