"""OpenAI-compatible chat cleaner.

Works with LM Studio (localhost:1234) and a headless `mlx_lm.server` alike —
both expose /v1/chat/completions. Selecting between them is just a config
`endpoint` (and `model`) change.
"""
from __future__ import annotations

import httpx

from ..config import CleanupCfg
from ..netutil import httpx_trust_env

# trust_env is resolved per target URL: the default endpoint is the loopback
# LM Studio / mlx_lm server and must NEVER be reached through a proxy (see
# netutil — the 2026-08-09 system-proxy hijack), but the endpoint is user
# config and may point at a LAN box, where httpx's default env/proxy handling
# must keep working exactly as before.


class OpenAIChatCleaner:
    """`api_key` is sent as a Bearer token on every request when given. Pass it
    only for an endpoint Mynah itself serves (cleanup.cleaner_for decides):
    the supervised Enhance server refuses requests without it (TASK-257), and
    the key must never travel to LM Studio or a box on the LAN."""

    def __init__(self, cfg: CleanupCfg, api_key: str = ""):
        self.cfg = cfg
        self.api_key = api_key

    def _auth(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _headers(self) -> dict:
        return {"Content-Type": "application/json", **self._auth()}

    def available(self) -> bool:
        url = self.cfg.endpoint.rstrip("/") + "/models"
        try:
            r = httpx.get(url, headers=self._auth(), timeout=3.0,
                          trust_env=httpx_trust_env(url))
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def _resolve_model(self) -> str:
        if self.cfg.model:
            return self.cfg.model
        # auto-pick the first served model if the user didn't pin one
        url = self.cfg.endpoint.rstrip("/") + "/models"
        r = httpx.get(url, headers=self._auth(), timeout=5.0,
                      trust_env=httpx_trust_env(url))
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            raise RuntimeError(
                f"No model loaded at {self.cfg.endpoint}. Load one in LM Studio "
                f"or set [cleanup].model in config.toml."
            )
        return data[0]["id"]

    def clean(self, text: str, *, mode: str = "cleanup") -> str:
        system = self.cfg.summary_prompt if mode == "summary" else self.cfg.system_prompt
        url = self.cfg.endpoint.rstrip("/") + "/chat/completions"
        body = {
            "model": self._resolve_model(),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ],
            "temperature": 0.2,
            "stream": False,
        }
        r = httpx.post(url, headers=self._headers(), json=body, timeout=self.cfg.timeout_s,
                       trust_env=httpx_trust_env(url))
        r.raise_for_status()
        payload = r.json()
        return payload["choices"][0]["message"]["content"].strip()
