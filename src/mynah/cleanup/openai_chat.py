"""OpenAI-compatible chat cleaner.

Works with LM Studio (localhost:1234) and a headless `mlx_lm.server` alike —
both expose /v1/chat/completions. Selecting between them is just a config
`endpoint` (and `model`) change.
"""
from __future__ import annotations

import httpx

from ..config import CleanupCfg


class OpenAIChatCleaner:
    def __init__(self, cfg: CleanupCfg):
        self.cfg = cfg

    def _headers(self) -> dict:
        return {"Content-Type": "application/json"}

    def available(self) -> bool:
        url = self.cfg.endpoint.rstrip("/") + "/models"
        try:
            r = httpx.get(url, timeout=3.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def _resolve_model(self) -> str:
        if self.cfg.model:
            return self.cfg.model
        # auto-pick the first served model if the user didn't pin one
        url = self.cfg.endpoint.rstrip("/") + "/models"
        r = httpx.get(url, timeout=5.0)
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
        r = httpx.post(url, headers=self._headers(), json=body, timeout=self.cfg.timeout_s)
        r.raise_for_status()
        payload = r.json()
        return payload["choices"][0]["message"]["content"].strip()
