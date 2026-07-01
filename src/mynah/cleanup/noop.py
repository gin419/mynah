"""No-op cleaner: returns input unchanged (config cleanup.backend = 'none')."""
from __future__ import annotations


class NoopCleaner:
    def available(self) -> bool:
        return True

    def clean(self, text: str, *, mode: str = "cleanup") -> str:
        return text
