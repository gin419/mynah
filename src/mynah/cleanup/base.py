"""Cleanup component interface: turn a raw transcript into cleaned text/minutes."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Cleaner(Protocol):
    def available(self) -> bool: ...

    def clean(self, text: str, *, mode: str = "cleanup") -> str:
        """mode: 'cleanup' (default) removes filler/typos; 'summary' produces minutes."""
        ...
