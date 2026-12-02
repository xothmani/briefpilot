"""LLM interface. The LLM only reads text and writes prose; rules live in code."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from typing import Any


class LLMError(Exception):
    """The LLM call failed (network, quota, timeout)."""


class LLMOutputError(LLMError):
    """The LLM answered but its output is unusable."""


@dataclass
class LLMResult:
    data: dict[str, Any]
    tokens_in: int | None = None
    tokens_out: int | None = None


class LLM(ABC):
    name: str = "LLM"
    model: str | None = None

    @abstractmethod
    def extract(self, text: str, today: date) -> LLMResult:
        """Return the raw brief fields found in a client request."""

    @abstractmethod
    def rank(self, brief: dict[str, Any], venues: list[dict[str, Any]]) -> LLMResult:
        """Return {"ranking": [{"venue_id": ..., "reason": ...}]} for the given venues."""

    @abstractmethod
    def draft(self, context: dict[str, Any], knowledge: str, instruction: str | None = None) -> LLMResult:
        """Return {"subject": ..., "body": ...} written with placeholders.

        instruction is optional guidance typed by the operator. It applies to
        wording only: values still come from placeholders and verify still runs.
        """
