"""Extraction step: LLM output validated in code, with a single retry."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .llm.base import LLM, LLMError, LLMOutputError
from .models import SeminarBrief
from .rules import BriefValidationError, normalize_brief

MAX_ATTEMPTS = 2  # the first call plus one retry on invalid output


@dataclass
class ExtractionOutcome:
    brief: SeminarBrief | None
    error: str | None = None
    attempts: int = 0
    tokens_in: int | None = None
    tokens_out: int | None = None


def _add(total: int | None, value: int | None) -> int | None:
    if value is None:
        return total
    return (total or 0) + value


def extract_brief(llm: LLM, text: str, today: date) -> ExtractionOutcome:
    outcome = ExtractionOutcome(brief=None)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        outcome.attempts = attempt
        try:
            result = llm.extract(text, today)
            outcome.tokens_in = _add(outcome.tokens_in, result.tokens_in)
            outcome.tokens_out = _add(outcome.tokens_out, result.tokens_out)
            outcome.brief = normalize_brief(result.data, text, today)
            outcome.error = None
            return outcome
        except BriefValidationError as exc:
            outcome.error = f"invalid extraction: {exc}"
        except LLMOutputError as exc:
            outcome.tokens_in = _add(outcome.tokens_in, getattr(exc, "tokens_in", None))
            outcome.tokens_out = _add(outcome.tokens_out, getattr(exc, "tokens_out", None))
            outcome.error = f"invalid extraction: {exc}"
        except LLMError as exc:
            # The client already retried what was worth retrying.
            outcome.error = str(exc)
            return outcome
    return outcome
