"""Ranking step: the LLM orders the matched venues, code validates the order."""

from __future__ import annotations

from dataclasses import dataclass, field

from .llm.base import LLM, LLMError
from .models import SeminarBrief, Venue
from .rules import apply_ranking, compute_price, price_ascending


@dataclass
class RankingOutcome:
    ordered: list[Venue]
    reasons: dict[str, str] = field(default_factory=dict)
    fallback: bool = False
    error: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


def venue_summary(brief: SeminarBrief, venue: Venue) -> dict:
    """What the LLM is allowed to see about a candidate venue."""
    assert brief.group_size and brief.nights
    _, per_person = compute_price(venue, brief.group_size, brief.nights)
    return {
        "id": venue.id,
        "name": venue.name,
        "region": venue.region,
        "nearest_city": venue.nearest_city,
        "capacity_max": venue.capacity_max,
        "meeting_rooms": venue.meeting_rooms,
        "activities": venue.activities,
        "price_per_person": per_person,
    }


def rank_venues(llm: LLM, brief: SeminarBrief, venues: list[Venue]) -> RankingOutcome:
    summaries = [venue_summary(brief, v) for v in venues]
    try:
        result = llm.rank(brief.model_dump(mode="json", exclude={"contact_email", "contact_name"}), summaries)
    except LLMError as exc:
        return RankingOutcome(price_ascending(brief, venues), {}, True, str(exc))
    ranking = result.data.get("ranking") if isinstance(result.data, dict) else None
    ordered, reasons, fallback = apply_ranking(brief, venues, ranking)
    return RankingOutcome(
        ordered, reasons, fallback,
        "invalid ranking, ordered by price instead" if fallback else None,
        result.tokens_in, result.tokens_out,
    )
