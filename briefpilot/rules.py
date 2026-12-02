"""Business rules in plain Python: validation, routing, filters, prices.

Nothing in this module calls an LLM, and nothing an LLM returns can change
what these functions decide.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pydantic import ValidationError

from .masking import EMAIL_RE
from .models import Candidate, DraftKind, SeminarBrief, Status, Venue
from .vocab import fold, normalize_activities, normalize_region

SERVICE_FEE_RATE = Decimal("0.12")
BUDGET_TOLERANCE = Decimal("1.10")
MAX_CANDIDATES = 3

TRACKED_FIELDS = [
    "company", "contact_name", "contact_email", "group_size", "start_date", "end_date", "nights",
    "region_preference", "budget_per_person_eur", "meeting_room_needed",
]
_NULL_WORDS = {"", "null", "none", "unknown", "inconnu", "n/a", "na", "non précisé", "non precise"}


class BriefValidationError(ValueError):
    """The extracted fields are not usable as a brief."""


# ---------------------------------------------------------------- validation

def _text(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise BriefValidationError(f"expected text, got {type(value).__name__}")
    value = value.strip()
    return None if value.lower() in _NULL_WORDS else value


def _number(value: Any, name: str) -> float | None:
    if value is None or isinstance(value, bool):
        if value is None:
            return None
        raise BriefValidationError(f"{name} is not a number")
    if isinstance(value, str):
        if value.strip().lower() in _NULL_WORDS:
            return None
        try:
            return float(value.strip().replace(",", "."))
        except ValueError as exc:
            raise BriefValidationError(f"{name} is not a number") from exc
    if isinstance(value, (int, float)):
        return float(value)
    raise BriefValidationError(f"{name} is not a number")


def _integer(value: Any, name: str) -> int | None:
    number = _number(value, name)
    if number is None:
        return None
    if number != int(number):
        raise BriefValidationError(f"{name} is not a whole number")
    return int(number)


def _date(value: Any, name: str) -> date | None:
    if value is None or isinstance(value, date):
        return value
    text = _text(value)
    if text is None:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise BriefValidationError(f"{name} is not an ISO date") from exc


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def _quoted_from(value: str | None, request_text: str) -> str | None:
    """Keep a name only when it is literally present in the request (no invention)."""
    if value and _squash(value) in _squash(request_text):
        return value
    return None


def normalize_brief(raw: dict[str, Any], request_text: str, today: date) -> SeminarBrief:
    """Turn raw LLM output into a validated brief, or raise BriefValidationError."""
    if not isinstance(raw, dict):
        raise BriefValidationError("output is not an object")
    in_scope = raw.get("in_scope")
    if not isinstance(in_scope, bool):
        raise BriefValidationError("in_scope is missing")

    try:
        group_size = _integer(raw.get("group_size"), "group_size")
        nights = _integer(raw.get("nights"), "nights")
        budget = _number(raw.get("budget_per_person_eur"), "budget_per_person_eur")
        start = _date(raw.get("start_date"), "start_date")
        end = _date(raw.get("end_date"), "end_date")
        if group_size is not None and group_size <= 0:
            raise BriefValidationError("group_size must be positive")
        if nights is not None and nights < 0:
            raise BriefValidationError("nights must not be negative")
        if budget is not None and budget <= 0:
            raise BriefValidationError("budget must be positive")
        if start and end and end < start:
            raise BriefValidationError("end_date is before start_date")
        if start and start <= today:
            raise BriefValidationError("start_date is not in the future")
        if end and not start and end <= today:
            raise BriefValidationError("end_date is not in the future")
    except BriefValidationError:
        if in_scope:
            raise
        # Out of scope requests get a decline whatever their details are.
        group_size = nights = budget = start = end = None

    if start and end:
        nights = (end - start).days
    elif start and nights is not None:
        end = start + timedelta(days=nights)

    meeting_room = raw.get("meeting_room_needed")
    if not isinstance(meeting_room, bool):
        meeting_room = None
    email = _text(raw.get("contact_email"))
    if email:
        email = email.lower()
        if email not in request_text.lower():
            email = None
    language = _text(raw.get("language")) or "fr"
    activities = raw.get("activities_wanted")

    brief = SeminarBrief(
        company=_quoted_from(_text(raw.get("company")), request_text),
        contact_name=_quoted_from(_text(raw.get("contact_name")), request_text),
        contact_email=email,
        group_size=group_size,
        start_date=start,
        end_date=end,
        nights=nights,
        region_preference=normalize_region(_text(raw.get("region_preference"))),
        budget_per_person_eur=budget,
        activities_wanted=normalize_activities(activities if isinstance(activities, list) else []),
        meeting_room_needed=meeting_room,
        in_scope=in_scope,
        language="en" if language.lower().startswith("en") else "fr",
    )
    brief.missing_fields = [name for name in TRACKED_FIELDS if getattr(brief, name) is None]
    return brief


# --------------------------------------------------------- human correction

EDITABLE_FIELDS = {
    "group_size": "Participants", "start_date": "Arrivée", "end_date": "Départ",
    "region_preference": "Région souhaitée", "budget_per_person_eur": "Budget par personne",
    "activities_wanted": "Activités souhaitées", "meeting_room_needed": "Salle de réunion",
    "contact_name": "Contact", "contact_email": "E-mail",
}
_YES, _NO = {"true", "oui", "yes", "1"}, {"false", "non", "no", "0"}


class BriefCorrectionError(ValueError):
    """A human correction is not usable. The message is in French and safe to show."""


def _flag(value: Any) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        folded = fold(value.strip())
        if folded in _NULL_WORDS:
            return None
        if folded in _YES or folded in _NO:
            return folded in _YES
    raise BriefValidationError("not a yes or no value")


def _parse_correction(name: str, value: Any) -> Any:
    if name == "group_size":
        return _integer(value, name)
    if name == "budget_per_person_eur":
        return _number(value, name)
    if name in ("start_date", "end_date"):
        return _date(value, name)
    if name == "meeting_room_needed":
        return _flag(value)
    if name == "region_preference":
        text = _text(value)
        region = normalize_region(text)
        if text and region is None:
            raise BriefValidationError("unknown region")
        return region
    if name == "activities_wanted":
        if value is None:
            return []
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise BriefValidationError("not a list")
        wanted = [item for item in value if item.strip()]
        if not all(normalize_activities([item]) for item in wanted):
            raise BriefValidationError("unknown activity")
        return normalize_activities(wanted)
    text = _text(value)
    if text is None:
        return None
    if name == "contact_email":
        if not EMAIL_RE.fullmatch(text):
            raise BriefValidationError("not an email address")
        return text.lower()
    return " ".join(text.split())[:120]


def correct_brief(brief: SeminarBrief, changes: dict[str, Any],
                  today: date) -> tuple[SeminarBrief, dict[str, tuple[Any, Any]]]:
    """Apply human corrections to a brief.

    Returns (corrected brief, {field: (old value, new value)}). Only the fields
    of EDITABLE_FIELDS can be corrected, and every value is validated in code.
    """
    unknown = sorted(set(changes) - set(EDITABLE_FIELDS))
    if unknown:
        raise BriefCorrectionError("Champs non modifiables : " + ", ".join(unknown) + ".")
    values: dict[str, Any] = {}
    for name, raw in changes.items():
        try:
            values[name] = _parse_correction(name, raw)
        except BriefValidationError as exc:
            raise BriefCorrectionError(f"{EDITABLE_FIELDS[name]} : valeur invalide.") from exc
    changed = {name: (getattr(brief, name), value) for name, value in values.items()
               if getattr(brief, name) != value}

    data = {**brief.model_dump(), **values}
    group_size, budget, start, end = (data["group_size"], data["budget_per_person_eur"],
                                      data["start_date"], data["end_date"])
    if group_size is not None and group_size <= 0:
        raise BriefCorrectionError("Participants : le nombre doit être supérieur à zéro.")
    if budget is not None and budget <= 0:
        raise BriefCorrectionError("Budget par personne : le montant doit être supérieur à zéro.")
    if start and end and end < start:
        raise BriefCorrectionError("Départ : la date de départ précède la date d'arrivée.")
    if ("start_date" in changed or "end_date" in changed) and (start or end) and (start or end) <= today:
        raise BriefCorrectionError("Arrivée : les dates du séjour doivent être dans le futur.")
    if start and end:
        data["nights"] = (end - start).days
    try:
        corrected = SeminarBrief.model_validate(data)
    except ValidationError as exc:
        raise BriefCorrectionError("Le brief corrigé est invalide.") from exc
    corrected.missing_fields = [name for name in TRACKED_FIELDS if getattr(corrected, name) is None]
    return corrected, changed


# ------------------------------------------------------------------- routing

def missing_required(brief: SeminarBrief) -> list[str]:
    """Fields without which no proposal can be built."""
    missing = []
    if brief.group_size is None:
        missing.append("group_size")
    if brief.start_date is None:
        missing.append("start_date")
    if brief.end_date is None:
        missing.append("end_date")
    return missing


@dataclass
class RouteDecision:
    status: Status | None
    draft_kind: DraftKind | None
    complete: bool = False


def route(brief: SeminarBrief) -> RouteDecision:
    if not brief.in_scope:
        return RouteDecision(Status.OUT_OF_SCOPE, DraftKind.DECLINE)
    if missing_required(brief):
        return RouteDecision(Status.MISSING_INFO, DraftKind.CLARIFICATION)
    if not brief.nights:
        # A stay without a night is not something the catalogue can price.
        return RouteDecision(Status.MANUAL, None)
    return RouteDecision(None, DraftKind.PROPOSAL, complete=True)


# ------------------------------------------------------------------- pricing

def _round(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def compute_price(venue: Venue, group_size: int, nights: int) -> tuple[float, float]:
    """Return (total, per person) for a stay, service fee included."""
    base = Decimal(str(venue.price_per_person_per_night_eur)) * group_size * nights
    total = _round(base * (1 + SERVICE_FEE_RATE))
    per_person = _round(total / group_size)
    return float(total), float(per_person)


# ------------------------------------------------------------------- filters

def fits_capacity(venue: Venue, group_size: int) -> bool:
    return venue.capacity_min <= group_size <= venue.capacity_max


def is_available(venue: Venue, start: date, end: date) -> bool:
    return not any(block.start <= end and start <= block.end for block in venue.unavailable)


def in_region(venue: Venue, region: str | None) -> bool:
    return region is None or venue.region == region


def has_meeting_room(venue: Venue, needed: bool | None) -> bool:
    return not needed or venue.meeting_rooms > 0


def within_budget(price_per_person: float, budget: float | None) -> bool:
    if budget is None:
        return True
    return Decimal(str(price_per_person)) <= Decimal(str(budget)) * BUDGET_TOLERANCE


@dataclass
class MatchResult:
    venues: list[Venue] = field(default_factory=list)
    region_relaxed: bool = False


def _filter(brief: SeminarBrief, venues: list[Venue], region: str | None) -> list[Venue]:
    assert brief.group_size and brief.start_date and brief.end_date and brief.nights
    kept = []
    for venue in venues:
        _, per_person = compute_price(venue, brief.group_size, brief.nights)
        if (
            fits_capacity(venue, brief.group_size)
            and is_available(venue, brief.start_date, brief.end_date)
            and in_region(venue, region)
            and has_meeting_room(venue, brief.meeting_room_needed)
            and within_budget(per_person, brief.budget_per_person_eur)
        ):
            kept.append(venue)
    return kept


def match_venues(brief: SeminarBrief, venues: list[Venue]) -> MatchResult:
    """Apply the hard filters. The region is relaxed once when nothing matches."""
    kept = _filter(brief, venues, brief.region_preference)
    if kept or brief.region_preference is None:
        return MatchResult(kept, False)
    kept = _filter(brief, venues, None)
    return MatchResult(kept, bool(kept))


def eligible_venues(brief: SeminarBrief, venues: list[Venue], region_relaxed: bool) -> list[Venue]:
    """Every venue passing the hard filters, in the same region scope as the current selection."""
    return _filter(brief, venues, None if region_relaxed else brief.region_preference)


# ------------------------------------------------------------------- ranking

def price_ascending(brief: SeminarBrief, venues: list[Venue]) -> list[Venue]:
    assert brief.group_size and brief.nights
    return sorted(venues, key=lambda v: (compute_price(v, brief.group_size, brief.nights)[0], v.id))


def apply_ranking(brief: SeminarBrief, venues: list[Venue], ranking: Any) -> tuple[list[Venue], dict[str, str], bool]:
    """Validate an LLM ranking against the matched venues.

    Returns (ordered venues, reasons by id, fallback used). Any unknown or
    duplicated id, or a malformed ranking, falls back to price ascending.
    """
    by_id = {v.id: v for v in venues}
    fallback = (price_ascending(brief, venues), {}, True)
    if not isinstance(ranking, list) or not ranking:
        return fallback
    ordered: list[Venue] = []
    reasons: dict[str, str] = {}
    for item in ranking:
        if not isinstance(item, dict):
            return fallback
        venue_id = item.get("venue_id")
        if venue_id not in by_id or venue_id in reasons:
            return fallback
        ordered.append(by_id[venue_id])
        reason = item.get("reason")
        reasons[venue_id] = reason.strip() if isinstance(reason, str) else ""
    if len(ordered) < min(MAX_CANDIDATES, len(venues)):
        return fallback
    return ordered, reasons, False


def build_candidates(brief: SeminarBrief, ordered: list[Venue], reasons: dict[str, str]) -> list[Candidate]:
    """Price the top venues. Every amount shown to a client comes from here."""
    return price_candidates(brief, ordered[:MAX_CANDIDATES], reasons)


def price_candidates(brief: SeminarBrief, venues: list[Venue], reasons: dict[str, str] | None = None) -> list[Candidate]:
    assert brief.group_size and brief.nights
    reasons = reasons or {}
    candidates = []
    for venue in venues:
        total, per_person = compute_price(venue, brief.group_size, brief.nights)
        candidates.append(Candidate(venue=venue, total_price=total, price_per_person=per_person,
                                    reason=reasons.get(venue.id, "")))
    return candidates
