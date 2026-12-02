"""Deterministic, rule based stand-in for the LLM.

Used in every test and whenever no Gemini key is configured. It reads the
request with regular expressions, so it only understands fairly regular
French or English emails. It never follows instructions found in the text.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from ..masking import EMAIL_RE
from ..vocab import find_activities, find_region, fold
from .base import LLM, LLMResult

MONTHS = {
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
    "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_M = "|".join(MONTHS)
_ORD = r"(?:er|st|nd|rd|th)?"

_RANGE_FR = re.compile(rf"du (\d{{1,2}}){_ORD}(?: ({_M}))?(?: (\d{{4}}))? au (\d{{1,2}}){_ORD} ({_M})(?: (\d{{4}}))?")
_RANGE_EN_DAY_FIRST = re.compile(rf"from (\d{{1,2}}){_ORD}(?: ({_M}))?(?: (\d{{4}}))? to (\d{{1,2}}){_ORD} ({_M}),?(?: (\d{{4}}))?")
_RANGE_EN_MONTH_FIRST = re.compile(rf"from ({_M}) (\d{{1,2}}){_ORD} to (?:({_M}) )?(\d{{1,2}}){_ORD},?(?: (\d{{4}}))?")
_NUMERIC = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_START_ONLY = re.compile(rf"(?:a partir du|a compter du|des le|arrivee le|starting on|starting) (\d{{1,2}}){_ORD} ({_M})(?: (\d{{4}}))?")
_AMBIGUOUS = re.compile(r"\bsoit\b.+\bsoit\b|hesit|\beither\b", re.DOTALL)

_NUMBER_WORDS = {"une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_NIGHTS = re.compile(r"\b(\d{1,2}|" + "|".join(_NUMBER_WORDS) + r") (?:nuits?|nuitees?|nights?)\b")
_DAYS = re.compile(r"\b(\d{1,2}) (?:jours|days)\b")

_PEOPLE = (
    "personnes|participants|participantes|collaborateurs|collaboratrices|salaries|employes|managers|"
    "commerciaux|consultants|people|persons|attendees|employees|colleagues|invites|convives"
)
_GROUP_PATTERNS = [
    re.compile(rf"\b(\d{{1,4}}) (?:{_PEOPLE})\b"),
    re.compile(r"\b(?:equipe|groupe|team|group) (?:de|of) (\d{1,4})\b"),
    re.compile(r"\b(?:nous serons|we will be|we are) (\d{1,4})\b"),
]
_BUDGET = re.compile(
    r"(\d[\d ]*(?:[.,]\d+)?) ?(?:€|euros?\b|eur\b) ?(?:ht |ttc )?(?:par|/|per) ?"
    r"(?:personne|pers\b|participant|collaborateur|person|head|attendee)"
)
_NO_ROOM = re.compile(r"pas besoin de salle|sans salle de reunion|no meeting room")
_ROOM = re.compile(
    r"salles? de reunion|salles? pleniere|pleniere|salles? de seminaire|salles? de travail|"
    r"meeting rooms?|conference rooms?"
)
_OUT_OF_SCOPE = re.compile(
    r"\b(?:mariage|marions|wedding|noces|anniversaire|birthday|bapteme|evjf|evg|"
    r"enterrement de vie|cousinade|vacances en famille|fete de famille)\b"
)
_UPPER = "A-ZÀ-Ý"
_WORD = rf"[{_UPPER}][\w-]*"
_COMPANY = re.compile(
    rf"(?i:\b(?:société|entreprise|agence|cabinet|groupe|start-up|startup|company|firm))\s+({_WORD}(?:\s{_WORD})?)"
)
_NAME_PART = rf"[{_UPPER}][a-zà-ÿ]+(?:-[{_UPPER}][a-zà-ÿ]+)?"
_NAME_LINE = re.compile(rf"^{_NAME_PART}(?: {_NAME_PART}){{1,2}}$")
_EN_WORDS = re.compile(r"\b(?:the|we|our|would|please|people|and|for|looking|regards)\b")
_FR_WORDS = re.compile(r"\b(?:nous|notre|bonjour|pour|les|des|une|merci|souhaitons|cordialement)\b")

DEFAULT_CLOSING = "Bien cordialement,"
DEFAULT_SIGNATURE = "L'équipe BriefPilot"


def _make_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _resolve(day1: int, month1: int, year1: int | None, day2: int | None, month2: int | None,
             year2: int | None, today: date) -> tuple[date | None, date | None]:
    """Build start and end dates, inferring a missing year as the next occurrence."""
    if day2 is None or month2 is None:
        year = year1 or today.year
        start = _make_date(year, month1, day1)
        if start and year1 is None and start <= today:
            start = _make_date(year + 1, month1, day1)
        return start, None
    explicit = year2 or year1
    year = explicit or today.year
    start_year = year1 or (year - 1 if month1 > month2 and year2 else year)
    end_year = year2 or (start_year + 1 if month1 > month2 else start_year)
    start, end = _make_date(start_year, month1, day1), _make_date(end_year, month2, day2)
    if start and end and explicit is None and start <= today:
        start, end = _make_date(start_year + 1, month1, day1), _make_date(end_year + 1, month2, day2)
    return start, end


def _parse_dates(folded: str, today: date) -> tuple[date | None, date | None]:
    if _AMBIGUOUS.search(folded):
        return None, None
    m = _RANGE_FR.search(folded) or _RANGE_EN_DAY_FIRST.search(folded)
    if m:
        d1, m1, y1, d2, m2, y2 = m.groups()
        month2 = MONTHS[m2]
        return _resolve(int(d1), MONTHS[m1] if m1 else month2, int(y1) if y1 else None,
                        int(d2), month2, int(y2) if y2 else None, today)
    m = _RANGE_EN_MONTH_FIRST.search(folded)
    if m:
        m1, d1, m2, d2, y2 = m.groups()
        month1 = MONTHS[m1]
        return _resolve(int(d1), month1, None, int(d2), MONTHS[m2] if m2 else month1,
                        int(y2) if y2 else None, today)
    numeric = _NUMERIC.findall(folded)
    if numeric:
        dates = [_make_date(int(y), int(mo), int(d)) for d, mo, y in numeric[:2]]
        return dates[0], dates[1] if len(dates) > 1 else None
    m = _START_ONLY.search(folded)
    if m:
        d1, m1, y1 = m.groups()
        return _resolve(int(d1), MONTHS[m1], int(y1) if y1 else None, None, None, None, today)
    return None, None


def _parse_nights(folded: str) -> int | None:
    m = _NIGHTS.search(folded)
    if m:
        raw = m.group(1)
        return int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
    m = _DAYS.search(folded)
    if m and int(m.group(1)) >= 2:
        return int(m.group(1)) - 1
    return None


def _parse_contact_name(text: str) -> str | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[-6:]:
        if _NAME_LINE.match(line):
            return line
    return None


def _knowledge_line(knowledge: str, label: str, default: str) -> str:
    m = re.search(rf"^\W*{label}\s*:\s*(.+?)\s*$", knowledge or "", re.MULTILINE | re.IGNORECASE)
    return m.group(1) if m else default


_SHORTER = re.compile(r"\b(?:courte?s?|brefs?|breves?|concise?s?|shorter|short|brief)\b")
_MENTION = re.compile(r"^\s*(?:et\s+)?(?:mentionn\w*|parle\w*\s+de|mention)\s+(.+?)\s*$", re.IGNORECASE)


def _read_instruction(instruction: str | None) -> tuple[bool, list[str]]:
    """What this rule based stand-in understands of an operator instruction:
    "plus court" and "mentionne X". Everything else is ignored."""
    shorter, mentions = False, []
    for part in re.split(r"[,;.\n]+", instruction or ""):
        if _SHORTER.search(fold(part)):
            shorter = True
        match = _MENTION.match(part)
        if match:
            mentions.append(match.group(1))
    return shorter, mentions


class FakeLLM(LLM):
    name = "FakeLLM"
    model = None

    def extract(self, text: str, today: date) -> LLMResult:
        folded = re.sub(r"[ \t\u00a0\u202f]+", " ", fold(text))
        start, end = _parse_dates(folded, today)
        nights = _parse_nights(folded)
        if start and end is None and nights:
            end = start + timedelta(days=nights)

        group_size = None
        for pattern in _GROUP_PATTERNS:
            m = pattern.search(folded)
            if m:
                group_size = int(m.group(1))
                break

        budget = None
        m = _BUDGET.search(folded)
        if m:
            budget = float(m.group(1).replace(" ", "").replace(",", "."))

        meeting_room = None
        if _NO_ROOM.search(folded):
            meeting_room = False
        elif _ROOM.search(folded):
            meeting_room = True

        email = EMAIL_RE.search(text)
        company = _COMPANY.search(text)
        english = len(_EN_WORDS.findall(folded)) > len(_FR_WORDS.findall(folded))
        data = {
            "company": company.group(1) if company else None,
            "contact_name": _parse_contact_name(text),
            "contact_email": email.group(0) if email else None,
            "group_size": group_size,
            "start_date": start.isoformat() if start else None,
            "end_date": end.isoformat() if end else None,
            "nights": nights,
            "region_preference": find_region(text),
            "budget_per_person_eur": budget,
            "activities_wanted": find_activities(text),
            "meeting_room_needed": meeting_room,
            "in_scope": _OUT_OF_SCOPE.search(folded) is None,
            "language": "en" if english else "fr",
        }
        return LLMResult(data=data)

    def rank(self, brief: dict[str, Any], venues: list[dict[str, Any]]) -> LLMResult:
        wanted = brief.get("activities_wanted") or []

        def shared(venue: dict[str, Any]) -> list[str]:
            return [a for a in wanted if a in venue.get("activities", [])]

        ordered = sorted(venues, key=lambda v: (-len(shared(v)), v["price_per_person"], v["id"]))
        ranking = []
        for venue in ordered:
            common = shared(venue)
            if brief.get("language") == "en":
                reason = ("This venue offers " + ", ".join(common) + ", as you requested." if common
                          else "This venue offers a setting suited to the size of your group.")
            elif common:
                reason = "Ce lieu propose " + ", ".join(common) + ", comme vous le souhaitez."
            else:
                reason = "Ce lieu offre un cadre adapté à la taille de votre groupe."
            ranking.append({"venue_id": venue["id"], "reason": reason})
        return LLMResult(data={"ranking": ranking})

    def draft(self, context: dict[str, Any], knowledge: str, instruction: str | None = None) -> LLMResult:
        shorter, mentions = _read_instruction(instruction)
        if context.get("language") == "en":
            return self._draft_en(context, knowledge, shorter, mentions)
        extra = "".join(f"À noter : {topic}.\n\n" for topic in mentions)
        available = set(context.get("placeholders", []))
        closing = _knowledge_line(knowledge, "Formule de fin", DEFAULT_CLOSING)
        signature = _knowledge_line(knowledge, "Signature", DEFAULT_SIGNATURE)
        footer = f"{closing}\n{signature}"
        kind = context.get("kind")

        if kind == "decline":
            subject = "Votre demande auprès de BriefPilot"
            body = (
                "{greeting}\n\n"
                "Merci pour votre message et pour l'intérêt que vous portez à nos lieux.\n\n"
                "Nous organisons exclusivement des séminaires d'entreprise clés en main. Votre projet ne "
                "correspond pas à ce cadre et nous ne pourrons pas y donner suite.\n\n"
                + ("" if shorter else "Nous vous souhaitons une belle réussite dans votre projet.\n\n")
                + extra + footer
            )
        elif kind == "clarification":
            subject = "Votre demande de séminaire : quelques précisions"
            body = (
                "{greeting}\n\n"
                "Merci pour votre demande. Afin de vous adresser une proposition adaptée, il nous manque "
                "les informations suivantes :\n\n"
                "{missing_fields_list}\n\n"
                + ("" if shorter else
                   "Dès réception de ces éléments, nous reviendrons vers vous avec une sélection de lieux.\n\n")
                + extra + footer
            )
        else:
            subject = "Votre séminaire du {start_date} au {end_date} : notre proposition"
            about = " concernant le séminaire de {company}" if "company" in available else ""
            thanks = "" if shorter else f"Merci pour votre demande{about}. "
            parts = [
                "{greeting}",
                f"{thanks}Pour votre groupe de {{group_size}} personnes, du "
                "{start_date} au {end_date} ({nights_label}), voici notre sélection de lieux privatisés.",
            ]
            if "region_note" in available:
                parts.append("{region_note}")
            for i in range(1, int(context.get("candidate_count", 0)) + 1):
                parts.append(
                    f"Option {i} : {{venue_{i}_name}}, à {{venue_{i}_city}} ({{venue_{i}_region}})\n"
                    + ("" if shorter else f"{{venue_{i}_reason}}\n") +
                    f"Tarif : {{venue_{i}_total}} au total, soit {{venue_{i}_price_per_person}} par personne, "
                    "frais de service inclus."
                )
            parts.append(
                "Ces tarifs restent à confirmer selon la disponibilité au moment de la réservation." if shorter else
                "Ces tarifs sont établis pour vos dates et restent à confirmer selon la disponibilité au "
                "moment de la réservation. Souhaitez-vous que nous posions une option sur l'un de ces lieux ?"
            )
            parts.extend(f"À noter : {topic}." for topic in mentions)
            parts.append(footer)
            body = "\n\n".join(parts)
        return LLMResult(data={"subject": subject, "body": body})

    def _draft_en(self, context: dict[str, Any], knowledge: str, shorter: bool, mentions: list[str]) -> LLMResult:
        """The same three drafts in English. The signature still comes from the knowledge pages."""
        available = set(context.get("placeholders", []))
        footer = "Kind regards,\n" + _knowledge_line(knowledge, "Signature", DEFAULT_SIGNATURE)
        notes = [f"Please note: {topic}." for topic in mentions]
        kind = context.get("kind")

        if kind == "decline":
            subject = "Your request to BriefPilot"
            parts = [
                "{greeting}",
                "Thank you for your message and for your interest in our venues.",
                "We only organise turnkey corporate seminars. Your project is outside this scope and we will "
                "not be able to take it further.",
            ]
            if not shorter:
                parts.append("We wish you every success with your project.")
        elif kind == "clarification":
            subject = "Your seminar request: a few details"
            parts = [
                "{greeting}",
                "Thank you for your request. To send you a suitable proposal, we still need the following "
                "information:",
                "{missing_fields_list}",
            ]
            if not shorter:
                parts.append("As soon as we receive these details, we will come back to you with a selection "
                             "of venues.")
        else:
            subject = "Your seminar from {start_date} to {end_date}: our proposal"
            about = " about the {company} seminar" if "company" in available else ""
            thanks = "" if shorter else f"Thank you for your request{about}. "
            parts = [
                "{greeting}",
                f"{thanks}For your group of {{group_size}} people, from {{start_date}} to {{end_date}} "
                "({nights_label}), here is our selection of privatised venues.",
            ]
            if "region_note" in available:
                parts.append("{region_note}")
            for i in range(1, int(context.get("candidate_count", 0)) + 1):
                parts.append(
                    f"Option {i}: {{venue_{i}_name}}, in {{venue_{i}_city}} ({{venue_{i}_region}})\n"
                    + ("" if shorter else f"{{venue_{i}_reason}}\n") +
                    f"Rate: {{venue_{i}_total}} in total, that is {{venue_{i}_price_per_person}} per person, "
                    "service fee included."
                )
            parts.append(
                "These rates are subject to availability at the time of booking." if shorter else
                "These rates are calculated for your dates and are subject to availability at the time of "
                "booking. Would you like us to place an option on one of these venues?"
            )
        return LLMResult(data={"subject": subject, "body": "\n\n".join([*parts, *notes, footer])})
