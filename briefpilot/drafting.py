"""Draft assembly and verification.

The LLM writes prose with placeholders. This module owns every value that
replaces a placeholder, and checks the final text before a human sees it.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Any

from .masking import EMAIL_RE
from .models import Candidate, Check, DraftKind, SeminarBrief
from .rules import missing_required
from .vocab import fold

MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
             "octobre", "novembre", "décembre"]
MISSING_LABELS = {
    "group_size": "le nombre de participants",
    "start_date": "les dates de votre séjour (arrivée et départ)",
    "end_date": "la date de fin de votre séjour ou le nombre de nuits",
}
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
             "October", "November", "December"]
MISSING_LABELS_EN = {
    "group_size": "the number of participants",
    "start_date": "the dates of your stay (arrival and departure)",
    "end_date": "the end date of your stay or the number of nights",
}
DEFAULT_REASON = {"fr": "Ce lieu correspond aux critères de votre demande.",
                  "en": "This venue matches the criteria of your request."}
LANGUAGE_NAMES = {"fr": "français", "en": "anglais"}
# Frequent words that exist in one of the two languages only, used to recognise the language of a draft.
_WORDS_FR = {"le", "la", "les", "des", "du", "au", "et", "est", "une", "vous", "votre", "vos", "nous", "notre",
             "nos", "pour", "avec", "bonjour", "merci", "lieu", "lieux", "soit", "sont", "ces", "voici"}
_WORDS_EN = {"the", "and", "your", "you", "we", "our", "for", "of", "to", "is", "are", "with", "this", "these",
             "hello", "dear", "thank", "regards", "venue", "venues", "would", "will", "here", "per"}
_WORD_RE = re.compile(r"[a-zà-öø-ÿ]+")
PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")
LEFTOVER_RE = re.compile(r"\{[^{}\n]*\}")
_SEP = "   "
# Thousands may be separated by a space, a dot or a comma (14 504,00 € and 14,504.00 EUR).
AMOUNT_RE = re.compile(
    rf"(?<![\d.,])(\d{{1,3}}(?:[{_SEP}.,]\d{{3}})+|\d+)(?:[.,](\d{{1,2}}))?(?![\d])[{_SEP}]?(?:€|euros?\b|EUR\b)",
    re.IGNORECASE,
)
PREFIX_AMOUNT_RE = re.compile(rf"(?:€|EUR)[{_SEP}]?(\d{{1,3}}(?:[{_SEP}.,]\d{{3}})+|\d+)(?:[.,](\d{{1,2}}))?(?!\d)")
DISCOUNT_RE = re.compile(
    r"\b(?:remises?|réductions?|reductions?|rabais|ristournes?|discounts?|promo\w*|gratuit\w*|offert\w*"
    r"|rebates?|complimentary|free of charge|for free)\b",
    re.IGNORECASE,
)


def format_eur(value: float, language: str = "fr") -> str:
    """Money format: 14 504,00 € in French, 14,504.00 EUR in English."""
    cents = int((Decimal(str(value)) * 100).to_integral_value())
    euros, rest = divmod(cents, 100)
    if language == "en":
        return f"{euros:,}.{rest:02d} EUR"
    return f"{euros:,}".replace(",", " ") + f",{rest:02d} €"


def format_date_fr(value: date) -> str:
    day = "1er" if value.day == 1 else str(value.day)
    return f"{day} {MONTHS_FR[value.month - 1]} {value.year}"


def format_date(value: date, language: str = "fr") -> str:
    if language == "en":
        return f"{value.day} {MONTHS_EN[value.month - 1]} {value.year}"
    return format_date_fr(value)


def region_note(region: str, language: str = "fr") -> str:
    if language == "en":
        return (
            f"None of our venues in {region} matches your criteria for these dates. "
            "We have therefore widened our search to other regions."
        )
    return (
        f"Aucun de nos lieux en {region} ne correspond à vos critères pour ces dates. "
        "Nous avons donc élargi notre recherche à d'autres régions."
    )


def missing_labels(brief: SeminarBrief) -> list[str]:
    missing = missing_required(brief)
    if "start_date" in missing:
        missing = [name for name in missing if name != "end_date"]
    labels = MISSING_LABELS_EN if reply_language(brief) == "en" else MISSING_LABELS
    return [labels[name] for name in missing]


def reply_language(brief: SeminarBrief | None) -> str:
    """The draft is written in the language of the request: English, or French by default."""
    return "en" if brief is not None and brief.language == "en" else "fr"


def find_forbidden(text: str, entries: list[str]) -> list[str]:
    """The forbidden words or phrases present in a text, whatever their case or accents."""
    folded = fold(text)
    return [entry for entry in entries
            if re.search(rf"(?<![a-z0-9]){re.escape(fold(entry))}(?![a-z0-9])", folded)]


def language_scores(text: str) -> dict[str, int]:
    words = _WORD_RE.findall(text.lower())
    return {"fr": sum(word in _WORDS_FR for word in words), "en": sum(word in _WORDS_EN for word in words)}


def build_values(kind: DraftKind, brief: SeminarBrief, candidates: list[Candidate],
                 region_relaxed: bool) -> dict[str, str]:
    """Every value code is willing to inject, keyed by placeholder name."""
    language = reply_language(brief)
    hello = "Hello" if language == "en" else "Bonjour"
    values = {"greeting": f"{hello} {brief.contact_name}," if brief.contact_name else f"{hello},"}
    if brief.contact_name:
        values["contact_name"] = brief.contact_name
    if brief.company:
        values["company"] = brief.company
    if kind is DraftKind.CLARIFICATION:
        values["missing_fields_list"] = "\n".join(f"- {label}" for label in missing_labels(brief))
    if kind is not DraftKind.PROPOSAL:
        return values

    assert brief.group_size and brief.start_date and brief.end_date and brief.nights
    values["group_size"] = str(brief.group_size)
    values["start_date"] = format_date(brief.start_date, language)
    values["end_date"] = format_date(brief.end_date, language)
    night = "night" if language == "en" else "nuit"
    values["nights_label"] = f"1 {night}" if brief.nights == 1 else f"{brief.nights} {night}s"
    if region_relaxed and brief.region_preference:
        values["region_note"] = region_note(brief.region_preference, language)
    for index, candidate in enumerate(candidates, start=1):
        prefix = f"venue_{index}_"
        values[prefix + "name"] = candidate.venue.name
        values[prefix + "city"] = candidate.venue.nearest_city
        values[prefix + "region"] = candidate.venue.region
        values[prefix + "reason"] = candidate.reason or DEFAULT_REASON[language]
        values[prefix + "total"] = format_eur(candidate.total_price, language)
        values[prefix + "price_per_person"] = format_eur(candidate.price_per_person, language)
    return values


def build_context(kind: DraftKind, brief: SeminarBrief, candidates: list[Candidate],
                  region_relaxed: bool, values: dict[str, str]) -> dict[str, Any]:
    """What the LLM receives to write the draft. It contains no amount."""
    return {
        "kind": kind.value,
        "language": reply_language(brief),
        "placeholders": list(values),
        "candidate_count": len(candidates),
        "region_relaxed": region_relaxed,
        "activities_wanted": brief.activities_wanted,
        "meeting_room_needed": brief.meeting_room_needed,
        "missing_information": missing_labels(brief) if kind is DraftKind.CLARIFICATION else [],
        "venues": [
            {"position": i, "activities": c.venue.activities, "meeting_rooms": c.venue.meeting_rooms}
            for i, c in enumerate(candidates, start=1)
        ],
    }


def sanitize(text: str) -> str:
    """House style: no em or en dashes, no runs of blank lines."""
    text = re.sub(r"\s*[—–]\s*", ", ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def fill(template: str, values: dict[str, str]) -> str:
    """Replace known placeholders. Unknown ones are left for verify to catch."""
    filled = PLACEHOLDER_RE.sub(lambda m: values.get(m.group(1), m.group(0)), template)
    return sanitize(filled)


def _to_cents(whole: str, decimals: str | None) -> int:
    digits = re.sub(r"\D", "", whole)
    return int(digits) * 100 + int((decimals or "0").ljust(2, "0"))


def find_amounts(text: str) -> list[int]:
    """Every money amount written in a text, in cents."""
    found = [_to_cents(m.group(1), m.group(2)) for m in AMOUNT_RE.finditer(text)]
    found += [_to_cents(m.group(1), m.group(2)) for m in PREFIX_AMOUNT_RE.finditer(text)]
    return found


def _cents(value: float) -> int:
    return int((Decimal(str(value)) * 100).to_integral_value())


def verify(kind: DraftKind, subject: str, body: str, recipient: str | None, request_text: str,
           brief: SeminarBrief | None, candidates: list[Candidate], region_relaxed: bool,
           human_recipient: str | None = None, forbidden_words: list[str] | None = None) -> list[Check]:
    """Check a final draft. A single failed check blocks the draft.

    The recipient must be written in the request, unless a human typed it
    in the brief correction form (human_recipient). forbidden_words comes from
    the knowledge page "Mots et tournures à éviter".
    """
    text = f"{subject}\n{body}"
    language = reply_language(brief)
    checks: list[Check] = []

    def add(name: str, label: str, passed: bool, detail: str = "") -> None:
        checks.append(Check(name=name, label=label, passed=passed, detail="" if passed else detail))

    add("not_empty", "Objet et message renseignés", bool(subject.strip() and body.strip()),
        "L'objet ou le message est vide.")

    leftovers = LEFTOVER_RE.findall(text)
    add("no_placeholder", "Aucun champ à compléter restant", not leftovers,
        "Champs non remplacés : " + ", ".join(sorted(set(leftovers))))

    allowed: set[int] = set()
    if kind is DraftKind.PROPOSAL:
        for candidate in candidates:
            allowed.update({_cents(candidate.total_price), _cents(candidate.price_per_person)})
    wrong = sorted({amount for amount in find_amounts(text) if amount not in allowed})
    add("amounts", "Montants identiques aux prix calculés", not wrong,
        "Montants non calculés par le système : " + ", ".join(format_eur(a / 100) for a in wrong))

    known = {m.group(0).lower() for m in EMAIL_RE.finditer(request_text)}
    from_human = bool(recipient) and bool(human_recipient) and recipient.lower() == human_recipient.lower()
    recipient_ok = bool(recipient) and (recipient.lower() in known or from_human)
    add("recipient", "Destinataire saisi par un humain" if from_human and recipient.lower() not in known
        else "Destinataire présent dans la demande", recipient_ok,
        "Aucune adresse e-mail trouvée dans la demande." if not recipient
        else "Le destinataire ne figure pas dans la demande.")

    discount = DISCOUNT_RE.search(text)
    add("no_discount", "Aucune remise ni offre non prévue", discount is None,
        f"Mention interdite : {discount.group(0)}" if discount else "")

    scores = language_scores(text)
    other = "fr" if language == "en" else "en"
    add("language", "Réponse rédigée dans la langue de la demande", scores[language] >= scores[other],
        f"Le message semble rédigé en {LANGUAGE_NAMES[other]} alors que la demande est en "
        f"{LANGUAGE_NAMES[language]}.")

    if forbidden_words:
        present = find_forbidden(text, forbidden_words)
        add("forbidden_words", "Aucun mot ni tournure à éviter", not present,
            "Mots ou tournures à éviter présents : " + ", ".join(f"« {entry} »" for entry in present))

    if kind is DraftKind.PROPOSAL:
        absent = [c.venue.name for c in candidates
                  if c.venue.name not in body or format_eur(c.total_price, language) not in body]
        add("candidates", "Tous les lieux retenus sont présentés avec leur prix", bool(candidates) and not absent,
            "Lieux absents ou sans prix : " + ", ".join(absent) if absent else "Aucun lieu retenu.")
        if region_relaxed and brief and brief.region_preference:
            add("region_note", "Élargissement de la région signalé au client",
                region_note(brief.region_preference, language) in body,
                "Le message ne signale pas que la recherche a été élargie à d'autres régions.")
    return checks


def all_passed(checks: list[Check]) -> bool:
    return bool(checks) and all(check.passed for check in checks)
