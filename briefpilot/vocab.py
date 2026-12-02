"""Controlled vocabulary: regions and activities, with their aliases."""

from __future__ import annotations

import re
import unicodedata

PACA = "Provence-Alpes-Côte d'Azur"
NOUVELLE_AQUITAINE = "Nouvelle-Aquitaine"
BRETAGNE = "Bretagne"
NORMANDIE = "Normandie"
ARA = "Auvergne-Rhône-Alpes"
OCCITANIE = "Occitanie"
BFC = "Bourgogne-Franche-Comté"
CVL = "Centre-Val de Loire"

REGIONS = [PACA, NOUVELLE_AQUITAINE, BRETAGNE, NORMANDIE, ARA, OCCITANIE, BFC, CVL]

# Order matters: the first region with a matching alias wins. PACA comes before
# ARA so that "Provence-Alpes" is not read as the Alps.
REGION_ALIASES: list[tuple[str, list[str]]] = [
    (PACA, ["provence", "paca", "cote d'azur", "aix-en-provence", "marseille", "cassis", "luberon"]),
    (NOUVELLE_AQUITAINE, ["nouvelle-aquitaine", "aquitaine", "bordeaux", "biarritz", "pays basque", "perigord", "dordogne"]),
    (BRETAGNE, ["bretagne", "brittany", "saint-malo", "rennes"]),
    (NORMANDIE, ["normandie", "normandy", "deauville", "etretat"]),
    (ARA, ["auvergne", "rhone-alpes", "alpes", "alps", "annecy", "lyon", "savoie"]),
    (OCCITANIE, ["occitanie", "montpellier", "toulouse", "carcassonne", "cevennes", "camargue", "nimes"]),
    (BFC, ["bourgogne", "burgundy", "franche-comte", "beaune", "dijon", "morvan"]),
    (CVL, ["centre-val de loire", "val de loire", "loire valley", "chateaux de la loire", "tours", "orleans", "sologne"]),
]

ACTIVITIES = [
    "team building", "randonnée", "dégustation de vins", "cours de cuisine", "yoga",
    "voile", "ski", "vélo", "spa", "golf", "kayak", "équitation", "surf",
]

ACTIVITY_ALIASES: list[tuple[str, list[str]]] = [
    ("team building", ["team building", "team-building", "teambuilding", "cohesion"]),
    ("randonnée", ["randonnee", "randonnees", "rando", "hiking", "hike"]),
    ("dégustation de vins", ["degustation", "oenologie", "oenologique", "wine tasting", "vignoble"]),
    ("cours de cuisine", ["cours de cuisine", "atelier cuisine", "atelier de cuisine", "cooking"]),
    ("yoga", ["yoga"]),
    ("voile", ["voile", "sailing", "catamaran"]),
    ("ski", ["ski"]),
    ("vélo", ["velo", "vtt", "cycling", "bike"]),
    ("spa", ["spa", "bien-etre", "wellness", "massage"]),
    ("golf", ["golf"]),
    ("kayak", ["kayak", "canoe"]),
    ("équitation", ["equitation", "cheval", "horse riding"]),
    ("surf", ["surf"]),
]


def fold(text: str) -> str:
    """Lowercase, strip accents and unify apostrophes for robust matching."""
    text = text.replace("’", "'").replace("œ", "oe").replace("Œ", "oe")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn").lower()


def _contains(folded_text: str, alias: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", folded_text) is not None


def find_region(text: str) -> str | None:
    """Return the canonical region mentioned in a text, or None."""
    folded = fold(text)
    for region, aliases in REGION_ALIASES:
        if _contains(folded, fold(region)) or any(_contains(folded, a) for a in aliases):
            return region
    return None


def normalize_region(value: str | None) -> str | None:
    """Map a free region label to a canonical region; unknown labels become None."""
    if not value:
        return None
    folded = fold(value.strip())
    for region in REGIONS:
        if fold(region) == folded:
            return region
    return find_region(value)


def find_activities(text: str) -> list[str]:
    folded = fold(text)
    return [name for name, aliases in ACTIVITY_ALIASES if any(_contains(folded, a) for a in aliases)]


def normalize_activities(values: list[str] | None) -> list[str]:
    """Map free activity labels to canonical ones, dropping unknown labels."""
    result: list[str] = []
    for value in values or []:
        if not isinstance(value, str):
            continue
        folded = fold(value.strip())
        match = next((a for a in ACTIVITIES if fold(a) == folded), None)
        if match is None:
            found = find_activities(value)
            match = found[0] if found else None
        if match and match not in result:
            result.append(match)
    return result
