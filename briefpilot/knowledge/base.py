"""Knowledge base interface: writing guidance a non-developer can edit.

Knowledge is guidance for wording only. It is passed to the draft step and
nowhere else, so it cannot change a price, a filter or a status.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..vocab import fold

_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+(.*\S)\s*$")
_QUOTED_RE = re.compile(r'["“«]\s*([^"”»\n]+?)\s*["”»]')
MAX_ENTRY_LENGTH = 80


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class KnowledgePage:
    title: str
    text: str
    last_edited: datetime | None = None
    url: str | None = None


@dataclass
class KnowledgeBundle:
    source: str
    pages: list[KnowledgePage] = field(default_factory=list)
    warning: str | None = None
    loaded_at: datetime = field(default_factory=_now)

    @property
    def titles(self) -> list[str]:
        return [page.title for page in self.pages]

    @property
    def text(self) -> str:
        return "\n\n".join(f"## {page.title}\n{page.text}".strip() for page in self.pages)


class Knowledge(ABC):
    name: str = "Knowledge"

    @abstractmethod
    def load(self) -> KnowledgeBundle:
        """Return the current knowledge pages."""

    def refresh(self) -> KnowledgeBundle:
        """Forget anything cached and read the pages again."""
        return self.load()


def is_forbidden_page(title: str) -> bool:
    """The page listing words to avoid: "Mots et tournures à éviter"."""
    return "eviter" in fold(title)


def forbidden_entries(pages: list[KnowledgePage]) -> list[str]:
    """Words and phrases a draft must not contain, one entry per bullet of the "à éviter" page.

    A bullet is either the entry itself ("feedback"), the entry followed by a colon and an
    explanation ("ASAP : préférer au plus vite"), or one or several quoted entries followed by
    an explanation ("promo", "remise" : aucun geste commercial). Text after the colon is never
    an entry.
    """
    entries: list[str] = []
    for page in pages:
        if not is_forbidden_page(page.title):
            continue
        for line in page.text.splitlines():
            match = _BULLET_RE.match(line)
            if not match:
                continue
            content = match.group(1)
            quotes = list(_QUOTED_RE.finditer(content))
            colon = next((index for index, char in enumerate(content)
                          if char == ":" and not any(q.start() <= index < q.end() for q in quotes)), len(content))
            found = [q.group(1) for q in quotes if q.start() < colon] or [content[:colon].strip(" .;,")]
            for entry in found:
                entry = " ".join(entry.split())
                if entry and len(entry) <= MAX_ENTRY_LENGTH and fold(entry) not in {fold(e) for e in entries}:
                    entries.append(entry)
    return entries
