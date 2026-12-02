"""Knowledge read from the markdown files in data/knowledge/."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .base import Knowledge, KnowledgeBundle, KnowledgePage


def split_title(markdown: str, fallback: str) -> tuple[str, str]:
    """Use the first heading as the page title and return the remaining text."""
    lines = markdown.strip().splitlines()
    if lines and lines[0].startswith("#"):
        return lines[0].lstrip("#").strip() or fallback, "\n".join(lines[1:]).strip()
    return fallback, markdown.strip()


class LocalKnowledge(Knowledge):
    name = "LocalKnowledge"

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def load(self) -> KnowledgeBundle:
        pages = []
        if self.directory.is_dir():
            for path in sorted(self.directory.glob("*.md")):
                title, text = split_title(path.read_text(encoding="utf-8"), path.stem)
                edited = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
                pages.append(KnowledgePage(title=title, text=text, last_edited=edited))
        return KnowledgeBundle(source=self.name, pages=pages)
