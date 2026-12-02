"""Knowledge read from a Notion page and its child pages."""

from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import httpx

from ..masking import get_logger
from .base import Knowledge, KnowledgeBundle, KnowledgePage
from .local import split_title

logger = get_logger("briefpilot.notion")

API_URL = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"
CACHE_SECONDS = 600
MAX_DEPTH = 3
RICH_TEXT_LIMIT = 2000   # Notion limit for one rich text item
CHILDREN_LIMIT = 100     # Notion limit for the children of one request

_PREFIXES = {
    "heading_1": "# ", "heading_2": "## ", "heading_3": "### ", "bulleted_list_item": "- ",
    "numbered_list_item": "1. ", "to_do": "- ", "quote": "> ",
}


class NotionError(Exception):
    pass


def parse_time(value: Any) -> datetime | None:
    """Notion timestamps look like 2026-11-16T09:12:00.000Z."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def page_url(page_id: str) -> str:
    return "https://www.notion.so/" + page_id.replace("-", "")


def block_to_text(block: dict[str, Any]) -> str:
    """Plain text of one Notion block, with a light markdown prefix."""
    kind = block.get("type", "")
    if kind == "divider":
        return "---"
    rich = (block.get(kind) or {}).get("rich_text") or []
    text = "".join(item.get("plain_text", "") for item in rich)
    return _PREFIXES.get(kind, "") + text if text else ""


def markdown_to_blocks(markdown: str) -> list[dict[str, Any]]:
    """Convert simple markdown (headings, lists, paragraphs) to Notion blocks."""
    blocks = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("### "):
            kind, text = "heading_3", line[4:]
        elif line.startswith("## "):
            kind, text = "heading_2", line[3:]
        elif line.startswith("# "):
            kind, text = "heading_1", line[2:]
        elif line.startswith("- "):
            kind, text = "bulleted_list_item", line[2:]
        elif re.match(r"^\d+\. ", line):
            kind, text = "numbered_list_item", line.split(". ", 1)[1]
        else:
            kind, text = "paragraph", line
        chunks = [text[i:i + RICH_TEXT_LIMIT] for i in range(0, len(text), RICH_TEXT_LIMIT)]
        blocks.append({"object": "block", "type": kind,
                       kind: {"rich_text": [{"type": "text", "text": {"content": chunk}} for chunk in chunks]}})
    return blocks


class NotionClient:
    def __init__(self, token: str, transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(
            base_url=API_URL, timeout=20.0, transport=transport,
            headers={"Authorization": f"Bearer {token}", "Notion-Version": NOTION_VERSION},
        )

    def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise NotionError(f"Notion unreachable ({type(exc).__name__})") from exc
        if response.status_code >= 400:
            raise NotionError(f"Notion answered {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise NotionError("Notion returned an unreadable answer") from exc

    def children(self, block_id: str) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        cursor = None
        while True:
            params = {"page_size": CHILDREN_LIMIT}
            if cursor:
                params["start_cursor"] = cursor
            page = self.request("GET", f"/blocks/{block_id}/children", params=params)
            blocks.extend(page.get("results", []))
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not cursor:
                return blocks

    def page_info(self, page_id: str) -> tuple[str, datetime | None, str]:
        """Title, last edited time and link of a page."""
        page = self.request("GET", f"/pages/{page_id}")
        title = "Notion"
        for prop in (page.get("properties") or {}).values():
            if prop.get("type") == "title":
                title = "".join(item.get("plain_text", "") for item in prop.get("title", [])) or "Notion"
        return title, parse_time(page.get("last_edited_time")), page.get("url") or page_url(page_id)

    def page_title(self, page_id: str) -> str:
        return self.page_info(page_id)[0]


class NotionKnowledge(Knowledge):
    name = "NotionKnowledge"

    def __init__(self, token: str, page_id: str, fallback: Knowledge, transport: httpx.BaseTransport | None = None,
                 cache_seconds: float = CACHE_SECONDS, clock: Callable[[], float] = time.monotonic) -> None:
        self.page_id = page_id
        self.fallback = fallback
        self.client = NotionClient(token, transport)
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._cached: tuple[float, KnowledgeBundle] | None = None

    def refresh(self) -> KnowledgeBundle:
        self._cached = None
        return self.load()

    def load(self) -> KnowledgeBundle:
        """Read the pages from Notion, or from the cache while it is fresh.

        A cache of 0 second means every call reads Notion. When Notion cannot be read the
        local files are used instead, with a warning: knowledge never blocks a request.
        """
        now = self._clock()
        if self._cached and now - self._cached[0] < self._cache_seconds:
            return self._cached[1]
        try:
            title, edited, url = self.client.page_info(self.page_id)
            pages = self._read_page(self.page_id, title, 0, edited, url)
            if not pages:
                raise NotionError("the Notion page and its child pages are empty")
        except NotionError as exc:
            logger.warning("Notion knowledge unavailable, falling back to %s: %s", self.fallback.name, exc)
            bundle = self.fallback.load()
            return KnowledgeBundle(source=f"{bundle.source} (fallback from NotionKnowledge)", pages=bundle.pages,
                                   warning=str(exc))
        bundle = KnowledgeBundle(source=self.name, pages=pages)
        self._cached = (now, bundle)
        return bundle

    def _read_page(self, page_id: str, title: str, depth: int, edited: datetime | None = None,
                   url: str | None = None) -> list[KnowledgePage]:
        """Return the page itself (when it has text) followed by its child pages."""
        lines: list[str] = []
        children: list[KnowledgePage] = []
        self._walk(self.client.children(page_id), lines, children, depth, "")
        text = "\n".join(lines).strip()
        page = KnowledgePage(title=title, text=text, last_edited=edited, url=url or page_url(page_id))
        return ([page] if text else []) + children

    def _walk(self, blocks: list[dict[str, Any]], lines: list[str], children: list[KnowledgePage], depth: int,
              indent: str) -> None:
        for block in blocks:
            if block.get("type") == "child_page":
                if depth < MAX_DEPTH:
                    title = (block.get("child_page") or {}).get("title") or "Sans titre"
                    children.extend(self._read_page(block["id"], title, depth + 1,
                                                    parse_time(block.get("last_edited_time"))))
                continue
            text = block_to_text(block)
            if text:
                lines.append(indent + text)
            if block.get("has_children") and len(indent) < 2 * MAX_DEPTH:
                self._walk(self.client.children(block["id"]), lines, children, depth, indent + "  ")


def setup_pages(client: NotionClient, page_id: str, knowledge_dir: Path) -> dict[str, list[str]]:
    """Create one child page per local markdown file. Existing titles are skipped."""
    existing = {(b.get("child_page") or {}).get("title") for b in client.children(page_id)
                if b.get("type") == "child_page"}
    created, skipped = [], []
    for path in sorted(Path(knowledge_dir).glob("*.md")):
        title, body = split_title(path.read_text(encoding="utf-8"), path.stem)
        if title in existing:
            skipped.append(title)
            continue
        client.request("POST", "/pages", json={
            "parent": {"page_id": page_id},
            "properties": {"title": {"title": [{"type": "text", "text": {"content": title}}]}},
            "children": markdown_to_blocks(body)[:CHILDREN_LIMIT],
        })
        created.append(title)
    return {"created": created, "skipped": skipped}
