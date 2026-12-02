"""Create the 4 knowledge pages under NOTION_PAGE_ID from data/knowledge/*.md.

Needs NOTION_TOKEN and NOTION_PAGE_ID in .env. Pages that already exist are skipped.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from briefpilot.config import Settings  # noqa: E402
from briefpilot.knowledge.notion import NotionClient, NotionError, setup_pages  # noqa: E402


def main() -> int:
    settings = Settings.from_env()
    if not settings.use_notion:
        print("NOTION_TOKEN and NOTION_PAGE_ID must be set in .env.", file=sys.stderr)
        return 2
    try:
        summary = setup_pages(NotionClient(settings.notion_token), settings.notion_page_id, settings.knowledge_dir)
    except NotionError as exc:
        print(f"Notion setup failed: {exc}. Check the token and that the page is shared with the integration.",
              file=sys.stderr)
        return 1
    print(f"Pages created: {', '.join(summary['created']) or 'none'}")
    print(f"Pages already present: {', '.join(summary['skipped']) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
