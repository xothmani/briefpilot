"""Create the Requests, Venues and Logs tables in an empty Airtable base and seed the venues.

Needs AIRTABLE_TOKEN and AIRTABLE_BASE_ID in .env. Safe to run several times.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from briefpilot.config import Settings  # noqa: E402
from briefpilot.data import load_venues  # noqa: E402
from briefpilot.store.airtable import AirtableClient, setup_base  # noqa: E402
from briefpilot.store.base import StoreError  # noqa: E402


def main() -> int:
    settings = Settings.from_env()
    if not settings.use_airtable:
        print("AIRTABLE_TOKEN and AIRTABLE_BASE_ID must be set in .env.", file=sys.stderr)
        return 2
    try:
        summary = setup_base(AirtableClient(settings.airtable_token, settings.airtable_base_id),
                             load_venues(settings.venues_path))
    except StoreError as exc:
        print(f"Airtable setup failed: {exc}", file=sys.stderr)
        return 1
    print(f"Tables created: {', '.join(summary['tables_created']) or 'none'}")
    print(f"Tables already present: {', '.join(summary['tables_existing']) or 'none'}")
    print(f"Venues added: {summary['venues_added']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
