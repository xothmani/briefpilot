"""Empty data/runtime and data/outbox so a demo starts from a clean list.

Usage: python scripts/reset_demo.py [--yes]

Only local files are removed. Airtable records, Gmail drafts and Notion pages are not touched.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from briefpilot.config import Settings  # noqa: E402


def count_files(directory: Path) -> int:
    return sum(1 for path in directory.rglob("*") if path.is_file()) if directory.is_dir() else 0


def empty(directory: Path) -> int:
    """Delete everything inside a directory and keep the directory. Returns the number of files removed."""
    removed = count_files(directory)
    if directory.is_dir():
        for path in directory.iterdir():
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
    return removed


def reset(settings: Settings) -> dict[str, int]:
    return {"runtime": empty(settings.runtime_path), "outbox": empty(settings.outbox_path)}


def main(argv: list[str] | None = None, settings: Settings | None = None, ask=input) -> int:
    parser = argparse.ArgumentParser(description="Empty data/runtime and data/outbox.")
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = parser.parse_args(argv)
    settings = settings or Settings.from_env()
    runtime, outbox = settings.runtime_path, settings.outbox_path
    print(f"This deletes {count_files(runtime)} file(s) in {runtime} and {count_files(outbox)} file(s) in {outbox}.")
    if not args.yes and ask("Continue? [y/N] ").strip().lower() not in ("y", "yes", "o", "oui"):
        print("Nothing was deleted.")
        return 1
    summary = reset(settings)
    print(f"Done: {summary['runtime']} file(s) removed from runtime, {summary['outbox']} from outbox.")
    if settings.use_airtable:
        print("Note: AIRTABLE_TOKEN is set, so requests live in Airtable. This script does not delete them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
