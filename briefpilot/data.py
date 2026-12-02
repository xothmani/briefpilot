"""Loaders for the demo data files."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter

from .models import DemoRequest, Venue

_VENUES = TypeAdapter(list[Venue])
_REQUESTS = TypeAdapter(list[DemoRequest])


def load_venues(path: Path) -> list[Venue]:
    return _VENUES.validate_python(json.loads(Path(path).read_text(encoding="utf-8")))


def load_demo_requests(path: Path) -> list[DemoRequest]:
    return _REQUESTS.validate_python(json.loads(Path(path).read_text(encoding="utf-8")))
