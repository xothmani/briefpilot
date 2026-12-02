"""Shared fixtures. Every test is offline and uses FakeLLM and local files."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from briefpilot.config import DEMO_REFERENCE_DATE, Settings
from briefpilot.data import load_demo_requests, load_venues

REPO_DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture
def today() -> date:
    return DEMO_REFERENCE_DATE


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=REPO_DATA,
        runtime_dir=tmp_path / "runtime",
        outbox_dir=tmp_path / "outbox",
        today=DEMO_REFERENCE_DATE,
    )


@pytest.fixture(scope="session")
def venues():
    return load_venues(REPO_DATA / "venues.json")


@pytest.fixture(scope="session")
def demo_requests():
    return load_demo_requests(REPO_DATA / "requests.json")


@pytest.fixture
def pipeline(settings):
    from briefpilot.knowledge.local import LocalKnowledge
    from briefpilot.llm.fake import FakeLLM
    from briefpilot.outbox.file import FileOutbox
    from briefpilot.service import Pipeline
    from briefpilot.store.local import LocalStore

    return Pipeline(
        settings,
        LocalStore(settings.runtime_path, settings.venues_path),
        FileOutbox(settings.outbox_path, settings.sender),
        FakeLLM(),
        LocalKnowledge(settings.knowledge_dir),
    )


@pytest.fixture
def by_id(demo_requests):
    return {request.id: request for request in demo_requests}
