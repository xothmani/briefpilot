"""Configuration loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_MAX_RPM = 8
DEFAULT_NOTION_CACHE_SECONDS = 600.0
DEFAULT_SENDER = "propositions@briefpilot.example"
# Date the demo dataset was written against. Tests and the evaluation pin
# "today" to it so the demo requests stay in the future.
DEMO_REFERENCE_DATE = date(2026, 11, 15)


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


@dataclass(frozen=True)
class Settings:
    data_dir: Path = BASE_DIR / "data"
    runtime_dir: Path | None = None
    outbox_dir: Path | None = None
    gemini_api_key: str | None = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    llm_timeout_seconds: float = 30.0
    gemini_max_rpm: int = DEFAULT_GEMINI_MAX_RPM
    airtable_token: str | None = None
    airtable_base_id: str | None = None
    gmail_address: str | None = None
    gmail_app_password: str | None = None
    notion_token: str | None = None
    notion_page_id: str | None = None
    notion_cache_seconds: float = DEFAULT_NOTION_CACHE_SECONDS
    webhook_secret: str | None = None
    sender: str = DEFAULT_SENDER
    today: date | None = None
    eval_throttle_seconds: float = 20.0

    @property
    def venues_path(self) -> Path:
        return self.data_dir / "venues.json"

    @property
    def requests_path(self) -> Path:
        return self.data_dir / "requests.json"

    @property
    def knowledge_dir(self) -> Path:
        return self.data_dir / "knowledge"

    @property
    def runtime_path(self) -> Path:
        return self.runtime_dir or self.data_dir / "runtime"

    @property
    def outbox_path(self) -> Path:
        return self.outbox_dir or self.data_dir / "outbox"

    def current_date(self) -> date:
        return self.today or date.today()

    @property
    def use_gemini(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def use_airtable(self) -> bool:
        return bool(self.airtable_token and self.airtable_base_id)

    @property
    def use_gmail(self) -> bool:
        return bool(self.gmail_address and self.gmail_app_password)

    @property
    def use_notion(self) -> bool:
        return bool(self.notion_token and self.notion_page_id)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        """Build settings from the process environment.

        When `env` is None the .env file at the project root is loaded first.
        Passing a mapping skips the .env file, which keeps tests hermetic.
        """
        if env is None:
            load_dotenv(BASE_DIR / ".env")
            env = os.environ

        def get(name: str) -> str | None:
            return _clean(env.get(name))

        data_dir = Path(get("BRIEFPILOT_DATA_DIR") or BASE_DIR / "data")
        today_raw = get("BRIEFPILOT_TODAY")
        return cls(
            data_dir=data_dir,
            gemini_api_key=get("GEMINI_API_KEY"),
            gemini_model=get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
            llm_timeout_seconds=float(get("LLM_TIMEOUT_SECONDS") or 30),
            gemini_max_rpm=int(get("GEMINI_MAX_RPM") or DEFAULT_GEMINI_MAX_RPM),
            airtable_token=get("AIRTABLE_TOKEN"),
            airtable_base_id=get("AIRTABLE_BASE_ID"),
            gmail_address=get("GMAIL_ADDRESS"),
            gmail_app_password=get("GMAIL_APP_PASSWORD"),
            notion_token=get("NOTION_TOKEN"),
            notion_page_id=get("NOTION_PAGE_ID"),
            notion_cache_seconds=float(get("NOTION_CACHE_SECONDS") or DEFAULT_NOTION_CACHE_SECONDS),
            webhook_secret=get("WEBHOOK_SECRET"),
            sender=get("BRIEFPILOT_SENDER") or DEFAULT_SENDER,
            today=date.fromisoformat(today_raw) if today_raw else None,
            eval_throttle_seconds=float(get("EVAL_THROTTLE_SECONDS") or 20),
        )
