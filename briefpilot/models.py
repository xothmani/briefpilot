"""Pydantic models shared by the whole project."""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from .masking import mask_emails


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Status(str, Enum):
    NEW = "Nouvelle"
    MISSING_INFO = "Infos manquantes"
    OUT_OF_SCOPE = "Hors périmètre"
    MANUAL = "À traiter manuellement"
    TO_VALIDATE = "À valider"
    APPROVED = "Approuvée"
    REJECTED = "Rejetée"
    ERROR = "Erreur"


class DraftKind(str, Enum):
    PROPOSAL = "proposal"
    CLARIFICATION = "clarification"
    DECLINE = "decline"


class SeminarBrief(BaseModel):
    company: str | None = None
    contact_name: str | None = None
    contact_email: str | None = None
    group_size: int | None = Field(default=None, gt=0)
    start_date: date | None = None
    end_date: date | None = None
    nights: int | None = Field(default=None, ge=0)
    region_preference: str | None = None
    budget_per_person_eur: float | None = Field(default=None, gt=0)
    activities_wanted: list[str] = Field(default_factory=list)
    meeting_room_needed: bool | None = None
    missing_fields: list[str] = Field(default_factory=list)
    in_scope: bool = True
    language: str = "fr"

    @model_validator(mode="after")
    def _dates_coherent(self) -> "SeminarBrief":
        if self.start_date and self.end_date and self.end_date < self.start_date:
            raise ValueError("end_date is before start_date")
        return self


class DateRange(BaseModel):
    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> "DateRange":
        if self.end < self.start:
            raise ValueError("end is before start")
        return self


class Venue(BaseModel):
    id: str
    name: str
    region: str
    nearest_city: str
    capacity_min: int = Field(gt=0)
    capacity_max: int = Field(gt=0)
    bedrooms: int = Field(ge=0)
    price_per_person_per_night_eur: float = Field(gt=0)
    meeting_rooms: int = Field(ge=0)
    activities: list[str] = Field(default_factory=list)
    unavailable: list[DateRange] = Field(default_factory=list)

    @model_validator(mode="after")
    def _capacity_ordered(self) -> "Venue":
        if self.capacity_max < self.capacity_min:
            raise ValueError("capacity_max is below capacity_min")
        return self


class Candidate(BaseModel):
    venue: Venue
    total_price: float
    price_per_person: float
    reason: str = ""


class Check(BaseModel):
    name: str
    label: str
    passed: bool
    detail: str = ""


class KnowledgeRef(BaseModel):
    """A knowledge page as it was when a draft was written."""

    title: str
    last_edited: datetime | None = None
    url: str | None = None


class DraftVersion(BaseModel):
    """One version of a draft, kept so that every change stays traceable."""

    number: int
    author: str  # "agent" or "human"
    reason: str
    created_at: datetime = Field(default_factory=utcnow)
    subject: str = ""
    body: str = ""
    kind: DraftKind | None = None
    verified: bool = False


class Proposal(BaseModel):
    request_id: str
    request_text: str = ""
    brief: SeminarBrief | None = None
    candidates: list[Candidate] = Field(default_factory=list)
    email_subject: str = ""
    email_body: str = ""
    status: Status = Status.NEW
    checks: list[Check] = Field(default_factory=list)
    draft_kind: DraftKind | None = None
    recipient: str | None = None
    region_relaxed: bool = False
    knowledge_source: str | None = None
    knowledge_pages: list[KnowledgeRef] = Field(default_factory=list)
    knowledge_warning: str | None = None
    forbidden_words: list[str] = Field(default_factory=list)
    error: str | None = None
    reject_reason: str | None = None
    outbox_ref: str | None = None
    brief_corrected: bool = False
    human_recipient: str | None = None
    draft_versions: list[DraftVersion] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    duration_ms: int | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


class LogEvent(BaseModel):
    request_id: str
    step: str
    started_at: datetime = Field(default_factory=utcnow)
    duration_ms: int = 0
    status: str = "ok"
    input_summary: str = ""
    output_summary: str = ""
    tokens_in: int | None = None
    tokens_out: int | None = None
    error: str | None = None

    @field_validator("input_summary", "output_summary", "error", mode="before")
    @classmethod
    def _mask(cls, value: Any) -> Any:
        return mask_emails(value) if isinstance(value, str) else value


class ExpectedResult(BaseModel):
    status: Status
    brief: dict[str, Any] = Field(default_factory=dict)

    @field_validator("brief")
    @classmethod
    def _known_fields(cls, value: dict[str, Any]) -> dict[str, Any]:
        unknown = set(value) - set(SeminarBrief.model_fields)
        if unknown:
            raise ValueError(f"unknown brief fields: {sorted(unknown)}")
        SeminarBrief.model_validate(value)
        return value


class DemoRequest(BaseModel):
    id: str
    title: str
    text: str = Field(min_length=1)
    expected: ExpectedResult
