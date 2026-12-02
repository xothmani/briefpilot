"""Store interface: proposals, log events and the venue catalogue."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import LogEvent, Proposal, Venue


class StoreError(Exception):
    """The store could not read or write. The message is in French and safe to show to the operator."""


class Store(ABC):
    name: str = "Store"

    @abstractmethod
    def get_proposal(self, request_id: str) -> Proposal | None: ...

    @abstractmethod
    def save_proposal(self, proposal: Proposal) -> None: ...

    @abstractmethod
    def delete_proposal(self, request_id: str) -> None:
        """Remove a proposal and its log events."""

    @abstractmethod
    def list_proposals(self) -> list[Proposal]: ...

    @abstractmethod
    def add_log(self, event: LogEvent) -> None: ...

    @abstractmethod
    def get_logs(self, request_id: str) -> list[LogEvent]: ...

    @abstractmethod
    def list_venues(self) -> list[Venue]: ...
