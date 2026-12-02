"""Outbox interface. An outbox only ever creates drafts; nothing is sent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from email.message import EmailMessage
from email.utils import formatdate, make_msgid


class OutboxError(Exception):
    """The draft could not be created. The message is in French and safe to show to the operator."""


def build_message(sender: str, to: str, subject: str, body: str, request_id: str) -> EmailMessage:
    message = EmailMessage()
    message["From"] = sender
    message["To"] = to
    message["Subject"] = subject
    message["Date"] = formatdate(localtime=True)
    message["Message-ID"] = make_msgid(domain="briefpilot.example")
    message["X-BriefPilot-Request-Id"] = request_id
    # Mail clients open a message carrying this header as an editable draft.
    message["X-Unsent"] = "1"
    message.set_content(body)
    return message


class Outbox(ABC):
    name: str = "Outbox"

    @abstractmethod
    def create_draft(self, request_id: str, to: str, subject: str, body: str) -> str:
        """Create a draft and return a reference to it (path or mailbox)."""
