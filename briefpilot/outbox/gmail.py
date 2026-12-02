"""Outbox creating Gmail drafts through IMAP APPEND. Nothing is ever sent."""

from __future__ import annotations

import imaplib
import re
import time
from typing import Any, Callable

from .base import Outbox, OutboxError, build_message

LIST_RE = re.compile(rb'^\((?P<flags>[^)]*)\)\s+(?:"[^"]*"|NIL)\s+(?P<name>.+?)\s*$')


def find_drafts_mailbox(lines: list[Any]) -> str | None:
    """Return the mailbox carrying the \\Drafts special-use flag in an IMAP LIST answer."""
    for line in lines:
        if not isinstance(line, bytes):
            continue
        match = LIST_RE.match(line)
        if match and b"\\drafts" in match.group("flags").lower().split():
            return match.group("name").decode("utf-8", errors="replace")
    return None


class GmailDraftOutbox(Outbox):
    name = "GmailDraftOutbox"

    def __init__(self, address: str, app_password: str, host: str = "imap.gmail.com", port: int = 993,
                 imap_factory: Callable[[str, int], Any] = imaplib.IMAP4_SSL) -> None:
        self.address = address
        self._password = app_password
        self.host, self.port = host, port
        self._factory = imap_factory

    def create_draft(self, request_id: str, to: str, subject: str, body: str) -> str:
        message = build_message(self.address, to, subject, body, request_id)
        connection = None
        try:
            connection = self._factory(self.host, self.port)
            connection.login(self.address, self._password)
            status, lines = connection.list()
            mailbox = find_drafts_mailbox(lines or []) if status == "OK" else None
            if mailbox is None:
                raise OutboxError("Aucun dossier Brouillons n'a été trouvé dans la boîte Gmail.")
            target = mailbox if mailbox.startswith('"') or " " not in mailbox else f'"{mailbox}"'
            status, detail = connection.append(target, "(\\Draft)", imaplib.Time2Internaldate(time.time()),
                                               message.as_bytes())
            if status != "OK":
                raise OutboxError("Gmail a refusé l'enregistrement du brouillon.")
        except imaplib.IMAP4.error as exc:
            raise OutboxError("Connexion à Gmail refusée : vérifiez GMAIL_ADDRESS et GMAIL_APP_PASSWORD.") from exc
        except OSError as exc:
            raise OutboxError(f"Gmail est injoignable ({type(exc).__name__}).") from exc
        finally:
            if connection is not None:
                try:
                    connection.logout()
                except (imaplib.IMAP4.error, OSError):
                    pass
        return f"gmail:{mailbox.strip(chr(34))}"
