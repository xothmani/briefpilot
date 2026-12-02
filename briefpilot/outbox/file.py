"""Outbox writing .eml drafts to data/outbox/."""

from __future__ import annotations

from pathlib import Path

from .base import Outbox, OutboxError, build_message


class FileOutbox(Outbox):
    name = "FileOutbox"

    def __init__(self, directory: Path, sender: str) -> None:
        self.directory = Path(directory)
        self.sender = sender

    def create_draft(self, request_id: str, to: str, subject: str, body: str) -> str:
        message = build_message(self.sender, to, subject, body, request_id)
        path = self.directory / f"{request_id}.eml"
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(message.as_bytes())
        except OSError as exc:
            raise OutboxError(f"Impossible d'écrire le fichier du brouillon : {exc}") from exc
        return str(path)
