"""Store backed by JSON files in data/runtime/."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from pydantic import ValidationError

from ..data import load_venues
from ..models import LogEvent, Proposal, Venue
from .base import Store, StoreError


class LocalStore(Store):
    name = "LocalStore"

    def __init__(self, runtime_dir: Path, venues_path: Path) -> None:
        self.proposals_dir = Path(runtime_dir) / "proposals"
        self.logs_dir = Path(runtime_dir) / "logs"
        self.venues_path = Path(venues_path)
        self._lock = threading.Lock()
        try:
            self.proposals_dir.mkdir(parents=True, exist_ok=True)
            self.logs_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StoreError(f"Impossible de créer le dossier de données : {exc}") from exc

    def _proposal_path(self, request_id: str) -> Path:
        return self.proposals_dir / f"{request_id}.json"

    def get_proposal(self, request_id: str) -> Proposal | None:
        path = self._proposal_path(request_id)
        if not path.exists():
            return None
        try:
            return Proposal.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise StoreError(f"Impossible de lire la demande {request_id} : fichier illisible.") from exc

    def save_proposal(self, proposal: Proposal) -> None:
        path = self._proposal_path(proposal.request_id)
        temporary = path.with_suffix(".json.tmp")
        try:
            with self._lock:
                temporary.write_text(proposal.model_dump_json(indent=2), encoding="utf-8")
                os.replace(temporary, path)
        except OSError as exc:
            raise StoreError(f"Impossible d'enregistrer la demande {proposal.request_id} : {exc}") from exc

    def delete_proposal(self, request_id: str) -> None:
        try:
            with self._lock:
                self._proposal_path(request_id).unlink(missing_ok=True)
                (self.logs_dir / f"{request_id}.jsonl").unlink(missing_ok=True)
        except OSError as exc:
            raise StoreError(f"Impossible de supprimer la demande {request_id} : {exc}") from exc

    def list_proposals(self) -> list[Proposal]:
        proposals = []
        for path in self.proposals_dir.glob("*.json"):
            try:
                proposals.append(Proposal.model_validate_json(path.read_text(encoding="utf-8")))
            except (OSError, ValidationError) as exc:
                raise StoreError(f"Impossible de lire {path.name} : fichier illisible.") from exc
        return sorted(proposals, key=lambda p: p.created_at, reverse=True)

    def add_log(self, event: LogEvent) -> None:
        try:
            with self._lock, open(self.logs_dir / f"{event.request_id}.jsonl", "a", encoding="utf-8") as handle:
                handle.write(event.model_dump_json() + "\n")
        except OSError as exc:
            raise StoreError(f"Impossible d'écrire le journal de la demande {event.request_id} : {exc}") from exc

    def get_logs(self, request_id: str) -> list[LogEvent]:
        path = self.logs_dir / f"{request_id}.jsonl"
        if not path.exists():
            return []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            return [LogEvent.model_validate_json(line) for line in lines if line.strip()]
        except (OSError, ValidationError) as exc:
            raise StoreError(f"Impossible de lire le journal de la demande {request_id}.") from exc

    def list_venues(self) -> list[Venue]:
        try:
            return load_venues(self.venues_path)
        except (OSError, ValueError) as exc:
            raise StoreError(f"Impossible de charger le catalogue des lieux : {exc}") from exc
