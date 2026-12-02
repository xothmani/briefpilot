"""Store backed by an Airtable base (tables Requests, Venues, Logs)."""

from __future__ import annotations

import json
import time
from typing import Any, Callable

import httpx
from pydantic import ValidationError

from ..masking import get_logger
from ..models import LogEvent, Proposal, Venue
from .base import Store, StoreError

logger = get_logger("briefpilot.airtable")

API_URL = "https://api.airtable.com/v0"
REQUESTS, VENUES, LOGS = "Requests", "Venues", "Logs"
BATCH_SIZE = 10          # Airtable accepts at most 10 records per write
MAX_RETRIES = 2

_TEXT = {"type": "singleLineText"}
_LONG = {"type": "multilineText"}
_INT = {"type": "number", "options": {"precision": 0}}
_MONEY = {"type": "number", "options": {"precision": 2}}

# The first field of each table is its primary field.
TABLES: dict[str, list[dict[str, Any]]] = {
    REQUESTS: [
        {"name": "request_id", **_TEXT}, {"name": "status", **_TEXT}, {"name": "company", **_TEXT},
        {"name": "contact_email", **_TEXT}, {"name": "group_size", **_INT}, {"name": "created_at", **_TEXT},
        {"name": "updated_at", **_TEXT}, {"name": "payload", **_LONG},
    ],
    VENUES: [
        {"name": "id", **_TEXT}, {"name": "name", **_TEXT}, {"name": "region", **_TEXT},
        {"name": "nearest_city", **_TEXT}, {"name": "capacity_min", **_INT}, {"name": "capacity_max", **_INT},
        {"name": "bedrooms", **_INT}, {"name": "price_per_person_per_night_eur", **_MONEY},
        {"name": "meeting_rooms", **_INT}, {"name": "activities", **_LONG}, {"name": "unavailable", **_LONG},
    ],
    LOGS: [
        {"name": "event", **_TEXT}, {"name": "request_id", **_TEXT}, {"name": "step", **_TEXT},
        {"name": "started_at", **_TEXT}, {"name": "duration_ms", **_INT}, {"name": "status", **_TEXT},
        {"name": "payload", **_LONG},
    ],
}


def venue_to_fields(venue: Venue) -> dict[str, Any]:
    data = venue.model_dump(mode="json")
    data["activities"] = json.dumps(data["activities"], ensure_ascii=False)
    data["unavailable"] = json.dumps(data["unavailable"])
    return data


def fields_to_venue(fields: dict[str, Any]) -> Venue:
    data = dict(fields)
    data["activities"] = json.loads(data.get("activities") or "[]")
    data["unavailable"] = json.loads(data.get("unavailable") or "[]")
    return Venue.model_validate(data)


def _quote(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


class AirtableClient:
    """Thin HTTP wrapper turning every failure into a French StoreError."""

    def __init__(self, token: str, base_id: str, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.base_id = base_id
        self._sleep = sleep
        self._http = httpx.Client(base_url=API_URL, headers={"Authorization": f"Bearer {token}"},
                                  timeout=20.0, transport=transport)

    def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        attempt = 0
        while True:
            try:
                response = self._http.request(method, path, **kwargs)
            except httpx.HTTPError as exc:
                raise StoreError(f"Airtable est injoignable ({type(exc).__name__}).") from exc
            if response.status_code == 429 and attempt < MAX_RETRIES:
                attempt += 1
                self._sleep(1.0 * 2 ** (attempt - 1))
                continue
            break
        if response.status_code >= 400:
            hints = {401: "Jeton refusé : vérifiez AIRTABLE_TOKEN.",
                     403: "Accès refusé : vérifiez les droits du jeton sur la base.",
                     404: "Base ou table introuvable : vérifiez AIRTABLE_BASE_ID et lancez scripts/setup_airtable.py.",
                     422: "Requête refusée : la structure des tables ne correspond pas, relancez scripts/setup_airtable.py.",
                     429: "Trop de requêtes : réessayez dans un instant."}
            hint = hints.get(response.status_code, "Réessayez dans un instant.")
            raise StoreError(f"Airtable a répondu {response.status_code}. {hint}")
        try:
            return response.json()
        except ValueError as exc:
            raise StoreError("Airtable a renvoyé une réponse illisible.") from exc

    def records(self, table: str, formula: str | None = None, max_records: int | None = None) -> list[dict[str, Any]]:
        """Read every record of a table, following the pagination offsets."""
        records: list[dict[str, Any]] = []
        offset = None
        while True:
            params: dict[str, Any] = {}
            if formula:
                params["filterByFormula"] = formula
            if max_records:
                params["maxRecords"] = max_records
            if offset:
                params["offset"] = offset
            page = self.request("GET", f"/{self.base_id}/{table}", params=params)
            records.extend(page.get("records", []))
            offset = page.get("offset")
            if not offset:
                return records

    def create(self, table: str, rows: list[dict[str, Any]]) -> None:
        for start in range(0, len(rows), BATCH_SIZE):
            batch = [{"fields": fields} for fields in rows[start:start + BATCH_SIZE]]
            self.request("POST", f"/{self.base_id}/{table}", json={"records": batch, "typecast": True})

    def delete(self, table: str, record_ids: list[str]) -> None:
        for start in range(0, len(record_ids), BATCH_SIZE):
            self.request("DELETE", f"/{self.base_id}/{table}",
                         params=[("records[]", record_id) for record_id in record_ids[start:start + BATCH_SIZE]])

    def upsert(self, table: str, key: str, fields: dict[str, Any]) -> None:
        self.request("PATCH", f"/{self.base_id}/{table}", json={
            "performUpsert": {"fieldsToMergeOn": [key]}, "records": [{"fields": fields}], "typecast": True})


class AirtableStore(Store):
    name = "AirtableStore"

    def __init__(self, token: str, base_id: str, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.client = AirtableClient(token, base_id, transport, sleep)

    @staticmethod
    def _proposal(record: dict[str, Any]) -> Proposal:
        try:
            return Proposal.model_validate_json(record["fields"]["payload"])
        except (KeyError, ValidationError) as exc:
            raise StoreError("Un enregistrement de la table Requests est illisible.") from exc

    def get_proposal(self, request_id: str) -> Proposal | None:
        records = self.client.records(REQUESTS, f"{{request_id}}={_quote(request_id)}", max_records=1)
        return self._proposal(records[0]) if records else None

    def save_proposal(self, proposal: Proposal) -> None:
        brief = proposal.brief
        self.client.upsert(REQUESTS, "request_id", {
            "request_id": proposal.request_id,
            "status": proposal.status.value,
            "company": (brief.company if brief else None) or "",
            "contact_email": (brief.contact_email if brief else None) or "",
            "group_size": brief.group_size if brief else None,
            "created_at": proposal.created_at.isoformat(),
            "updated_at": proposal.updated_at.isoformat(),
            "payload": proposal.model_dump_json(),
        })

    def delete_proposal(self, request_id: str) -> None:
        formula = f"{{request_id}}={_quote(request_id)}"
        for table in (LOGS, REQUESTS):
            self.client.delete(table, [record["id"] for record in self.client.records(table, formula)])

    def list_proposals(self) -> list[Proposal]:
        proposals = [self._proposal(r) for r in self.client.records(REQUESTS) if r.get("fields", {}).get("payload")]
        return sorted(proposals, key=lambda p: p.created_at, reverse=True)

    def add_log(self, event: LogEvent) -> None:
        self.client.create(LOGS, [{
            "event": f"{event.request_id} / {event.step}",
            "request_id": event.request_id,
            "step": event.step,
            "started_at": event.started_at.isoformat(),
            "duration_ms": event.duration_ms,
            "status": event.status,
            "payload": event.model_dump_json(),
        }])

    def get_logs(self, request_id: str) -> list[LogEvent]:
        records = self.client.records(LOGS, f"{{request_id}}={_quote(request_id)}")
        try:
            events = [LogEvent.model_validate_json(r["fields"]["payload"]) for r in records]
        except (KeyError, ValidationError) as exc:
            raise StoreError("Un enregistrement de la table Logs est illisible.") from exc
        return sorted(events, key=lambda e: e.started_at)

    def list_venues(self) -> list[Venue]:
        try:
            venues = [fields_to_venue(r["fields"]) for r in self.client.records(VENUES)]
        except (KeyError, ValueError) as exc:
            raise StoreError("Un lieu de la table Venues est illisible.") from exc
        if not venues:
            raise StoreError("La table Venues est vide : lancez scripts/setup_airtable.py.")
        return sorted(venues, key=lambda v: v.id)


def setup_base(client: AirtableClient, venues: list[Venue]) -> dict[str, Any]:
    """Create the missing tables and seed the missing venues. Safe to run again."""
    meta_path = f"/meta/bases/{client.base_id}/tables"
    existing = {table["name"] for table in client.request("GET", meta_path).get("tables", [])}
    created = []
    for name, fields in TABLES.items():
        if name not in existing:
            client.request("POST", meta_path, json={"name": name, "fields": fields})
            created.append(name)
    known = {record.get("fields", {}).get("id") for record in client.records(VENUES)}
    missing = [venue_to_fields(v) for v in venues if v.id not in known]
    client.create(VENUES, missing)
    return {"tables_created": created, "tables_existing": sorted(existing & set(TABLES)), "venues_added": len(missing)}
