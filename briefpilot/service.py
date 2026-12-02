"""Application service: runs the flow and handles the human decisions."""

from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from typing import Any

from .config import Settings
from .drafting import all_passed, sanitize, verify
from .graph import MSG_UNEXPECTED, REASON_INITIAL, FlowDeps, build_graph
from .knowledge.base import Knowledge, KnowledgeBundle
from .knowledge.local import LocalKnowledge
from .llm.base import LLM
from .llm.fake import FakeLLM
from .masking import get_logger
from .models import Candidate, Check, DraftKind, DraftVersion, LogEvent, Proposal, SeminarBrief, Status, utcnow
from .outbox.base import Outbox, OutboxError
from .outbox.file import FileOutbox
from .rules import (MAX_CANDIDATES, BriefCorrectionError, correct_brief, eligible_venues, price_candidates, route)
from .store.base import Store, StoreError
from .store.local import LocalStore

logger = get_logger("briefpilot.service")

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
APPROVABLE = {Status.TO_VALIDATE, Status.MISSING_INFO, Status.OUT_OF_SCOPE, Status.ERROR}
FINAL = {Status.APPROVED, Status.REJECTED}
LOCKED = FINAL | {Status.NEW}
DELETABLE = {Status.ERROR, Status.REJECTED}
DUPLICATE_WINDOW_SECONDS = 60.0
MAX_INSTRUCTION_LENGTH = 500
MSG_INTERRUPTED = ("Le traitement de cette demande a été interrompu par un redémarrage du serveur. "
                   "Cliquez sur « Relancer l'analyse » pour la traiter à nouveau.")
REASON_HUMAN_EDIT = "Texte modifié à la main avant approbation"


class ServiceError(Exception):
    """Base class of errors whose message is in French and safe to show."""

    http_status = 400

    def __init__(self, message: str, checks: list[Check] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.checks = checks or []


class NotFoundError(ServiceError):
    http_status = 404


class InvalidStateError(ServiceError):
    http_status = 409


class VerificationError(ServiceError):
    http_status = 422


class AdapterError(ServiceError):
    http_status = 502


def build_llm(settings: Settings) -> LLM:
    if settings.use_gemini:
        from .llm.gemini import GeminiClient
        from .llm.limiter import RateLimiter

        return GeminiClient(settings.gemini_api_key, settings.gemini_model, settings.llm_timeout_seconds,
                            limiter=RateLimiter(settings.gemini_max_rpm))
    return FakeLLM()


def build_store(settings: Settings) -> Store:
    if settings.use_airtable:
        from .store.airtable import AirtableStore

        return AirtableStore(settings.airtable_token, settings.airtable_base_id)
    return LocalStore(settings.runtime_path, settings.venues_path)


def build_outbox(settings: Settings) -> Outbox:
    if settings.use_gmail:
        from .outbox.gmail import GmailDraftOutbox

        return GmailDraftOutbox(settings.gmail_address, settings.gmail_app_password)
    return FileOutbox(settings.outbox_path, settings.sender)


def build_knowledge(settings: Settings) -> Knowledge:
    local = LocalKnowledge(settings.knowledge_dir)
    if settings.use_notion:
        from .knowledge.notion import NotionKnowledge

        return NotionKnowledge(settings.notion_token, settings.notion_page_id, fallback=local,
                               cache_seconds=settings.notion_cache_seconds)
    return local


class Pipeline:
    def __init__(self, settings: Settings, store: Store, outbox: Outbox, llm: LLM, knowledge: Knowledge) -> None:
        self.settings = settings
        self.store = store
        self.outbox = outbox
        self.llm = llm
        self.knowledge = knowledge
        self._lock = threading.Lock()
        self._correction_lock = threading.Lock()
        self._clock = time.monotonic
        self._recent: dict[str, tuple[str, float]] = {}   # text digest -> (request id, time of submission)
        self._graph = build_graph(FlowDeps(llm=llm, store=store, knowledge=knowledge, today=settings.current_date))

    @classmethod
    def from_settings(cls, settings: Settings) -> "Pipeline":
        return cls(settings, build_store(settings), build_outbox(settings), build_llm(settings),
                   build_knowledge(settings))

    # ------------------------------------------------------------------ flow

    def process(self, text: str, request_id: str | None = None) -> tuple[Proposal, bool]:
        """Run the flow once for a request. Returns (proposal, already_processed).

        A request id is processed once. Without an id, the exact same text submitted again
        within 60 seconds returns the request created the first time.
        """
        generated = request_id is None
        request_id = request_id or f"req-{uuid.uuid4().hex[:10]}"
        if not REQUEST_ID_RE.match(request_id):
            raise ServiceError("Identifiant de demande invalide : lettres, chiffres, tirets, points et "
                               "soulignés uniquement, 64 caractères au plus.")
        if not text or not text.strip():
            raise ServiceError("Le texte de la demande est vide.")
        try:
            digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
            with self._lock:
                now = self._clock()
                self._recent = {key: value for key, value in self._recent.items()
                                if now - value[1] < DUPLICATE_WINDOW_SECONDS}
                if generated and digest in self._recent:
                    recent = self.store.get_proposal(self._recent[digest][0])
                    if recent is not None:
                        return recent, True
                existing = self.store.get_proposal(request_id)
                if existing is not None:
                    return existing, True
                self._recent[digest] = (request_id, now)
                placeholder = Proposal(request_id=request_id, request_text=text, status=Status.NEW)
                self.store.save_proposal(placeholder)
            try:
                state = self._graph.invoke({
                    "request_id": request_id, "text": text, "created_at": placeholder.created_at,
                    "started": time.perf_counter(),
                })
                return state["proposal"], False
            except StoreError:
                raise
            except Exception:
                logger.exception("flow crashed for request %s", request_id)
                failed = placeholder.model_copy(update={
                    "status": Status.ERROR, "error": MSG_UNEXPECTED, "updated_at": utcnow()})
                self.store.save_proposal(failed)
                return failed, False
        except StoreError as exc:
            raise AdapterError(f"Stockage indisponible ({self.store.name}). {exc}") from exc

    def retry(self, request_id: str) -> Proposal:
        """Run the whole flow again, extraction included, on a request in status Erreur."""
        with self._correction_lock:
            proposal = self.get(request_id)
            if proposal.status is not Status.ERROR:
                raise InvalidStateError("Seule une demande en erreur peut être relancée (statut actuel : "
                                        f"{proposal.status.value}).")
            started_at, t0 = utcnow(), time.perf_counter()
            self._log(request_id, "retry", started_at, t0, "ok", input_summary="previous_status=Erreur",
                      output_summary=f"previous_error={proposal.error}")
            fresh = proposal.model_copy(update={"brief_corrected": False, "human_recipient": None})
            return self._rerun(fresh, "extract", "Nouvelle analyse après une erreur")

    def delete(self, request_id: str) -> None:
        with self._correction_lock:
            proposal = self.get(request_id)
            if proposal.status not in DELETABLE:
                raise InvalidStateError("Seules les demandes en erreur ou rejetées peuvent être supprimées "
                                        f"(statut actuel : {proposal.status.value}).")
            self._guard(lambda: self.store.delete_proposal(request_id))
            with self._lock:
                self._recent = {key: value for key, value in self._recent.items() if value[0] != request_id}
            logger.info("request %s deleted (status %s)", request_id, proposal.status.value)

    def recover_interrupted(self) -> list[str]:
        """Mark the requests left in "Nouvelle" by a stopped server as errors. Called at startup."""
        recovered = []
        for proposal in self.list():
            if proposal.status is not Status.NEW:
                continue
            started_at, t0 = utcnow(), time.perf_counter()
            self._save(proposal.model_copy(update={
                "status": Status.ERROR, "error": MSG_INTERRUPTED, "updated_at": utcnow()}))
            self._log(proposal.request_id, "recover", started_at, t0, "error",
                      input_summary="status=Nouvelle at startup", error="processing interrupted by a server restart")
            recovered.append(proposal.request_id)
        return recovered

    # ------------------------------------------------------- human decisions

    def approve(self, request_id: str, subject: str | None = None, body: str | None = None) -> Proposal:
        proposal = self.get(request_id)
        if proposal.status not in APPROVABLE or not proposal.email_body or proposal.draft_kind is None:
            raise InvalidStateError(
                f"Cette demande ne peut pas être approuvée (statut actuel : {proposal.status.value}).")
        edited = (subject is not None and subject != proposal.email_subject) or \
                 (body is not None and body != proposal.email_body)
        final_subject = " ".join(sanitize(subject if subject is not None else proposal.email_subject).split())
        final_body = sanitize(body if body is not None else proposal.email_body)
        started_at, t0 = utcnow(), time.perf_counter()
        # Edited or not, the text that leaves is always verified again.
        checks = verify(proposal.draft_kind, final_subject, final_body, proposal.recipient, proposal.request_text,
                        proposal.brief, proposal.candidates, proposal.region_relaxed, proposal.human_recipient,
                        proposal.forbidden_words)
        if not all_passed(checks):
            failed = [c for c in checks if not c.passed]
            self._log(request_id, "approve", started_at, t0, "failed", input_summary=f"edited={edited}",
                      output_summary=f"approval blocked, failed={[c.name for c in failed]}")
            raise VerificationError(
                "Le brouillon ne passe pas les vérifications : " + " ".join(c.detail for c in failed), checks)

        versions = self._history(proposal)
        if edited:
            versions.append(DraftVersion(number=len(versions) + 1, author="human", reason=REASON_HUMAN_EDIT,
                                         subject=final_subject, body=final_body, kind=proposal.draft_kind,
                                         verified=True))
        try:
            reference = self.outbox.create_draft(request_id, proposal.recipient, final_subject, final_body)
        except OutboxError as exc:
            self._log(request_id, "approve", started_at, t0, "error", error=str(exc))
            raise AdapterError(f"Le brouillon n'a pas pu être créé ({self.outbox.name}). {exc}") from exc
        approved = proposal.model_copy(update={
            "email_subject": final_subject, "email_body": final_body, "checks": checks,
            "status": Status.APPROVED, "outbox_ref": reference, "error": None, "updated_at": utcnow(),
            "draft_versions": versions,
        })
        self._save(approved)
        self._log(request_id, "approve", started_at, t0, "ok",
                  input_summary=f"edited={edited}", output_summary=f"draft created by {self.outbox.name}")
        return approved

    def reject(self, request_id: str, reason: str | None = None) -> Proposal:
        proposal = self.get(request_id)
        if proposal.status in FINAL:
            raise InvalidStateError(
                f"Cette demande ne peut plus être rejetée (statut actuel : {proposal.status.value}).")
        started_at, t0 = utcnow(), time.perf_counter()
        rejected = proposal.model_copy(update={
            "status": Status.REJECTED, "reject_reason": (reason or "").strip() or None, "updated_at": utcnow()})
        self._save(rejected)
        self._log(request_id, "reject", started_at, t0, "ok", input_summary=f"previous_status={proposal.status.value}",
                  output_summary="no draft created")
        return rejected

    # ----------------------------------------------------- human corrections

    def correct_brief(self, request_id: str, changes: dict[str, Any]) -> Proposal:
        """Apply human corrections to the brief, then rerun match, rank, price, draft and verify.

        The extraction step is not run again: the flow starts at "route" with the corrected brief.
        """
        with self._correction_lock:
            proposal = self._correctable(request_id)
            started_at, t0 = utcnow(), time.perf_counter()
            try:
                brief, changed = correct_brief(proposal.brief or SeminarBrief(), changes,
                                               self.settings.current_date())
            except BriefCorrectionError as exc:
                raise ServiceError(str(exc)) from exc
            if not changed:
                raise ServiceError("Aucun champ du brief n'a été modifié.")
            self._log(request_id, "brief_edit", started_at, t0, "ok", input_summary=f"fields={sorted(changed)}",
                      output_summary="; ".join(f"{name}: {old} -> {new}" for name, (old, new) in changed.items()))
            update: dict[str, Any] = {"brief_corrected": True}
            if "contact_email" in changed:
                update["human_recipient"] = brief.contact_email
            reason = "Recalcul après correction du brief par un humain (" + ", ".join(sorted(changed)) + ")"
            return self._rerun(proposal.model_copy(update=update), "route", reason, brief=brief)

    def available_venues(self, request_id: str) -> list[Candidate]:
        """Venues that pass the filters and are not in the selection, priced by code."""
        proposal = self.get(request_id)
        if not self.venues_editable(proposal):
            return []
        return self._available(proposal)

    def remove_venue(self, request_id: str, venue_id: str) -> Proposal:
        with self._correction_lock:
            proposal = self._venue_correctable(request_id)
            started_at, t0 = utcnow(), time.perf_counter()
            removed = next((c for c in proposal.candidates if c.venue.id == venue_id), None)
            if removed is None:
                raise NotFoundError("Ce lieu ne fait pas partie des lieux proposés.")
            kept = [c for c in proposal.candidates if c.venue.id != venue_id]
            if not kept:
                raise ServiceError("Impossible de retirer le dernier lieu proposé : ajoutez d'abord un autre lieu.")
            self._log(request_id, "venue_remove", started_at, t0, "ok",
                      input_summary=f"removed={venue_id} ({removed.venue.name})",
                      output_summary=f"selection={[c.venue.id for c in kept]}")
            return self._redraft(proposal, f"Lieu retiré par un humain : {removed.venue.name}", candidates=kept)

    def add_venue(self, request_id: str, venue_id: str) -> Proposal:
        with self._correction_lock:
            proposal = self._venue_correctable(request_id)
            started_at, t0 = utcnow(), time.perf_counter()
            if len(proposal.candidates) >= MAX_CANDIDATES:
                raise ServiceError(f"{MAX_CANDIDATES} lieux au plus par proposition : retirez d'abord un lieu.")
            added = next((c for c in self._available(proposal) if c.venue.id == venue_id), None)
            if added is None:
                raise ServiceError("Ce lieu ne passe pas les filtres de la demande ou est déjà proposé.")
            candidates = [*proposal.candidates, added]
            self._log(request_id, "venue_add", started_at, t0, "ok",
                      input_summary=f"added={venue_id} ({added.venue.name})",
                      output_summary=f"selection={[c.venue.id for c in candidates]}, {venue_id}: "
                                     f"total={added.total_price:.2f}, per_person={added.price_per_person:.2f}")
            return self._redraft(proposal, f"Lieu ajouté par un humain : {added.venue.name}", candidates=candidates)

    def regenerate(self, request_id: str, instruction: str | None = None) -> Proposal:
        """Write the draft again. The instruction is extra guidance for the wording only:
        brief, venues, prices and status rules are untouched, and verify runs on the result."""
        instruction = " ".join((instruction or "").split())
        if len(instruction) > MAX_INSTRUCTION_LENGTH:
            raise ServiceError(f"La consigne est trop longue ({MAX_INSTRUCTION_LENGTH} caractères au plus).")
        with self._correction_lock:
            proposal = self._correctable(request_id)
            started_at, t0 = utcnow(), time.perf_counter()
            self._draft_plan(proposal)
            self._log(request_id, "regenerate", started_at, t0, "ok",
                      input_summary=f"instruction={instruction!r}" if instruction else "no instruction")
            reason = (f"Régénération demandée par un humain, consigne : {instruction}" if instruction
                      else "Régénération demandée par un humain, sans consigne")
            return self._redraft(proposal, reason, instruction=instruction or None)

    def _correctable(self, request_id: str) -> Proposal:
        proposal = self.get(request_id)
        if proposal.status in LOCKED:
            raise InvalidStateError(
                f"Cette demande ne peut plus être corrigée (statut actuel : {proposal.status.value}).")
        return proposal

    @staticmethod
    def venues_editable(proposal: Proposal) -> bool:
        return bool(proposal.status not in LOCKED and proposal.candidates and proposal.brief
                    and route(proposal.brief).complete)

    def can_regenerate(self, proposal: Proposal) -> bool:
        if proposal.status in LOCKED:
            return False
        try:
            self._draft_plan(proposal)
        except InvalidStateError:
            return False
        return True

    def _venue_correctable(self, request_id: str) -> Proposal:
        proposal = self._correctable(request_id)
        if not self.venues_editable(proposal):
            raise InvalidStateError("Cette demande n'a pas de lieux proposés à modifier.")
        return proposal

    def _available(self, proposal: Proposal) -> list[Candidate]:
        chosen = {c.venue.id for c in proposal.candidates}
        venues = eligible_venues(proposal.brief, self._guard(self.store.list_venues), proposal.region_relaxed)
        return price_candidates(proposal.brief, [v for v in venues if v.id not in chosen])

    @staticmethod
    def _draft_plan(proposal: Proposal) -> tuple[DraftKind, Status | None]:
        """Which draft the brief calls for, and the status that goes with it. Decided by code."""
        decision = route(proposal.brief) if proposal.brief else None
        if decision is None or decision.draft_kind is None or (decision.complete and not proposal.candidates):
            raise InvalidStateError("Aucun brouillon ne peut être rédigé pour cette demande : corrigez d'abord "
                                    "le brief.")
        return decision.draft_kind, decision.status

    def _redraft(self, proposal: Proposal, reason: str, candidates: list[Candidate] | None = None,
                 instruction: str | None = None) -> Proposal:
        kind, status = self._draft_plan(proposal)
        return self._rerun(
            proposal, "draft", reason, brief=proposal.brief, draft_kind=kind, status=status,
            candidates=proposal.candidates if candidates is None else candidates,
            region_relaxed=proposal.region_relaxed, instruction=instruction)

    def _history(self, proposal: Proposal) -> list[DraftVersion]:
        """The stored versions, seeded with the current draft for requests older than the history."""
        versions = list(proposal.draft_versions)
        if not versions and proposal.email_body:
            versions.append(DraftVersion(
                number=1, author="agent", reason=REASON_INITIAL, created_at=proposal.updated_at,
                subject=proposal.email_subject, body=proposal.email_body, kind=proposal.draft_kind,
                verified=all_passed(proposal.checks)))
        return versions

    def _rerun(self, proposal: Proposal, entry: str, reason: str, **state: Any) -> Proposal:
        previous = proposal.model_copy(update={"draft_versions": self._history(proposal)})
        try:
            try:
                result = self._graph.invoke({
                    "request_id": proposal.request_id, "text": proposal.request_text,
                    "created_at": proposal.created_at, "started": time.perf_counter(), "entry": entry,
                    "previous": previous, "version_reason": reason,
                    "tokens_in": proposal.tokens_in, "tokens_out": proposal.tokens_out, **state,
                })
                return result["proposal"]
            except StoreError:
                raise
            except Exception:
                logger.exception("correction flow crashed for request %s", proposal.request_id)
                failed = previous.model_copy(update={
                    "status": Status.ERROR, "error": MSG_UNEXPECTED, "updated_at": utcnow()})
                self.store.save_proposal(failed)
                return failed
        except StoreError as exc:
            raise AdapterError(f"Stockage indisponible ({self.store.name}). {exc}") from exc

    # ----------------------------------------------------------------- reads

    def get(self, request_id: str) -> Proposal:
        if not REQUEST_ID_RE.match(request_id):
            raise NotFoundError("Demande introuvable.")
        proposal = self._guard(lambda: self.store.get_proposal(request_id))
        if proposal is None:
            raise NotFoundError("Demande introuvable.")
        return proposal

    def list(self) -> list[Proposal]:
        return self._guard(self.store.list_proposals)

    def logs(self, request_id: str) -> list[LogEvent]:
        return self._guard(lambda: self.store.get_logs(request_id))

    def refresh_knowledge(self) -> KnowledgeBundle:
        """Clear the knowledge cache and read the pages again. Never raises: Notion falls back to local files."""
        return self.knowledge.refresh()

    def metrics(self) -> dict[str, Any]:
        proposals = self.list()
        durations = [p.duration_ms for p in proposals if p.duration_ms is not None]
        return {
            "total": len(proposals),
            "by_status": {s.value: sum(1 for p in proposals if p.status is s) for s in Status},
            "average_duration_ms": round(sum(durations) / len(durations), 1) if durations else None,
            "tokens_in": sum(p.tokens_in or 0 for p in proposals),
            "tokens_out": sum(p.tokens_out or 0 for p in proposals),
        }

    def health(self) -> dict[str, Any]:
        demo = not (self.settings.use_gemini or self.settings.use_airtable or self.settings.use_gmail
                    or self.settings.use_notion)
        return {
            "status": "ok",
            "mode": "demo" if demo else "connected",
            "store": self.store.name,
            "outbox": self.outbox.name,
            "llm": self.llm.name,
            "knowledge": self.knowledge.name,
            "model": self.llm.model,
        }

    # --------------------------------------------------------------- helpers

    def _guard(self, call):
        try:
            return call()
        except StoreError as exc:
            raise AdapterError(f"Stockage indisponible ({self.store.name}). {exc}") from exc

    def _save(self, proposal: Proposal) -> None:
        self._guard(lambda: self.store.save_proposal(proposal))

    def _log(self, request_id: str, step: str, started_at, t0: float, status: str, input_summary: str = "",
             output_summary: str = "", error: str | None = None) -> None:
        event = LogEvent(request_id=request_id, step=step, started_at=started_at,
                         duration_ms=int((time.perf_counter() - t0) * 1000), status=status,
                         input_summary=input_summary, output_summary=output_summary, error=error)
        try:
            self.store.add_log(event)
        except StoreError:
            logger.warning("could not store the %s log event of request %s", step, request_id)
