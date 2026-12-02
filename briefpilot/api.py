"""HTTP API and the single server-rendered page."""

from __future__ import annotations

import hmac
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from fastapi import FastAPI, Form, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from .config import Settings
from .data import load_demo_requests
from .drafting import format_date_fr, format_eur
from .masking import get_logger
from .models import Candidate, LogEvent, Proposal
from .rules import EDITABLE_FIELDS
from .service import LOCKED, MAX_INSTRUCTION_LENGTH, Pipeline, ServiceError
from .vocab import ACTIVITIES, REGIONS

logger = get_logger("briefpilot.api")
PACKAGE_DIR = Path(__file__).resolve().parent

BRIEF_LABELS = [
    ("company", "Entreprise"), ("contact_name", "Contact"), ("contact_email", "E-mail"),
    ("group_size", "Participants"), ("start_date", "Arrivée"), ("end_date", "Départ"), ("nights", "Nuits"),
    ("region_preference", "Région souhaitée"), ("budget_per_person_eur", "Budget par personne"),
    ("activities_wanted", "Activités souhaitées"), ("meeting_room_needed", "Salle de réunion"),
    ("language", "Langue de la demande"),
]
STEP_LABELS = {
    "extract": "Extraction", "route": "Orientation", "match": "Recherche de lieux", "rank": "Classement",
    "price": "Calcul des prix", "draft": "Rédaction", "verify": "Vérification", "save": "Enregistrement",
    "approve": "Approbation", "reject": "Rejet",
    "brief_edit": "Brief corrigé par un humain", "venue_remove": "Lieu retiré par un humain",
    "venue_add": "Lieu ajouté par un humain", "regenerate": "Régénération demandée par un humain",
    "retry": "Analyse relancée", "recover": "Traitement interrompu",
}
FALLBACK_LABEL = "Consignes locales (Notion indisponible)"
AUTHOR_LABELS = {"agent": "Agent", "human": "Humain"}
LOG_STATUS_LABELS = {"ok": "OK", "error": "Erreur", "fallback": "Repli", "failed": "Échec"}
KIND_LABELS = {"proposal": "Proposition", "clarification": "Demande de précisions", "decline": "Refus poli"}
STATUS_CLASSES = {
    "Nouvelle": "new", "Infos manquantes": "missing", "Hors périmètre": "out", "À traiter manuellement": "manual",
    "À valider": "review", "Approuvée": "approved", "Rejetée": "rejected", "Erreur": "error",
}
EDITABLE = {"À valider", "Infos manquantes", "Hors périmètre", "Erreur"}
FINAL = {"Approuvée", "Rejetée"}


class WebhookRequest(BaseModel):
    request_id: str | None = Field(default=None, max_length=64)
    text: str = Field(min_length=1, max_length=20000)


class ApproveRequest(BaseModel):
    subject: str | None = Field(default=None, max_length=300)
    body: str | None = Field(default=None, max_length=20000)


class RejectRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=1000)


class BriefCorrectionRequest(BaseModel):
    """Corrected brief fields. Only the fields present in the payload are changed; null clears a field."""

    group_size: int | None = None
    start_date: date | None = None
    end_date: date | None = None
    region_preference: str | None = Field(default=None, max_length=100)
    budget_per_person_eur: float | None = None
    activities_wanted: list[str] | None = Field(default=None, max_length=20)
    meeting_room_needed: bool | None = None
    contact_name: str | None = Field(default=None, max_length=120)
    contact_email: str | None = Field(default=None, max_length=254)


class VenueRequest(BaseModel):
    venue_id: str = Field(min_length=1, max_length=64)


class RegenerateRequest(BaseModel):
    instruction: str | None = Field(default=None, max_length=MAX_INSTRUCTION_LENGTH)


def _brief_rows(proposal: Proposal) -> list[dict[str, Any]]:
    brief = proposal.brief
    if brief is None:
        return []
    rows = []
    for name, label in BRIEF_LABELS:
        value = getattr(brief, name)
        if value is None or value == []:
            text = "Aucune précisée" if name == "activities_wanted" else "Non précisé"
        elif name in ("start_date", "end_date"):
            text = format_date_fr(value)
        elif name == "budget_per_person_eur":
            text = format_eur(value)
        elif name == "activities_wanted":
            text = ", ".join(value)
        elif name == "meeting_room_needed":
            text = "Oui" if value else "Non"
        elif name == "language":
            text = {"fr": "Français", "en": "Anglais"}.get(value, value)
        else:
            text = str(value)
        rows.append({"name": name, "label": label, "value": text, "missing": name in brief.missing_fields,
                     "raw": value, "editable": name in EDITABLE_FIELDS})
    return rows


def knowledge_label(source: str | None) -> str:
    if not source:
        return "Inconnue"
    if "fallback" in source:
        return FALLBACK_LABEL
    return "Notion" if source.startswith("Notion") else "Fichiers locaux"


def _timeline(proposal: Proposal, logs: list[LogEvent]) -> list[dict[str, Any]]:
    """Log events and draft versions in one chronological list."""
    items = [{"at": event.started_at, "event": event, "version": None} for event in logs]
    items += [{"at": version.created_at, "event": None, "version": version} for version in proposal.draft_versions]
    return sorted(items, key=lambda item: item["at"])


def _normalize_form_text(value: str | None) -> str | None:
    return None if value is None else value.replace("\r\n", "\n").replace("\r", "\n")


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    settings = settings or (pipeline.settings if pipeline else Settings.from_env())
    pipeline = pipeline or Pipeline.from_settings(settings)

    app = FastAPI(title="BriefPilot", version="1.0.0", docs_url="/docs", redoc_url=None)
    app.state.pipeline = pipeline
    try:
        recovered = pipeline.recover_interrupted()
        if recovered:
            logger.warning("%s request(s) interrupted by a restart were marked as errors: %s",
                           len(recovered), ", ".join(recovered))
    except ServiceError as exc:
        logger.warning("could not check for interrupted requests at startup: %s", exc.message)
    app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=PACKAGE_DIR / "templates")
    templates.env.filters["eur"] = format_eur
    templates.env.filters["datetime_fr"] = lambda value: value.astimezone().strftime("%d/%m/%Y à %H:%M")
    templates.env.filters["knowledge_label"] = knowledge_label

    # ------------------------------------------------------- error handling

    @app.exception_handler(ServiceError)
    async def service_error(_: Request, exc: ServiceError) -> JSONResponse:
        content: dict[str, Any] = {"detail": exc.message}
        if exc.checks:
            content["checks"] = [check.model_dump() for check in exc.checks]
        return JSONResponse(status_code=exc.http_status, content=content)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = sorted({str(error["loc"][-1]) for error in exc.errors()})
        return JSONResponse(status_code=422, content={
            "detail": "Requête invalide. Champs à corriger : " + ", ".join(fields) + "."})

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.error("unexpected error: %s: %s", type(exc).__name__, exc)
        return JSONResponse(status_code=500, content={
            "detail": "Erreur interne du serveur. Le détail figure dans les journaux."})

    # ------------------------------------------------------------- JSON API

    @app.post("/webhook/request")
    def webhook_request(payload: WebhookRequest,
                        x_webhook_secret: str | None = Header(default=None)) -> JSONResponse:
        secret = settings.webhook_secret
        if secret and not hmac.compare_digest((x_webhook_secret or "").encode(), secret.encode()):
            return JSONResponse(status_code=401, content={"detail": "Secret du webhook manquant ou invalide."})
        proposal, duplicate = pipeline.process(payload.text, payload.request_id)
        return JSONResponse(content=proposal.model_dump(mode="json"),
                            headers={"X-BriefPilot-Duplicate": "true" if duplicate else "false"})

    @app.get("/requests")
    def list_requests() -> list[Proposal]:
        return pipeline.list()

    @app.get("/requests/{request_id}")
    def get_request(request_id: str) -> dict[str, Any]:
        proposal = pipeline.get(request_id)
        logs = pipeline.logs(request_id)
        return {**proposal.model_dump(mode="json"), "logs": [event.model_dump(mode="json") for event in logs]}

    @app.post("/requests/{request_id}/approve")
    def approve_request(request_id: str, payload: ApproveRequest | None = None) -> Proposal:
        payload = payload or ApproveRequest()
        return pipeline.approve(request_id, payload.subject, payload.body)

    @app.post("/requests/{request_id}/reject")
    def reject_request(request_id: str, payload: RejectRequest | None = None) -> Proposal:
        return pipeline.reject(request_id, payload.reason if payload else None)

    @app.post("/requests/{request_id}/retry")
    def retry_request(request_id: str) -> Proposal:
        return pipeline.retry(request_id)

    @app.delete("/requests/{request_id}")
    def delete_request(request_id: str) -> dict[str, Any]:
        pipeline.delete(request_id)
        return {"deleted": request_id}

    @app.post("/requests/{request_id}/brief")
    def correct_brief(request_id: str, payload: BriefCorrectionRequest) -> Proposal:
        return pipeline.correct_brief(request_id, payload.model_dump(exclude_unset=True))

    @app.get("/requests/{request_id}/venues")
    def available_venues(request_id: str) -> list[Candidate]:
        return pipeline.available_venues(request_id)

    @app.post("/requests/{request_id}/venues")
    def add_venue(request_id: str, payload: VenueRequest) -> Proposal:
        return pipeline.add_venue(request_id, payload.venue_id)

    @app.delete("/requests/{request_id}/venues/{venue_id}")
    def remove_venue(request_id: str, venue_id: str) -> Proposal:
        return pipeline.remove_venue(request_id, venue_id)

    @app.post("/requests/{request_id}/regenerate")
    def regenerate(request_id: str, payload: RegenerateRequest | None = None) -> Proposal:
        return pipeline.regenerate(request_id, payload.instruction if payload else None)

    @app.post("/knowledge/refresh")
    def refresh_knowledge() -> dict[str, Any]:
        bundle = pipeline.refresh_knowledge()
        return {
            "source": bundle.source, "label": knowledge_label(bundle.source), "warning": bundle.warning,
            "count": len(bundle.pages), "loaded_at": bundle.loaded_at.isoformat(),
            "pages": [{"title": page.title, "url": page.url,
                       "last_edited": page.last_edited.isoformat() if page.last_edited else None}
                      for page in bundle.pages],
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return pipeline.health()

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return pipeline.metrics()

    # ------------------------------------------------------------------- UI

    def back(request_id: str | None = None, msg: str | None = None, err: str | None = None) -> RedirectResponse:
        params = {k: v for k, v in {"id": request_id, "msg": msg, "err": err}.items() if v}
        return RedirectResponse(url="/" + ("?" + urlencode(params) if params else ""), status_code=303)

    @app.get("/")
    def index(request: Request, id: str | None = None, msg: str | None = None, err: str | None = None):
        proposals: list[Proposal] = []
        selected, logs, error, available = None, [], err, []
        try:
            proposals = pipeline.list()
            if id:
                selected = pipeline.get(id)
                logs = pipeline.logs(id)
            elif proposals:
                selected = proposals[0]
                logs = pipeline.logs(selected.request_id)
            if selected:
                available = pipeline.available_venues(selected.request_id)
        except ServiceError as exc:
            error = exc.message
        try:
            demos = [{"id": d.id, "title": d.title, "text": d.text} for d in load_demo_requests(settings.requests_path)]
        except (OSError, ValueError):
            demos = []
        status = selected.status.value if selected else None
        context = {
            "proposals": proposals, "selected": selected, "logs": logs, "message": msg, "error": error,
            "demos": demos, "health": pipeline.health(), "brief_rows": _brief_rows(selected) if selected else [],
            "status_classes": STATUS_CLASSES, "step_labels": STEP_LABELS, "log_status_labels": LOG_STATUS_LABELS,
            "kind_labels": KIND_LABELS,
            "can_approve": bool(selected and status in EDITABLE and selected.email_body and selected.draft_kind),
            "can_reject": bool(selected and status not in FINAL),
            "can_retry": status == "Erreur", "can_delete": status in ("Erreur", "Rejetée"),
            "can_correct": bool(selected and selected.status not in LOCKED),
            "can_edit_venues": bool(selected and pipeline.venues_editable(selected)),
            "can_regenerate": bool(selected and pipeline.can_regenerate(selected)),
            "available": available, "timeline": _timeline(selected, logs) if selected else [],
            "regions": REGIONS, "activities": ACTIVITIES, "author_labels": AUTHOR_LABELS,
            "max_instruction": MAX_INSTRUCTION_LENGTH,
        }
        return templates.TemplateResponse(request, "index.html", context)

    @app.post("/ui/request")
    def ui_new_request(text: str = Form(default="")):
        try:
            proposal, duplicate = pipeline.process(_normalize_form_text(text) or "")
        except ServiceError as exc:
            return back(err=exc.message)
        if duplicate:
            return back(proposal.request_id, msg="Cette demande vient d'être soumise : voici la demande existante, "
                                                 "aucune nouvelle demande n'a été créée.")
        return back(proposal.request_id, msg="Demande traitée.")

    @app.post("/ui/knowledge/refresh")
    def ui_refresh_knowledge(id: str = Form(default="")):
        bundle = pipeline.refresh_knowledge()
        count = len(bundle.pages)
        read = f"{count} page{'s' if count > 1 else ''} lue{'s' if count > 1 else ''} à " \
               f"{bundle.loaded_at.astimezone().strftime('%H:%M:%S')}"
        if "fallback" in bundle.source:
            return back(id or None, err=f"Notion indisponible : les consignes locales sont utilisées ({read}).")
        origin = "depuis Notion" if bundle.source.startswith("Notion") else "depuis les fichiers locaux"
        return back(id or None, msg=f"Consignes rechargées {origin} : {read}.")

    @app.post("/ui/requests/{request_id}/retry")
    def ui_retry(request_id: str):
        try:
            pipeline.retry(request_id)
        except ServiceError as exc:
            return back(request_id, err=exc.message)
        return back(request_id, msg="Analyse relancée.")

    @app.post("/ui/requests/{request_id}/delete")
    def ui_delete(request_id: str):
        try:
            pipeline.delete(request_id)
        except ServiceError as exc:
            return back(request_id, err=exc.message)
        return back(msg=f"Demande {request_id} supprimée.")

    @app.post("/ui/requests/{request_id}/approve")
    def ui_approve(request_id: str, subject: str = Form(default=""), body: str = Form(default="")):
        try:
            pipeline.approve(request_id, _normalize_form_text(subject), _normalize_form_text(body))
        except ServiceError as exc:
            return back(request_id, err=exc.message)
        return back(request_id, msg="Brouillon créé. Rien n'a été envoyé : le message attend dans la boîte d'envoi.")

    @app.post("/ui/requests/{request_id}/reject")
    def ui_reject(request_id: str, reason: str = Form(default="")):
        try:
            pipeline.reject(request_id, _normalize_form_text(reason))
        except ServiceError as exc:
            return back(request_id, err=exc.message)
        return back(request_id, msg="Demande rejetée. Aucun brouillon n'a été créé.")

    @app.post("/ui/requests/{request_id}/brief")
    def ui_correct_brief(request_id: str, group_size: str = Form(default=""), start_date: str = Form(default=""),
                         end_date: str = Form(default=""), region_preference: str = Form(default=""),
                         budget_per_person_eur: str = Form(default=""),
                         activities_wanted: list[str] = Form(default=[]),
                         meeting_room_needed: str = Form(default=""), contact_name: str = Form(default=""),
                         contact_email: str = Form(default="")):
        changes = {
            "group_size": group_size, "start_date": start_date, "end_date": end_date,
            "region_preference": region_preference, "budget_per_person_eur": budget_per_person_eur,
            "activities_wanted": activities_wanted, "meeting_room_needed": meeting_room_needed,
            "contact_name": contact_name, "contact_email": contact_email,
        }
        try:
            pipeline.correct_brief(request_id, changes)
        except ServiceError as exc:
            return back(request_id, err=exc.message)
        return back(request_id, msg="Brief corrigé. Lieux, prix et brouillon ont été recalculés, sans nouvelle "
                                    "extraction.")

    @app.post("/ui/requests/{request_id}/venues/remove")
    def ui_remove_venue(request_id: str, venue_id: str = Form(default="")):
        try:
            pipeline.remove_venue(request_id, venue_id)
        except ServiceError as exc:
            return back(request_id, err=exc.message)
        return back(request_id, msg="Lieu retiré. Le brouillon a été régénéré et revérifié.")

    @app.post("/ui/requests/{request_id}/venues/add")
    def ui_add_venue(request_id: str, venue_id: str = Form(default="")):
        try:
            pipeline.add_venue(request_id, venue_id)
        except ServiceError as exc:
            return back(request_id, err=exc.message)
        return back(request_id, msg="Lieu ajouté, prix calculé par le système. Le brouillon a été régénéré et "
                                    "revérifié.")

    @app.post("/ui/requests/{request_id}/regenerate")
    def ui_regenerate(request_id: str, instruction: str = Form(default="")):
        try:
            pipeline.regenerate(request_id, _normalize_form_text(instruction))
        except ServiceError as exc:
            return back(request_id, err=exc.message)
        return back(request_id, msg="Brouillon régénéré et revérifié.")

    return app
