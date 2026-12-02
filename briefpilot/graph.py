"""The agent flow as a LangGraph state graph.

extract -> route -> match -> rank -> price -> draft -> verify -> save

The graph ends at "save". Approval is a separate API call.

A human correction reruns part of the flow: "entry" selects the first node.
"route" starts from a corrected brief (no extraction), "draft" starts from a
selection of venues that is already priced.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .drafting import all_passed, build_context, build_values, fill, verify
from .extraction import extract_brief
from .knowledge.base import Knowledge, forbidden_entries
from .llm.base import LLM, LLMError
from .masking import get_logger
from .models import (Candidate, Check, DraftKind, DraftVersion, KnowledgeRef, LogEvent, Proposal, SeminarBrief, Status, Venue,
                     utcnow)
from .ranking import rank_venues
from .rules import build_candidates, match_venues, route
from .store.base import Store

logger = get_logger("briefpilot.graph")

MSG_EXTRACT_INVALID = (
    "L'analyse de la demande a échoué : la réponse du modèle est restée invalide après une nouvelle tentative."
)
MSG_LLM_DOWN = "Le service d'IA n'a pas répondu. Réessayez dans quelques instants."
MSG_DRAFT_FAILED = "La rédaction du brouillon a échoué. Réessayez dans quelques instants."
MSG_VERIFY_FAILED = "Le brouillon n'a pas passé les vérifications automatiques."
MSG_UNEXPECTED = "Une erreur inattendue s'est produite pendant le traitement de la demande."
REASON_INITIAL = "Brouillon initial"
ENTRIES = ["extract", "route", "draft"]


class FlowState(TypedDict, total=False):
    request_id: str
    text: str
    created_at: datetime
    started: float
    brief: SeminarBrief | None
    status: Status | None
    error: str | None
    draft_kind: DraftKind | None
    matches: list[Venue]
    region_relaxed: bool
    ordered: list[Venue]
    reasons: dict[str, str]
    candidates: list[Candidate]
    subject: str
    body: str
    checks: list[Check]
    knowledge_source: str | None
    knowledge_pages: list[KnowledgeRef]
    knowledge_warning: str | None
    forbidden_words: list[str]
    tokens_in: int | None
    tokens_out: int | None
    proposal: Proposal
    entry: str
    previous: Proposal | None
    instruction: str | None
    version_reason: str | None


@dataclass
class NodeLog:
    input_summary: str = ""
    output_summary: str = ""
    status: str = "ok"
    error: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


@dataclass
class FlowDeps:
    llm: LLM
    store: Store
    knowledge: Knowledge
    today: Callable[[], date]


def _add(total: int | None, value: int | None) -> int | None:
    return total if value is None else (total or 0) + value


def _brief_summary(brief: SeminarBrief) -> str:
    return (
        f"in_scope={brief.in_scope}, group_size={brief.group_size}, dates={brief.start_date}..{brief.end_date}, "
        f"nights={brief.nights}, region={brief.region_preference}, budget={brief.budget_per_person_eur}, "
        f"contact={brief.contact_email}, missing={brief.missing_fields}"
    )


def build_graph(deps: FlowDeps):
    def logged(step: str, node: Callable[[FlowState], tuple[dict[str, Any], NodeLog]]):
        def wrapper(state: FlowState) -> dict[str, Any]:
            started_at, t0 = utcnow(), time.perf_counter()
            try:
                update, log = node(state)
            except Exception as exc:
                if step == "save":
                    raise
                logger.exception("step %s failed for request %s", step, state["request_id"])
                update = {"status": Status.ERROR, "error": MSG_UNEXPECTED}
                log = NodeLog(status="error", error=f"{type(exc).__name__}: {exc}")
            update["tokens_in"] = _add(state.get("tokens_in"), log.tokens_in)
            update["tokens_out"] = _add(state.get("tokens_out"), log.tokens_out)
            deps.store.add_log(LogEvent(
                request_id=state["request_id"], step=step, started_at=started_at,
                duration_ms=int((time.perf_counter() - t0) * 1000), status=log.status,
                input_summary=log.input_summary, output_summary=log.output_summary,
                tokens_in=log.tokens_in, tokens_out=log.tokens_out, error=log.error,
            ))
            return update
        return wrapper

    def extract(state: FlowState):
        outcome = extract_brief(deps.llm, state["text"], deps.today())
        log = NodeLog(input_summary=f"request of {len(state['text'])} characters",
                      tokens_in=outcome.tokens_in, tokens_out=outcome.tokens_out)
        if outcome.brief is None:
            invalid = (outcome.error or "").startswith("invalid extraction")
            log.status, log.error = "error", outcome.error
            log.output_summary = f"no usable brief after {outcome.attempts} attempt(s)"
            return {"status": Status.ERROR, "error": MSG_EXTRACT_INVALID if invalid else MSG_LLM_DOWN}, log
        log.output_summary = _brief_summary(outcome.brief) + f", attempts={outcome.attempts}"
        return {"brief": outcome.brief}, log

    def route_node(state: FlowState):
        decision = route(state["brief"])
        label = "complete" if decision.complete else decision.status.value
        log = NodeLog(input_summary=f"missing={state['brief'].missing_fields}", output_summary=f"route={label}")
        return {"status": decision.status, "draft_kind": decision.draft_kind}, log

    def match(state: FlowState):
        brief = state["brief"]
        venues = deps.store.list_venues()
        result = match_venues(brief, venues)
        log = NodeLog(
            input_summary=f"{len(venues)} venues, region={brief.region_preference}, group_size={brief.group_size}",
            output_summary=f"{len(result.venues)} match(es) {[v.id for v in result.venues]}, "
                           f"region_relaxed={result.region_relaxed}",
        )
        update: dict[str, Any] = {"matches": result.venues, "region_relaxed": result.region_relaxed}
        if not result.venues:
            update.update(status=Status.MANUAL, draft_kind=None)
        return update, log

    def rank(state: FlowState):
        outcome = rank_venues(deps.llm, state["brief"], state["matches"])
        log = NodeLog(
            input_summary=f"candidates={[v.id for v in state['matches']]}",
            output_summary=f"order={[v.id for v in outcome.ordered]}, fallback={outcome.fallback}",
            status="fallback" if outcome.fallback else "ok", error=outcome.error,
            tokens_in=outcome.tokens_in, tokens_out=outcome.tokens_out,
        )
        return {"ordered": outcome.ordered, "reasons": outcome.reasons}, log

    def price(state: FlowState):
        candidates = build_candidates(state["brief"], state["ordered"], state["reasons"])
        log = NodeLog(
            input_summary=f"group_size={state['brief'].group_size}, nights={state['brief'].nights}",
            output_summary=", ".join(f"{c.venue.id}: total={c.total_price:.2f}, per_person={c.price_per_person:.2f}"
                                     for c in candidates),
        )
        return {"candidates": candidates}, log

    def draft(state: FlowState):
        kind, brief = state["draft_kind"], state["brief"]
        candidates = state.get("candidates", [])
        relaxed = state.get("region_relaxed", False)
        bundle = deps.knowledge.load()
        values = build_values(kind, brief, candidates, relaxed)
        context = build_context(kind, brief, candidates, relaxed, values)
        forbidden = forbidden_entries(bundle.pages)
        if forbidden:
            context["forbidden_words"] = forbidden
        log = NodeLog(input_summary=f"kind={kind.value}, knowledge_source={bundle.source}, pages={bundle.titles}, "
                                    f"forbidden_words={len(forbidden)}")
        if bundle.warning:
            log.input_summary += f", warning={bundle.warning}"
        instruction = state.get("instruction")
        if instruction:
            log.input_summary += f", instruction={instruction!r}"
        update: dict[str, Any] = {
            "knowledge_source": bundle.source, "knowledge_warning": bundle.warning, "forbidden_words": forbidden,
            "knowledge_pages": [KnowledgeRef(title=page.title, last_edited=page.last_edited, url=page.url)
                                for page in bundle.pages],
        }
        try:
            # The instruction only reaches the prose. Values are still injected by code below.
            result = (deps.llm.draft(context, bundle.text, instruction) if instruction
                      else deps.llm.draft(context, bundle.text))
        except LLMError as exc:
            log.status, log.error = "error", str(exc)
            update.update(status=Status.ERROR, error=MSG_DRAFT_FAILED)
            return update, log
        log.tokens_in, log.tokens_out = result.tokens_in, result.tokens_out
        subject, body = result.data.get("subject"), result.data.get("body")
        if not isinstance(subject, str) or not isinstance(body, str):
            log.status, log.error = "error", "draft output has no subject or body"
            update.update(status=Status.ERROR, error=MSG_DRAFT_FAILED)
            return update, log
        update.update(subject=" ".join(fill(subject, values).split()), body=fill(body, values))
        log.output_summary = f"subject of {len(update['subject'])} characters, body of {len(update['body'])} characters"
        return update, log

    def verify_node(state: FlowState):
        brief, previous = state["brief"], state.get("previous")
        checks = verify(state["draft_kind"], state["subject"], state["body"], brief.contact_email, state["text"],
                        brief, state.get("candidates", []), state.get("region_relaxed", False),
                        previous.human_recipient if previous else None, state.get("forbidden_words"))
        failed = [c.name for c in checks if not c.passed]
        log = NodeLog(input_summary=f"recipient={brief.contact_email}",
                      output_summary=f"{len(checks) - len(failed)}/{len(checks)} checks passed, failed={failed}",
                      status="ok" if not failed else "failed")
        update: dict[str, Any] = {"checks": checks}
        if not all_passed(checks):
            update.update(status=Status.ERROR, error=MSG_VERIFY_FAILED)
        elif state.get("status") is None:
            update["status"] = Status.TO_VALIDATE
        return update, log

    def save(state: FlowState):
        brief, previous = state.get("brief"), state.get("previous")
        status = state.get("status") or Status.ERROR
        versions = list(previous.draft_versions) if previous else []
        if state.get("body"):
            versions.append(DraftVersion(
                number=len(versions) + 1, author="agent", reason=state.get("version_reason") or REASON_INITIAL,
                subject=state.get("subject", ""), body=state["body"], kind=state.get("draft_kind"),
                verified=all_passed(state.get("checks", [])),
            ))
        proposal = Proposal(
            request_id=state["request_id"], request_text=state["text"], brief=brief,
            candidates=state.get("candidates", []), email_subject=state.get("subject", ""),
            email_body=state.get("body", ""), status=status, checks=state.get("checks", []),
            draft_kind=state.get("draft_kind") if state.get("body") else None,
            recipient=brief.contact_email if brief else None,
            region_relaxed=state.get("region_relaxed", False), knowledge_source=state.get("knowledge_source"),
            knowledge_pages=state.get("knowledge_pages", []), knowledge_warning=state.get("knowledge_warning"),
            forbidden_words=state.get("forbidden_words", []),
            error=state.get("error"), created_at=state.get("created_at") or utcnow(), updated_at=utcnow(),
            duration_ms=int((time.perf_counter() - state["started"]) * 1000)
                        + ((previous.duration_ms or 0) if previous else 0),
            tokens_in=state.get("tokens_in"), tokens_out=state.get("tokens_out"),
            brief_corrected=previous.brief_corrected if previous else False,
            human_recipient=previous.human_recipient if previous else None,
            draft_versions=versions,
        )
        deps.store.save_proposal(proposal)
        return {"proposal": proposal}, NodeLog(input_summary=f"status={status.value}", output_summary="saved")

    def after(next_step: str):
        return lambda state: "save" if state.get("error") else next_step

    def after_route(state: FlowState) -> str:
        if state.get("error") or state.get("draft_kind") is None:
            return "save"
        return "match" if state["draft_kind"] is DraftKind.PROPOSAL else "draft"

    def after_match(state: FlowState) -> str:
        return "rank" if state.get("matches") and not state.get("error") else "save"

    graph = StateGraph(FlowState)
    for name, node in [("extract", extract), ("route", route_node), ("match", match), ("rank", rank),
                       ("price", price), ("draft", draft), ("verify", verify_node), ("save", save)]:
        graph.add_node(name, logged(name, node))
    graph.add_conditional_edges(START, lambda state: state.get("entry") or "extract", ENTRIES)
    graph.add_conditional_edges("extract", after("route"), ["route", "save"])
    graph.add_conditional_edges("route", after_route, ["match", "draft", "save"])
    graph.add_conditional_edges("match", after_match, ["rank", "save"])
    graph.add_conditional_edges("rank", after("price"), ["price", "save"])
    graph.add_conditional_edges("price", after("draft"), ["draft", "save"])
    graph.add_conditional_edges("draft", after("verify"), ["verify", "save"])
    graph.add_edge("verify", "save")
    graph.add_edge("save", END)
    return graph.compile()
