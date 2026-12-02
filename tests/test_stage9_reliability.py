"""Reliability and polish: submit feedback, duplicates, retry, delete, reset, reply language,
interrupted requests and the Gemini rate limiter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from briefpilot.api import create_app
from briefpilot.config import DEFAULT_GEMINI_MAX_RPM, Settings
from briefpilot.drafting import (build_context, build_values, fill, find_amounts, format_date, format_eur, region_note,
                                 verify)
from briefpilot.llm.base import LLM, LLMError, LLMResult
from briefpilot.llm.fake import FakeLLM
from briefpilot.llm.gemini import GeminiClient
from briefpilot.llm.limiter import RateLimiter
from briefpilot.models import DraftKind, Proposal, Status
from briefpilot.rules import compute_price
from briefpilot.service import MSG_INTERRUPTED, InvalidStateError, NotFoundError, Pipeline, VerificationError, build_llm
from briefpilot.store.airtable import AirtableStore
from tests.test_stage2_extraction import StubGenai, raw

ROOT = Path(__file__).resolve().parent.parent


class FlakyLLM(LLM):
    """FakeLLM whose extraction or draft fails while `down` is set."""

    name = "FlakyLLM"

    def __init__(self, down: str | None = "extract", draft=None):
        self.fake, self.down, self._draft = FakeLLM(), down, draft
        self.calls = {"extract": 0, "rank": 0, "draft": 0}

    def extract(self, text, today):
        self.calls["extract"] += 1
        if self.down == "extract":
            raise LLMError("service down")
        return self.fake.extract(text, today)

    def rank(self, brief, venues):
        self.calls["rank"] += 1
        return self.fake.rank(brief, venues)

    def draft(self, context, knowledge, instruction=None):
        self.calls["draft"] += 1
        if self.down == "draft":
            raise LLMError("service down")
        if self._draft:
            return self._draft(self.fake, context, knowledge)
        return self.fake.draft(context, knowledge, instruction)


def with_llm(pipeline: Pipeline, llm: LLM) -> Pipeline:
    return Pipeline(pipeline.settings, pipeline.store, pipeline.outbox, llm, pipeline.knowledge)


def steps(pipeline: Pipeline, request_id: str) -> list[str]:
    return [event.step for event in pipeline.logs(request_id)]


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def client(pipeline):
    return TestClient(create_app(pipeline=pipeline))


# ---------------------------------------------------------- 1. submit feedback

def test_action_buttons_announce_their_busy_state(client, by_id, pipeline):
    client.post("/webhook/request", json={"request_id": "demo-01", "text": by_id["demo-01"].text})
    html = client.get("/?id=demo-01").text
    for label, busy in [("Analyser la demande", "Analyse en cours…"), ("Approuver", "Approbation en cours…"),
                        ("Rejeter", "Rejet en cours…"), ("Recalculer", "Recalcul en cours…"),
                        ("Régénérer", "Régénération en cours…")]:
        assert f'data-busy="{busy}">{label}<' in html, label
    failing = with_llm(pipeline, FlakyLLM())
    failing.process("Bonjour, un séminaire svp.", "err-1")
    error_page = client.get("/?id=err-1").text
    assert 'data-busy="Analyse en cours…">Relancer l\'analyse<' in error_page
    assert 'data-busy="Suppression en cours…"' in error_page


def test_page_script_blocks_a_second_submission_and_shows_a_spinner(client):
    html = client.get("/").text
    for expected in ['document.addEventListener("submit"', "if (submitting) { event.preventDefault(); return; }",
                     'class="spinner"', "b.disabled = true", 'aria-busy', "button.dataset.busy"]:
        assert expected in html, expected
    css = (ROOT / "briefpilot" / "static" / "style.css").read_text(encoding="utf-8")
    assert ".spinner" in css and "@keyframes spin" in css


def test_new_request_form_opens_the_new_request(client, by_id):
    response = client.post("/ui/request", data={"text": by_id["demo-06"].text}, follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"].startswith("/?id=req-")
    assert "Hors périmètre" in client.get(response.headers["location"]).text


# ------------------------------------------------------- 2. duplicate requests

def test_same_text_within_60_seconds_returns_the_existing_request(pipeline, by_id):
    clock = Clock()
    pipeline._clock = clock
    text = by_id["demo-01"].text
    first, duplicate = pipeline.process(text)
    assert not duplicate
    clock.now += 59
    again, duplicate = pipeline.process(f"\n{text}  ")
    assert duplicate and again.request_id == first.request_id and len(pipeline.list()) == 1
    other, duplicate = pipeline.process(by_id["demo-06"].text)
    assert not duplicate and other.request_id != first.request_id

    clock.now += 61
    later, duplicate = pipeline.process(text)
    assert not duplicate and later.request_id != first.request_id and len(pipeline.list()) == 3


def test_explicit_request_ids_keep_their_own_idempotency(pipeline, by_id):
    text = by_id["demo-01"].text
    first, _ = pipeline.process(text, "make-1")
    second, duplicate = pipeline.process(text, "make-2")
    assert not duplicate and (first.request_id, second.request_id) == ("make-1", "make-2")
    assert pipeline.process("autre texte", "make-1") == (first, True)


def test_duplicate_submission_from_the_page_and_the_webhook(client, by_id):
    text = by_id["demo-03"].text
    first = client.post("/ui/request", data={"text": text}, follow_redirects=False).headers["location"]
    second = client.post("/ui/request", data={"text": text.replace("\n", "\r\n")}, follow_redirects=False)
    assert second.headers["location"].split("&")[0] == first.split("&")[0]
    assert "aucune nouvelle demande" in client.get(second.headers["location"]).text
    webhook = client.post("/webhook/request", json={"text": text})
    assert webhook.headers["X-BriefPilot-Duplicate"] == "true" and len(client.get("/requests").json()) == 1


def test_a_deleted_request_is_not_returned_as_a_duplicate(pipeline, by_id):
    first, _ = pipeline.process(by_id["demo-06"].text)
    pipeline.reject(first.request_id)
    pipeline.delete(first.request_id)
    second, duplicate = pipeline.process(by_id["demo-06"].text)
    assert not duplicate and second.request_id != first.request_id


# ------------------------------------------------------------------- 3. retry

def test_retry_reruns_the_whole_flow_on_the_same_request_id(pipeline, by_id):
    llm = FlakyLLM("extract")
    flaky = with_llm(pipeline, llm)
    failed, _ = flaky.process(by_id["demo-01"].text, "demo-01")
    assert failed.status is Status.ERROR and failed.brief is None

    llm.down = None
    retried = flaky.retry("demo-01")
    assert retried.request_id == "demo-01" and retried.status is Status.TO_VALIDATE and retried.error is None
    assert retried.created_at == failed.created_at and len(retried.candidates) == 2
    assert llm.calls["extract"] == 2 and len(flaky.list()) == 1
    assert steps(flaky, "demo-01")[2:] == ["retry", "extract", "route", "match", "rank", "price", "draft", "verify",
                                           "save"]
    event = next(e for e in flaky.logs("demo-01") if e.step == "retry")
    assert "previous_error=" in event.output_summary
    assert flaky.approve("demo-01").status is Status.APPROVED


def test_retry_keeps_the_draft_history_and_forgets_human_corrections(pipeline, by_id):
    llm = FlakyLLM(None)
    flaky = with_llm(pipeline, llm)
    flaky.process(by_id["demo-01"].text, "demo-01")
    flaky.correct_brief("demo-01", {"group_size": 30})
    llm.down = "draft"
    assert flaky.regenerate("demo-01").status is Status.ERROR
    llm.down = None
    retried = flaky.retry("demo-01")
    assert retried.status is Status.TO_VALIDATE and retried.brief.group_size == 35 and not retried.brief_corrected
    assert [v.number for v in retried.draft_versions] == [1, 2, 3]
    assert retried.draft_versions[-1].reason == "Nouvelle analyse après une erreur"


def test_only_requests_in_error_can_be_retried(pipeline, by_id, client):
    pipeline.process(by_id["demo-01"].text, "demo-01")
    with pytest.raises(InvalidStateError, match="Seule une demande en erreur"):
        pipeline.retry("demo-01")
    with pytest.raises(NotFoundError):
        pipeline.retry("unknown")
    assert client.post("/requests/demo-01/retry").status_code == 409
    assert client.post("/requests/unknown/retry").status_code == 404
    assert "Relancer l" not in client.get("/?id=demo-01").text


def test_retry_from_the_page_and_the_api(pipeline, by_id):
    llm = FlakyLLM("extract")
    flaky = with_llm(pipeline, llm)
    client = TestClient(create_app(pipeline=flaky))
    flaky.process(by_id["demo-06"].text, "demo-06")
    assert "Relancer l'analyse" in client.get("/?id=demo-06").text
    still = client.post("/ui/requests/demo-06/retry", follow_redirects=True)
    assert "Analyse relancée." in still.text and "badge-error" in still.text
    llm.down = None
    assert client.post("/requests/demo-06/retry").json()["status"] == "Hors périmètre"
    assert "Relancer l" not in client.get("/?id=demo-06").text


# ---------------------------------------------------------- 4. delete and reset

def test_delete_is_limited_to_error_and_rejected_requests(pipeline, by_id, settings):
    pipeline.process(by_id["demo-01"].text, "demo-01")
    pipeline.process(by_id["demo-06"].text, "demo-06")
    with_llm(pipeline, FlakyLLM()).process("Bonjour", "err-1")
    with pytest.raises(InvalidStateError, match="en erreur ou rejetées"):
        pipeline.delete("demo-01")
    pipeline.approve("demo-01")
    with pytest.raises(InvalidStateError):
        pipeline.delete("demo-01")
    with pytest.raises(NotFoundError):
        pipeline.delete("unknown")

    pipeline.reject("demo-06", "doublon")
    pipeline.delete("demo-06")
    pipeline.delete("err-1")
    assert [p.request_id for p in pipeline.list()] == ["demo-01"]
    assert pipeline.logs("demo-06") == [] and pipeline.logs("err-1") == [] and pipeline.logs("demo-01")
    runtime = settings.runtime_path
    assert sorted(p.name for p in (runtime / "proposals").iterdir()) == ["demo-01.json"]
    assert sorted(p.name for p in (runtime / "logs").iterdir()) == ["demo-01.jsonl"]
    with pytest.raises(NotFoundError):
        pipeline.get("demo-06")


def test_delete_from_the_page_and_the_api(client, by_id, pipeline):
    for request_id in ("demo-05", "demo-06", "demo-01"):
        client.post("/webhook/request", json={"request_id": request_id, "text": by_id[request_id].text})
    assert ">Supprimer<" not in client.get("/?id=demo-05").text
    assert client.delete("/requests/demo-05").status_code == 409

    client.post("/requests/demo-05/reject")
    rejected = client.get("/?id=demo-05").text
    assert ">Supprimer<" in rejected and "data-confirm=" in rejected
    done = client.post("/ui/requests/demo-05/delete", follow_redirects=True)
    assert "Demande demo-05 supprimée." in done.text and "/?id=demo-05" not in done.text
    client.post("/requests/demo-06/reject")
    assert client.delete("/requests/demo-06").json() == {"deleted": "demo-06"}
    assert client.delete("/requests/demo-06").status_code == 404
    assert [p["request_id"] for p in client.get("/requests").json()] == ["demo-01"]
    refused = client.post("/ui/requests/demo-01/delete", follow_redirects=True)
    assert "en erreur ou rejetées" in refused.text


def test_airtable_delete_removes_the_request_and_its_logs():
    rows = {"Requests": [{"id": "recA", "fields": {"request_id": "r1"}}, {"id": "recB", "fields": {"request_id": "r2"}}],
            "Logs": [{"id": f"log{i}", "fields": {"request_id": "r1" if i < 12 else "r2"}} for i in range(13)]}
    deleted = []

    def handle(request: httpx.Request) -> httpx.Response:
        table = request.url.path.split("/")[-1]
        if request.method == "GET":
            wanted = request.url.params["filterByFormula"].split("=")[1].strip("'")
            return httpx.Response(200, json={"records": [r for r in rows[table] if r["fields"]["request_id"] == wanted]})
        assert request.method == "DELETE"
        ids = request.url.params.get_list("records[]")
        assert 0 < len(ids) <= 10
        deleted.append((table, ids))
        rows[table] = [r for r in rows[table] if r["id"] not in ids]
        return httpx.Response(200, json={"records": [{"id": i, "deleted": True} for i in ids]})

    AirtableStore("tok", "appBase", transport=httpx.MockTransport(handle)).delete_proposal("r1")
    assert [(table, len(ids)) for table, ids in deleted] == [("Logs", 10), ("Logs", 2), ("Requests", 1)]
    assert [r["id"] for r in rows["Requests"]] == ["recB"] and [r["id"] for r in rows["Logs"]] == ["log12"]


def load_reset_script():
    spec = importlib.util.spec_from_file_location("reset_demo", ROOT / "scripts" / "reset_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reset_demo_empties_runtime_and_outbox(pipeline, by_id, settings, capsys):
    script = load_reset_script()
    pipeline.process(by_id["demo-01"].text, "demo-01")
    pipeline.approve("demo-01")
    assert script.count_files(settings.runtime_path) == 2 and script.count_files(settings.outbox_path) == 1

    answers = []
    assert script.main([], settings, ask=lambda prompt: answers.append(prompt) or "n") == 1
    assert answers == ["Continue? [y/N] "] and script.count_files(settings.runtime_path) == 2
    assert "Nothing was deleted." in capsys.readouterr().out

    assert script.main([], settings, ask=lambda prompt: "y") == 0
    assert script.count_files(settings.runtime_path) == 0 and script.count_files(settings.outbox_path) == 0
    assert settings.runtime_path.is_dir() and settings.outbox_path.is_dir()
    assert "2 file(s) removed from runtime, 1 from outbox" in capsys.readouterr().out
    assert Pipeline.from_settings(settings).list() == []


def test_reset_demo_yes_flag_skips_the_question(pipeline, by_id, settings):
    script = load_reset_script()
    pipeline.process(by_id["demo-06"].text, "demo-06")

    def never(prompt):
        raise AssertionError("no question expected with --yes")

    assert script.main(["--yes"], settings, ask=never) == 0
    assert script.count_files(settings.runtime_path) == 0
    assert script.main(["--yes"], Settings(data_dir=settings.data_dir, runtime_dir=settings.runtime_path / "none",
                                           outbox_dir=settings.outbox_path / "none"), ask=never) == 0


# ------------------------------------------------------------ 5. reply language

def test_english_request_gets_an_english_proposal(pipeline, by_id, venues):
    proposal, _ = pipeline.process(by_id["demo-09"].text, "demo-09")
    assert proposal.brief.language == "en" and proposal.status is Status.TO_VALIDATE
    body = proposal.email_body
    candidate = proposal.candidates[0]
    total, per_person = compute_price(candidate.venue, proposal.brief.group_size, proposal.brief.nights)
    assert proposal.email_subject.startswith("Your seminar from ") and body.startswith("Hello ")
    assert format_eur(total, "en") in body and format_eur(per_person, "en") in body and "€" not in body
    assert format_date(proposal.brief.start_date, "en") in body and "service fee included" in body
    assert "Bonjour" not in body and "Kind regards," in body and "L'équipe BriefPilot" in body
    assert candidate.reason.startswith("This venue") and candidate.reason in body
    assert all(check.passed for check in proposal.checks)
    assert "language" in [check.name for check in proposal.checks]
    assert pipeline.approve("demo-09").status is Status.APPROVED


def test_french_request_still_gets_a_french_proposal(pipeline, by_id):
    proposal, _ = pipeline.process(by_id["demo-01"].text, "demo-01")
    assert proposal.email_body.startswith("Bonjour ") and "14 504,00 €" in proposal.email_body
    assert next(c for c in proposal.checks if c.name == "language").passed


def test_english_values_and_formats(by_id, pipeline):
    assert format_eur(14504.0, "en") == "14,504.00 EUR" and format_eur(414.4, "en") == "414.40 EUR"
    assert format_eur(14504.0) == "14 504,00 €" and format_eur(999.5, "en") == "999.50 EUR"
    assert find_amounts("14,504.00 EUR in total, that is 414.40 EUR per person") == [1450400, 41440]
    assert find_amounts("14 504,00 € au total, soit 414,40 € par personne") == [1450400, 41440]
    assert find_amounts("1,234,567.5 EUR") == [123456750]
    proposal, _ = pipeline.process(by_id["demo-09"].text, "demo-09")
    brief = proposal.brief.model_copy(update={"nights": 1, "region_preference": "Normandie"})
    values = build_values(DraftKind.PROPOSAL, brief, proposal.candidates, True)
    assert values["nights_label"] == "1 night" and values["greeting"].startswith("Hello ")
    assert values["region_note"] == region_note("Normandie", "en") and "widened our search" in values["region_note"]
    assert build_context(DraftKind.PROPOSAL, brief, proposal.candidates, True, values)["language"] == "en"


def test_english_clarification_and_decline(pipeline):
    missing, _ = pipeline.process(
        "Hello,\nWe would like to organise a seminar for our team of 20 people in Brittany.\n"
        "Could you send us a proposal?\nBest regards,\nJohn Smith\njohn.smith@acme.example", "en-missing")
    assert missing.status is Status.MISSING_INFO and missing.brief.language == "en"
    assert "the dates of your stay (arrival and departure)" in missing.email_body
    assert missing.email_body.startswith("Hello") and all(check.passed for check in missing.checks)

    wedding, _ = pipeline.process(
        "Hello,\nWe are looking for a venue for our wedding with 80 guests next summer.\n"
        "Thank you,\nEmma\nemma@family.example", "en-wedding")
    assert wedding.status is Status.OUT_OF_SCOPE and wedding.brief.language == "en"
    assert "corporate seminars" in wedding.email_body and all(check.passed for check in wedding.checks)
    shorter = pipeline.regenerate("en-wedding", "shorter, mention our website")
    assert len(shorter.email_body) < len(wedding.email_body) and "Please note: our website." in shorter.email_body


def test_verify_fails_a_draft_written_in_the_wrong_language(pipeline, by_id):
    def french(fake, context, knowledge):
        return fake.draft({**context, "language": "fr"}, knowledge)

    stubborn = with_llm(pipeline, FlakyLLM(None, draft=french))
    proposal, _ = stubborn.process(by_id["demo-09"].text, "demo-09")
    assert proposal.status is Status.ERROR
    check = next(c for c in proposal.checks if c.name == "language")
    assert not check.passed and check.detail == ("Le message semble rédigé en français alors que la demande est en "
                                                 "anglais.")
    with pytest.raises(VerificationError):
        stubborn.approve("demo-09")

    english, _ = pipeline.process(by_id["demo-01"].text, "demo-01")
    values = build_values(DraftKind.PROPOSAL, english.brief, english.candidates, False)
    context = {**build_context(DraftKind.PROPOSAL, english.brief, english.candidates, False, values), "language": "en"}
    data = FakeLLM().draft(context, "").data
    checks = verify(DraftKind.PROPOSAL, fill(data["subject"], values), fill(data["body"], values),
                    english.recipient, english.request_text, english.brief, english.candidates, False)
    assert [c.name for c in checks if not c.passed] == ["language"]
    assert "en anglais alors que la demande est en français" in next(c.detail for c in checks if not c.passed)


def test_english_amounts_are_still_verified(pipeline, by_id):
    proposal, _ = pipeline.process(by_id["demo-09"].text, "demo-09")
    total = format_eur(proposal.candidates[0].total_price, "en")
    with pytest.raises(VerificationError, match="Montants non calculés"):
        pipeline.approve("demo-09", body=proposal.email_body.replace(total, "1,000.00 EUR"))
    with pytest.raises(VerificationError, match="Mention interdite"):
        pipeline.approve("demo-09", body=proposal.email_body + "\nThe first night is free of charge.")


def test_gemini_prompts_ask_for_the_language_of_the_request():
    ranking = {"ranking": [{"venue_id": "v01", "reason": "A good fit."}]}
    draft = {"subject": "Subject", "body": "{greeting}"}
    stub = StubGenai([json.dumps(ranking), json.dumps(draft), json.dumps(draft)])
    client = GeminiClient(api_key="unused", model="test-model", client=stub, sleep=lambda _: None)
    client.rank({"group_size": 10, "language": "en"}, [{"id": "v01"}])
    context = {"kind": "proposal", "placeholders": ["greeting"], "candidate_count": 1}
    client.draft({**context, "language": "en"}, "Ton chaleureux.")
    client.draft(context, "Ton chaleureux.")
    rank_prompt, english, french = (call["contents"] for call in stub.calls)
    assert "short reason in English" in rank_prompt and '"vous"' not in rank_prompt
    assert "as an email in English" in english and "Ton chaleureux." in english
    assert "applies whatever the language of the email" in english
    assert "as an email in French" in french


# ---------------------------------------------------- 6. interrupted requests

def test_requests_left_in_nouvelle_are_marked_as_errors_at_startup(pipeline, by_id):
    pipeline.process(by_id["demo-01"].text, "demo-01")
    pipeline.store.save_proposal(Proposal(request_id="stuck-1", request_text=by_id["demo-06"].text))
    assert pipeline.get("stuck-1").status is Status.NEW

    client = TestClient(create_app(pipeline=pipeline))
    stuck = pipeline.get("stuck-1")
    assert stuck.status is Status.ERROR and stuck.error == MSG_INTERRUPTED and "redémarrage" in stuck.error
    assert pipeline.get("demo-01").status is Status.TO_VALIDATE
    event = pipeline.logs("stuck-1")[-1]
    assert (event.step, event.status) == ("recover", "error") and "restart" in event.error
    page = client.get("/?id=stuck-1").text
    assert "interrompu par un redémarrage" in page and "Traitement interrompu" in page
    assert "Relancer l'analyse" in page

    assert pipeline.recover_interrupted() == []
    assert client.post("/requests/stuck-1/retry").json()["status"] == "Hors périmètre"


def test_startup_survives_a_store_that_cannot_be_read(pipeline, caplog):
    class Broken(type(pipeline.store)):
        def list_proposals(self):
            from briefpilot.store.base import StoreError
            raise StoreError("base injoignable")

    broken = Pipeline(pipeline.settings, Broken(pipeline.settings.runtime_path, pipeline.settings.venues_path),
                      pipeline.outbox, pipeline.llm, pipeline.knowledge)
    with caplog.at_level("WARNING", logger="briefpilot.api"):
        client = TestClient(create_app(pipeline=broken))
    assert client.get("/health").status_code == 200
    assert any("interrupted requests" in record.getMessage() for record in caplog.records)


# -------------------------------------------------------------- 7. rate limiter

def test_rate_limiter_makes_extra_calls_wait_their_turn():
    clock = Clock()
    limiter = RateLimiter(3, clock=clock, sleep=clock.sleep)
    assert [limiter.acquire() for _ in range(3)] == [0.0, 0.0, 0.0]
    clock.now += 20
    assert limiter.acquire() == 40.0 and clock.now == 1060.0       # waited for the first call to leave the window
    assert limiter.acquire() == 0.0 and limiter.acquire() == 0.0   # the three first calls are all out
    assert limiter.acquire() == 60.0


def test_rate_limiter_never_allows_more_than_the_limit_in_a_minute():
    clock = Clock()
    limiter = RateLimiter(8, clock=clock, sleep=clock.sleep)
    times = []
    for _ in range(30):
        limiter.acquire()
        times.append(clock.now)
        clock.now += 1.5
    for index, start in enumerate(times):
        assert sum(1 for t in times[index:] if t - start < 60) <= 8
    unlimited = RateLimiter(0, clock=clock, sleep=lambda _: pytest.fail("no wait expected"))
    assert [unlimited.acquire() for _ in range(50)] == [0.0] * 50


def test_gemini_client_counts_every_call_including_retries():
    class ApiError(Exception):
        code = 503

    clock = Clock()
    stub = StubGenai([json.dumps(raw()), ApiError("busy"), json.dumps(raw()), json.dumps(raw())])
    client = GeminiClient(api_key="unused", model="test-model", client=stub, sleep=lambda _: None,
                          limiter=RateLimiter(2, clock=clock, sleep=clock.sleep))
    from tests.test_stage2_extraction import TODAY

    client.extract("x", TODAY)
    assert clock.now == 1000.0
    client.extract("x", TODAY)                       # second call fails, its retry is the third call of the minute
    assert clock.now == 1060.0 and len(stub.calls) == 3
    client.extract("x", TODAY)
    assert clock.now == 1060.0 and len(stub.calls) == 4


def test_gemini_max_rpm_setting(settings):
    assert Settings.from_env({}).gemini_max_rpm == DEFAULT_GEMINI_MAX_RPM == 8
    assert Settings.from_env({"GEMINI_MAX_RPM": "3"}).gemini_max_rpm == 3
    import dataclasses

    llm = build_llm(dataclasses.replace(settings, gemini_api_key="k", gemini_max_rpm=5))
    assert isinstance(llm, GeminiClient) and llm._limiter.max_per_minute == 5
    assert "GEMINI_MAX_RPM=8" in (ROOT / ".env.example").read_text(encoding="utf-8")
