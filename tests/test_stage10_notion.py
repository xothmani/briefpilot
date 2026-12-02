"""Notion visible and reliable: cache setting, refresh, knowledge panel, forbidden words, fallback.

Every Notion call goes through an httpx.MockTransport: nothing leaves the machine.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from briefpilot.api import FALLBACK_LABEL, create_app, knowledge_label
from briefpilot.config import Settings
from briefpilot.drafting import find_forbidden, verify
from briefpilot.knowledge.base import KnowledgePage, forbidden_entries
from briefpilot.knowledge.local import LocalKnowledge
from briefpilot.knowledge.notion import NotionKnowledge, page_url, parse_time
from briefpilot.llm.base import LLM, LLMResult
from briefpilot.llm.fake import FakeLLM
from briefpilot.llm.gemini import GeminiClient
from briefpilot.models import DraftKind, Proposal, Status
from briefpilot.service import Pipeline, VerificationError, build_knowledge
from tests.test_stage2_extraction import StubGenai

ROOT = Path(__file__).resolve().parent.parent
TOKEN = "secret-notion-token"
AVOID = "Mots et tournures à éviter"


def text_block(kind, text, block_id="b"):
    return {"id": block_id, "type": kind, "has_children": False, kind: {"rich_text": [{"plain_text": text}]}}


def child_page(page_id, title, edited):
    return {"id": page_id, "type": "child_page", "has_children": True, "last_edited_time": edited,
            "child_page": {"title": title}}


class MockNotion:
    """A root page with two child pages, served by an httpx.MockTransport."""

    def __init__(self):
        self.forbidden = ["feedback", "ASAP : préférer « au plus vite »", '"pas cher", "bon marché" : on parle de "tarif"']
        self.signature = "L'équipe Notion"
        self.style_edited = "2026-11-10T08:30:00.000Z"
        self.avoid_edited = "2026-11-12T14:05:00.000Z"
        self.down: int | str | None = None
        self.calls: list[str] = []

    def transport(self):
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        self.calls.append(request.url.path)
        if self.down == "network":
            raise httpx.ConnectError("no route to host")
        if self.down:
            return httpx.Response(self.down, json={"message": f"token {TOKEN} refused"})
        parts = request.url.path.split("/")[2:]
        if parts[0] == "pages":
            return httpx.Response(200, json={
                "url": "https://www.notion.so/Base-BriefPilot-0123456789abcdef", "last_edited_time": self.style_edited,
                "properties": {"title": {"type": "title", "title": [{"plain_text": "Base BriefPilot"}]}}})
        children = {
            "root": [child_page("aaaa-1111", "Ton et style", self.style_edited),
                     child_page("bbbb-2222", AVOID, self.avoid_edited)],
            "aaaa-1111": [text_block("bulleted_list_item", "Vouvoiement systématique."),
                          text_block("paragraph", f"Signature : {self.signature}")],
            "bbbb-2222": [text_block("paragraph", "Une entrée par puce.")]
                         + [text_block("bulleted_list_item", entry) for entry in self.forbidden],
        }
        return httpx.Response(200, json={"results": children.get(parts[1], []), "has_more": False, "next_cursor": None})


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def knowledge_for(mock, settings, cache_seconds=600.0, clock=None):
    return NotionKnowledge(TOKEN, "root", fallback=LocalKnowledge(settings.knowledge_dir),
                           transport=mock.transport(), cache_seconds=cache_seconds, clock=clock or Clock())


def pipeline_with(pipeline, knowledge, llm=None):
    return Pipeline(pipeline.settings, pipeline.store, pipeline.outbox, llm or pipeline.llm, knowledge)


@pytest.fixture
def mock():
    return MockNotion()


@pytest.fixture
def notion(pipeline, settings, mock):
    return pipeline_with(pipeline, knowledge_for(mock, settings))


# ----------------------------------------------------- 8. NOTION_CACHE_SECONDS

def test_notion_cache_seconds_setting(settings):
    assert Settings.from_env({}).notion_cache_seconds == 600
    assert Settings.from_env({"NOTION_CACHE_SECONDS": "0"}).notion_cache_seconds == 0
    assert Settings.from_env({"NOTION_CACHE_SECONDS": "45"}).notion_cache_seconds == 45
    configured = dataclasses.replace(settings, notion_token=TOKEN, notion_page_id="root", notion_cache_seconds=0)
    knowledge = build_knowledge(configured)
    assert isinstance(knowledge, NotionKnowledge) and knowledge._cache_seconds == 0
    assert "\nNOTION_CACHE_SECONDS=600" in (ROOT / ".env.example").read_text(encoding="utf-8")


def test_cache_is_used_for_the_configured_duration(mock, settings):
    clock = Clock()
    knowledge = knowledge_for(mock, settings, cache_seconds=600, clock=clock)
    knowledge.load()
    first = len(mock.calls)
    mock.signature = "L'équipe modifiée"
    clock.now += 599
    assert "L'équipe Notion" in knowledge.load().text and len(mock.calls) == first
    clock.now += 2
    assert "L'équipe modifiée" in knowledge.load().text and len(mock.calls) == 2 * first


def test_cache_of_zero_second_reads_notion_for_every_draft(pipeline, settings, mock, by_id):
    live = pipeline_with(pipeline, knowledge_for(mock, settings, cache_seconds=0))
    first, _ = live.process(by_id["demo-01"].text, "live-1")
    calls = len(mock.calls)
    mock.signature = "L'équipe en direct"
    second = live.regenerate("live-1")
    assert first.email_body.endswith("L'équipe Notion") and second.email_body.endswith("L'équipe en direct")
    assert len(mock.calls) == 2 * calls


# ------------------------------------------------ 9. Rafraîchir les consignes

def test_refresh_clears_the_cache_and_reloads_from_notion(mock, settings):
    knowledge = knowledge_for(mock, settings)
    assert "L'équipe Notion" in knowledge.load().text
    mock.signature = "L'équipe rafraîchie"
    assert "L'équipe Notion" in knowledge.load().text                # still cached
    bundle = knowledge.refresh()
    assert "L'équipe rafraîchie" in bundle.text and bundle.source == "NotionKnowledge"
    assert "L'équipe rafraîchie" in knowledge.load().text and bundle.loaded_at.tzinfo is not None
    local = LocalKnowledge(settings.knowledge_dir)
    assert local.refresh().titles == local.load().titles


def test_refresh_button_reports_pages_and_time(notion, mock, by_id):
    client = TestClient(create_app(pipeline=notion))
    home = client.get("/").text
    assert 'action="/ui/knowledge/refresh"' in home and ">Rafraîchir les consignes<" in home
    assert 'data-busy="Rafraîchissement…"' in home

    client.post("/webhook/request", json={"request_id": "demo-01", "text": by_id["demo-01"].text})
    mock.signature = "L'équipe rafraîchie"
    response = client.post("/ui/knowledge/refresh", data={"id": "demo-01"}, follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"].startswith("/?id=demo-01&msg=")
    page = client.get(response.headers["location"]).text
    import re
    assert re.search(r"Consignes rechargées depuis Notion : 2 pages lues à \d\d:\d\d:\d\d\.", page)
    assert client.post("/requests/demo-01/regenerate").json()["email_body"].endswith("L'équipe rafraîchie")

    data = client.post("/knowledge/refresh").json()
    assert data["source"] == "NotionKnowledge" and data["label"] == "Notion" and data["count"] == 2
    assert [p["title"] for p in data["pages"]] == ["Ton et style", AVOID] and data["warning"] is None
    assert data["pages"][1]["last_edited"].startswith("2026-11-12T14:05:00") and data["loaded_at"]


def test_refresh_with_local_knowledge_and_with_notion_down(pipeline, notion, mock):
    local = TestClient(create_app(pipeline=pipeline))
    page = local.post("/ui/knowledge/refresh", follow_redirects=True).text
    assert "Consignes rechargées depuis les fichiers locaux : 4 pages lues à" in page

    mock.down = 503
    client = TestClient(create_app(pipeline=notion))
    page = client.post("/ui/knowledge/refresh", follow_redirects=True).text
    assert "Notion indisponible : les consignes locales sont utilisées (4 pages lues à" in page
    assert 'class="banner banner-error"' in page
    data = client.post("/knowledge/refresh").json()
    assert data["label"] == FALLBACK_LABEL and data["count"] == 4 and data["warning"] == "Notion answered 503"


# --------------------------------------------------- 10. Consignes utilisées

def test_notion_pages_carry_their_last_edited_time_and_link(mock, settings):
    bundle = knowledge_for(mock, settings).load()
    style, avoid = bundle.pages
    assert (style.title, avoid.title) == ("Ton et style", AVOID)
    assert style.last_edited == datetime(2026, 11, 10, 8, 30, tzinfo=timezone.utc)
    assert avoid.last_edited == datetime(2026, 11, 12, 14, 5, tzinfo=timezone.utc)
    assert style.url == "https://www.notion.so/aaaa1111" == page_url("aaaa-1111")
    assert parse_time(None) is None and parse_time("hier") is None


def test_root_page_text_uses_the_page_link_and_time(mock, settings):
    knowledge = knowledge_for(mock, settings)
    original = mock.handle

    def with_root_text(request):
        response = original(request)
        if request.url.path.endswith("/blocks/root/children"):
            data = json.loads(response.content)
            data["results"].insert(0, text_block("paragraph", "Texte de la page racine."))
            return httpx.Response(200, json=data)
        return response

    knowledge.client._http = httpx.Client(base_url="https://api.notion.com/v1", transport=httpx.MockTransport(with_root_text),
                                          headers={"Authorization": f"Bearer {TOKEN}"})
    root = knowledge.load().pages[0]
    assert root.title == "Base BriefPilot" and root.url == "https://www.notion.so/Base-BriefPilot-0123456789abcdef"
    assert root.last_edited == datetime(2026, 11, 10, 8, 30, tzinfo=timezone.utc)


def test_local_pages_carry_their_file_time_and_no_link(settings):
    pages = LocalKnowledge(settings.knowledge_dir).load().pages
    assert len(pages) == 4 and all(page.url is None and page.last_edited.tzinfo is not None for page in pages)


def test_knowledge_used_is_stored_with_the_proposal_and_stays_correct(notion, mock, by_id):
    proposal, _ = notion.process(by_id["demo-01"].text, "demo-01")
    assert proposal.knowledge_source == "NotionKnowledge" and proposal.knowledge_warning is None
    assert [(p.title, p.url) for p in proposal.knowledge_pages] == [
        ("Ton et style", "https://www.notion.so/aaaa1111"), (AVOID, "https://www.notion.so/bbbb2222")]
    assert proposal.knowledge_pages[1].last_edited == datetime(2026, 11, 12, 14, 5, tzinfo=timezone.utc)
    assert proposal.forbidden_words == ["feedback", "ASAP", "pas cher", "bon marché"]

    mock.avoid_edited = "2026-11-16T09:00:00.000Z"                   # the page is edited in Notion afterwards
    mock.forbidden = ["feedback", "deadline"]
    notion.refresh_knowledge()
    stored = notion.get("demo-01")
    assert stored.knowledge_pages == proposal.knowledge_pages and stored.forbidden_words == proposal.forbidden_words
    other, _ = notion.process(by_id["demo-06"].text, "demo-06")
    assert other.knowledge_pages[1].last_edited == datetime(2026, 11, 16, 9, 0, tzinfo=timezone.utc)
    assert other.forbidden_words == ["feedback", "deadline"]
    regenerated = notion.regenerate("demo-01")
    assert regenerated.knowledge_pages == other.knowledge_pages and regenerated.forbidden_words == ["feedback", "deadline"]


def test_panel_shows_source_titles_times_and_links(notion, by_id):
    client = TestClient(create_app(pipeline=notion))
    client.post("/webhook/request", json={"request_id": "demo-01", "text": by_id["demo-01"].text})
    html = client.get("/?id=demo-01").text
    panel = html[html.index("Consignes utilisées"):html.index("<h2>Vérifications</h2>")]
    assert '<span class="kind">Notion</span>' in panel and FALLBACK_LABEL not in panel
    assert "<strong>Ton et style</strong>" in panel and f"<strong>{AVOID}</strong>" in panel
    expected = datetime(2026, 11, 12, 14, 5, tzinfo=timezone.utc).astimezone().strftime("%d/%m/%Y à %H:%M")
    assert f"modifiée le {expected}" in panel
    assert 'href="https://www.notion.so/bbbb2222" target="_blank" rel="noopener">Ouvrir dans Notion<' in panel
    assert panel.count("Ouvrir dans Notion") == 2 and "feedback, ASAP, pas cher, bon marché" in panel


def test_panel_with_local_knowledge_and_without_draft(client_local, by_id):
    client_local.post("/webhook/request", json={"request_id": "demo-01", "text": by_id["demo-01"].text})
    html = client_local.get("/?id=demo-01").text
    panel = html[html.index("Consignes utilisées"):html.index("<h2>Vérifications</h2>")]
    assert '<span class="kind">Fichiers locaux</span>' in panel and "Ouvrir dans Notion" not in panel
    assert panel.count("modifiée le ") == 4 and "Ton et style des e-mails" in panel
    client_local.post("/webhook/request", json={"request_id": "demo-08", "text": by_id["demo-08"].text})
    assert "Consignes utilisées" not in client_local.get("/?id=demo-08").text       # no draft, no knowledge read


@pytest.fixture
def client_local(pipeline):
    return TestClient(create_app(pipeline=pipeline))


def test_timeline_names_the_knowledge_pages_of_the_draft_step(notion, by_id):
    notion.process(by_id["demo-01"].text, "demo-01")
    event = next(e for e in notion.logs("demo-01") if e.step == "draft")
    assert event.input_summary == (f"kind=proposal, knowledge_source=NotionKnowledge, "
                                   f"pages=['Ton et style', '{AVOID}'], forbidden_words=4")
    html = TestClient(create_app(pipeline=notion)).get("/?id=demo-01").text
    timeline = html[html.index("<h2>Chronologie</h2>"):]
    assert "knowledge_source=NotionKnowledge" in timeline and "Ton et style" in timeline and "éviter" in timeline


def test_old_proposals_without_knowledge_pages_still_load_and_render(pipeline, by_id, client_local):
    proposal, _ = pipeline.process(by_id["demo-01"].text, "demo-01")
    data = proposal.model_dump(mode="json")
    for name in ("knowledge_pages", "knowledge_warning", "forbidden_words"):
        del data[name]
    old = Proposal.model_validate(data)
    assert old.knowledge_pages == [] and old.forbidden_words == []
    pipeline.store.save_proposal(old)
    assert "Le détail des pages n'a pas été enregistré" in client_local.get("/?id=demo-01").text
    assert pipeline.approve("demo-01").status is Status.APPROVED


# ----------------------------------------------------- 11. forbidden words

def page(text, title=AVOID):
    return KnowledgePage(title=title, text=text)


def test_forbidden_entries_one_per_bullet():
    text = ("Une entrée par puce.\n- feedback\n- ASAP : préférer \"au plus vite\"\n* Deadline.\n"
            "- \"pas cher\", « bon marché », “low cost” : on parle de \"tarif\" et de \"budget\"\n"
            "- \"malheureusement\" en ouverture de message : commencer par ce qui est possible\n"
            "1. n'hésitez pas à\n- FEEDBACK\n- " + "x" * 81 + "\n-\nPas une puce : ignoré")
    assert forbidden_entries([page(text)]) == [
        "feedback", "ASAP", "Deadline", "pas cher", "bon marché", "low cost", "malheureusement", "n'hésitez pas à"]
    assert forbidden_entries([page("- feedback", title="Ton et style")]) == []
    assert forbidden_entries([page("- feedback", title="MOTS A EVITER")]) == ["feedback"]
    assert forbidden_entries([]) == []


def test_local_page_lists_the_house_words(settings):
    entries = forbidden_entries(LocalKnowledge(settings.knowledge_dir).load().pages)
    for word in ["pas cher", "low cost", "remise", "garanti", "n'hésitez pas à", "malheureusement", "ASAP", "feedback"]:
        assert word in entries, word
    assert "tarif" not in entries and "budget" not in entries and "au plus vite" not in entries


def test_find_forbidden_matches_whole_words_whatever_the_case_or_accents():
    entries = ["feedback", "ASAP", "bon marché", "n'hésitez pas à"]
    assert find_forbidden("Merci pour votre Feedback, à traiter asap.", entries) == ["feedback", "ASAP"]
    assert find_forbidden("Un lieu BON MARCHE. N’hésitez pas à revenir vers nous.", entries) == [
        "bon marché", "n'hésitez pas à"]
    assert find_forbidden("Les feedbacks et un marché bon enfant.", entries) == []


def test_verify_names_the_forbidden_word(pipeline, by_id):
    proposal, _ = pipeline.process(by_id["demo-06"].text, "demo-06")
    args = (DraftKind.DECLINE, proposal.email_subject, proposal.email_body + "\nMerci pour votre feedback, ASAP.",
            proposal.recipient, proposal.request_text, proposal.brief, [], False)
    checks = verify(*args, forbidden_words=["feedback", "ASAP", "deadline"])
    failed = [c for c in checks if not c.passed]
    assert [c.name for c in failed] == ["forbidden_words"]
    assert failed[0].detail == "Mots ou tournures à éviter présents : « feedback », « ASAP »"
    assert "forbidden_words" not in [c.name for c in verify(*args)]
    clean = verify(DraftKind.DECLINE, proposal.email_subject, proposal.email_body, *args[3:],
                   forbidden_words=["feedback"])
    assert next(c for c in clean if c.name == "forbidden_words").passed


class WordyLLM(LLM):
    """FakeLLM that slips a word into every draft."""

    name = "WordyLLM"

    def __init__(self, word):
        self.fake, self.word, self.contexts = FakeLLM(), word, []

    def extract(self, text, today):
        return self.fake.extract(text, today)

    def rank(self, brief, venues):
        return self.fake.rank(brief, venues)

    def draft(self, context, knowledge, instruction=None):
        self.contexts.append(context)
        data = self.fake.draft(context, knowledge, instruction).data
        data["body"] = data["body"].replace("Merci pour votre demande", f"Merci pour votre {self.word}")
        return LLMResult(data=data)


def test_a_draft_using_a_word_listed_in_notion_fails_and_the_panel_names_it(pipeline, settings, mock, by_id):
    llm = WordyLLM("feedback")
    wordy = pipeline_with(pipeline, knowledge_for(mock, settings, cache_seconds=0), llm)
    proposal, _ = wordy.process(by_id["demo-01"].text, "demo-01")
    assert proposal.status is Status.ERROR and len(proposal.candidates) == 2
    failed = [c for c in proposal.checks if not c.passed]
    assert [c.name for c in failed] == ["forbidden_words"] and "« feedback »" in failed[0].detail
    assert llm.contexts[0]["forbidden_words"] == ["feedback", "ASAP", "pas cher", "bon marché"]
    with pytest.raises(VerificationError, match="« feedback »"):
        wordy.approve("demo-01")

    html = TestClient(create_app(pipeline=wordy)).get("/?id=demo-01").text
    checks_panel = html[html.index("<h2>Vérifications</h2>"):html.index("<h2>Chronologie</h2>")]
    assert "Aucun mot ni tournure à éviter" in checks_panel and "✗" in checks_panel
    assert "Mots ou tournures à éviter présents : « feedback »" in checks_panel

    mock.forbidden = ["deadline"]                                   # the word is removed from the Notion page
    fixed = wordy.regenerate("demo-01")
    assert fixed.status is Status.TO_VALIDATE and all(c.passed for c in fixed.checks)
    assert "feedback" in fixed.email_body and fixed.forbidden_words == ["deadline"]


def test_a_word_added_in_notion_is_enforced_on_the_next_draft(pipeline, settings, mock, by_id):
    live = pipeline_with(pipeline, knowledge_for(mock, settings, cache_seconds=0))
    proposal, _ = live.process(by_id["demo-01"].text, "demo-01")
    assert proposal.status is Status.TO_VALIDATE
    assert next(c for c in proposal.checks if c.name == "forbidden_words").passed
    mock.forbidden.append("sélection")
    blocked = live.regenerate("demo-01")
    assert blocked.status is Status.ERROR
    assert "« sélection »" in next(c.detail for c in blocked.checks if c.name == "forbidden_words")
    assert blocked.candidates == proposal.candidates


def test_human_edits_are_checked_against_the_stored_words(notion, mock, by_id):
    proposal, _ = notion.process(by_id["demo-01"].text, "demo-01")
    with pytest.raises(VerificationError, match="« pas cher »"):
        notion.approve("demo-01", body=proposal.email_body + "\nUn lieu vraiment pas cher.")
    assert notion.approve("demo-01", body=proposal.email_body + "\nÀ très vite.").status is Status.APPROVED


def test_gemini_prompt_lists_the_forbidden_words():
    draft = {"subject": "Sujet", "body": "{greeting}"}
    stub = StubGenai([json.dumps(draft), json.dumps(draft)])
    client = GeminiClient(api_key="unused", model="test-model", client=stub, sleep=lambda _: None)
    context = {"kind": "decline", "placeholders": ["greeting"]}
    client.draft({**context, "forbidden_words": ["feedback", "pas cher"]}, "Guide.")
    client.draft(context, "Guide.")
    with_words, without = (call["contents"] for call in stub.calls)
    assert '- Never use these words or phrases, in any form: "feedback", "pas cher"\n' in with_words
    assert "Never use these words" not in without


# ----------------------------------------------------- 12. Notion unreachable

@pytest.mark.parametrize("failure", ["network", 401, 500])
def test_notion_down_falls_back_to_local_files_and_never_blocks(pipeline, settings, mock, by_id, failure, caplog):
    mock.down = failure
    down = pipeline_with(pipeline, knowledge_for(mock, settings, cache_seconds=0))
    with caplog.at_level("WARNING"):
        proposal, _ = down.process(by_id["demo-01"].text, "demo-01")
    assert proposal.status is Status.TO_VALIDATE and all(c.passed for c in proposal.checks)
    assert proposal.knowledge_source == "LocalKnowledge (fallback from NotionKnowledge)"
    assert proposal.knowledge_warning and TOKEN not in proposal.knowledge_warning
    assert len(proposal.knowledge_pages) == 4 and all(p.url is None for p in proposal.knowledge_pages)
    assert "malheureusement" in proposal.forbidden_words and proposal.email_body.endswith("L'équipe BriefPilot")
    assert TOKEN not in caplog.text and TOKEN not in json.dumps([e.model_dump(mode="json") for e in down.logs("demo-01")])
    assert knowledge_label(proposal.knowledge_source) == FALLBACK_LABEL

    html = TestClient(create_app(pipeline=down)).get("/?id=demo-01").text
    panel = html[html.index("Consignes utilisées"):html.index("<h2>Vérifications</h2>")]
    assert f'<span class="kind">{FALLBACK_LABEL}</span>' in panel and 'class="note"' in panel
    assert "La demande n'a pas été bloquée." in panel and TOKEN not in html

    mock.down = None
    recovered = down.regenerate("demo-01")
    assert recovered.knowledge_source == "NotionKnowledge" and recovered.knowledge_warning is None
    assert recovered.email_body.endswith("L'équipe Notion")


def test_knowledge_labels():
    assert knowledge_label("NotionKnowledge") == "Notion" and knowledge_label("LocalKnowledge") == "Fichiers locaux"
    assert knowledge_label("LocalKnowledge (fallback from NotionKnowledge)") == "Consignes locales (Notion indisponible)"
    assert knowledge_label(None) == "Inconnue"


# --------------------------------------------------------------- 13. documents

def test_docs_cover_the_notion_live_edit_and_the_reset_script():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    demo = (ROOT / "docs" / "demo_script.md").read_text(encoding="utf-8")
    for text in (readme, demo):
        assert "Notion live edit" in text and "scripts/reset_demo.py" in text and "NOTION_CACHE_SECONDS=0" in text
        assert "Rafraîchir les consignes" in text and "Mots et tournures à éviter" in text
    assert "GEMINI_MAX_RPM" in readme and "Consignes utilisées" in readme and "—" not in readme + demo
