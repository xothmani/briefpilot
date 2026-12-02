import dataclasses
import email
import email.policy
import imaplib
import json

import httpx
import pytest

from briefpilot.knowledge.local import LocalKnowledge
from briefpilot.knowledge.notion import NotionClient, NotionKnowledge, block_to_text, markdown_to_blocks, setup_pages
from briefpilot.llm.fake import FakeLLM
from briefpilot.models import LogEvent, Proposal, SeminarBrief, Status
from briefpilot.outbox.base import OutboxError
from briefpilot.outbox.file import FileOutbox
from briefpilot.outbox.gmail import GmailDraftOutbox, find_drafts_mailbox
from briefpilot.service import AdapterError, Pipeline
from briefpilot.store.airtable import TABLES, AirtableClient, AirtableStore, fields_to_venue, setup_base, venue_to_fields
from briefpilot.store.base import StoreError


# =================================================================== Airtable

class FakeAirtable:
    """In-memory Airtable behind an httpx.MockTransport."""

    def __init__(self, tables=("Requests", "Venues", "Logs"), page_size=100):
        self.tables = {name: [] for name in tables}
        self.calls = []
        self.page_size = page_size
        self.fail_with = None
        self.rate_limited = 0

    def transport(self):
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tok"
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, request.url.path, dict(request.url.params), body))
        if self.rate_limited:
            self.rate_limited -= 1
            return httpx.Response(429, json={"errors": [{"error": "RATE_LIMIT_REACHED"}]})
        if self.fail_with:
            return httpx.Response(self.fail_with, json={"error": {"type": "X", "message": "secret tok detail"}})
        parts = request.url.path.split("/")[2:]                    # after /v0
        if parts[0] == "meta":
            if request.method == "GET":
                return httpx.Response(200, json={"tables": [{"id": f"tbl{n}", "name": n} for n in self.tables]})
            self.tables[body["name"]] = []
            return httpx.Response(200, json={"id": "tblNew", "name": body["name"]})
        table = parts[1]
        if table not in self.tables:
            return httpx.Response(404, json={"error": "NOT_FOUND"})
        rows = self.tables[table]
        if request.method == "GET":
            formula = request.url.params.get("filterByFormula")
            selected = rows
            if formula:
                field, value = formula.split("=", 1)
                selected = [r for r in rows if r["fields"].get(field.strip("{}")) == value.strip("'")]
            start = int(request.url.params.get("offset", 0))
            page = selected[start:start + self.page_size]
            payload = {"records": page}
            if start + self.page_size < len(selected):
                payload["offset"] = str(start + self.page_size)
            return httpx.Response(200, json=payload)
        if request.method == "POST":
            assert len(body["records"]) <= 10
            for record in body["records"]:
                rows.append({"id": f"rec{len(rows)}", "fields": record["fields"]})
            return httpx.Response(200, json={"records": body["records"]})
        if request.method == "PATCH":
            key = body["performUpsert"]["fieldsToMergeOn"][0]
            for record in body["records"]:
                current = next((r for r in rows if r["fields"].get(key) == record["fields"][key]), None)
                if current:
                    current["fields"].update(record["fields"])
                else:
                    rows.append({"id": f"rec{len(rows)}", "fields": record["fields"]})
            return httpx.Response(200, json={"records": body["records"]})
        return httpx.Response(405)


@pytest.fixture
def airtable():
    return FakeAirtable()


def store_for(fake, sleeps=None):
    return AirtableStore("tok", "appBase", transport=fake.transport(), sleep=(sleeps if sleeps is not None else []).append)


def test_airtable_proposal_round_trip(airtable):
    store = store_for(airtable)
    assert store.get_proposal("r1") is None and store.list_proposals() == []
    proposal = Proposal(request_id="r1", request_text="Séminaire d'été", status=Status.TO_VALIDATE,
                        brief=SeminarBrief(company="Novatech", contact_email="c@novatech.example", group_size=35))
    store.save_proposal(proposal)
    store.save_proposal(Proposal(request_id="r2"))
    assert store.get_proposal("r1") == proposal
    fields = airtable.tables["Requests"][0]["fields"]
    assert fields["status"] == "À valider" and fields["company"] == "Novatech" and fields["group_size"] == 35
    store.save_proposal(proposal.model_copy(update={"status": Status.APPROVED}))
    assert len(airtable.tables["Requests"]) == 2                    # upsert, not a second row
    assert store.get_proposal("r1").status is Status.APPROVED
    assert [p.request_id for p in store.list_proposals()] == ["r2", "r1"]
    method, path, params, _ = next(c for c in airtable.calls if c[0] == "GET")
    assert path == "/v0/appBase/Requests" and params["filterByFormula"] == "{request_id}='r1'"


def test_airtable_logs(airtable):
    store = store_for(airtable)
    store.add_log(LogEvent(request_id="r1", step="extract", input_summary="from a@b.fr"))
    store.add_log(LogEvent(request_id="r1", step="route"))
    store.add_log(LogEvent(request_id="r2", step="extract"))
    logs = store.get_logs("r1")
    assert [e.step for e in logs] == ["extract", "route"] and logs[0].input_summary == "from a***@b.fr"
    assert "a@b.fr" not in json.dumps(airtable.tables["Logs"])


def test_airtable_follows_pagination():
    fake = FakeAirtable(page_size=2)
    store = store_for(fake)
    for index in range(5):
        store.save_proposal(Proposal(request_id=f"r{index}"))
    assert len(store.list_proposals()) == 5
    assert sum(1 for c in fake.calls if c[0] == "GET" and c[2].get("offset")) == 2


def test_airtable_venues_round_trip(airtable, venues):
    assert fields_to_venue(venue_to_fields(venues[0])) == venues[0]
    store = store_for(airtable)
    with pytest.raises(StoreError, match="setup_airtable"):
        store.list_venues()
    store.client.create("Venues", [venue_to_fields(v) for v in venues])
    assert store.list_venues() == venues


def test_airtable_setup_creates_tables_and_seeds_venues(venues):
    fake = FakeAirtable(tables=("Table 1",))
    client = AirtableClient("tok", "appBase", transport=fake.transport())
    summary = setup_base(client, venues)
    assert summary == {"tables_created": ["Requests", "Venues", "Logs"], "tables_existing": [], "venues_added": 20}
    created = [c for c in fake.calls if c[0] == "POST" and c[1] == "/v0/meta/bases/appBase/tables"]
    assert [c[3]["name"] for c in created] == ["Requests", "Venues", "Logs"]
    assert created[1][3]["fields"] == TABLES["Venues"] and created[0][3]["fields"][0]["name"] == "request_id"
    assert len(fake.tables["Venues"]) == 20
    again = setup_base(client, venues)
    assert again == {"tables_created": [], "tables_existing": ["Logs", "Requests", "Venues"], "venues_added": 0}
    assert AirtableStore("tok", "appBase", transport=fake.transport()).list_venues() == venues


def test_airtable_retries_on_rate_limit(airtable):
    sleeps = []
    store = store_for(airtable, sleeps)
    airtable.rate_limited = 2
    assert store.list_proposals() == [] and sleeps == [1.0, 2.0]
    airtable.rate_limited = 3
    with pytest.raises(StoreError, match="429"):
        store.list_proposals()


@pytest.mark.parametrize("code,hint", [(401, "AIRTABLE_TOKEN"), (403, "droits"), (404, "AIRTABLE_BASE_ID"),
                                       (422, "structure"), (500, "Réessayez")])
def test_airtable_errors_are_clear_and_hide_details(airtable, code, hint):
    airtable.fail_with = code
    with pytest.raises(StoreError) as info:
        store_for(airtable).save_proposal(Proposal(request_id="r1"))
    assert str(code) in str(info.value) and hint in str(info.value) and "tok" not in str(info.value)


def test_airtable_network_failure_is_a_store_error():
    def refuse(request):
        raise httpx.ConnectError("no route to host")

    store = AirtableStore("tok", "appBase", transport=httpx.MockTransport(refuse))
    with pytest.raises(StoreError, match="injoignable"):
        store.get_proposal("r1")


def test_airtable_unreadable_record(airtable):
    airtable.tables["Requests"].append({"id": "rec0", "fields": {"request_id": "r1", "payload": "{broken"}})
    with pytest.raises(StoreError, match="illisible"):
        store_for(airtable).get_proposal("r1")


def test_full_flow_on_airtable_store(airtable, settings, venues, by_id):
    store = store_for(airtable)
    store.client.create("Venues", [venue_to_fields(v) for v in venues])
    pipeline = Pipeline(settings, store, FileOutbox(settings.outbox_path, settings.sender), FakeLLM(),
                        LocalKnowledge(settings.knowledge_dir))
    proposal, _ = pipeline.process(by_id["demo-01"].text, "demo-01")
    assert proposal.status is Status.TO_VALIDATE and len(airtable.tables["Logs"]) == 8
    assert pipeline.process("autre", "demo-01")[1] is True
    assert pipeline.approve("demo-01").status is Status.APPROVED
    assert airtable.tables["Requests"][0]["fields"]["status"] == "Approuvée"
    assert pipeline.health()["store"] == "AirtableStore"
    airtable.fail_with = 401
    with pytest.raises(AdapterError, match="Stockage indisponible \\(AirtableStore\\)"):
        pipeline.list()


# ====================================================================== Gmail

LIST_FR = [b'(\\HasNoChildren) "/" "INBOX"', b'(\\HasChildren \\Noselect) "/" "[Gmail]"',
           b'(\\HasNoChildren \\Sent) "/" "[Gmail]/Messages envoy&AOk-s"',
           b'(\\Drafts \\HasNoChildren) "/" "[Gmail]/Brouillons"']


class FakeImap:
    def __init__(self, lines=LIST_FR, login_error=None, append_status="OK"):
        self.lines, self.login_error, self.append_status = lines, login_error, append_status
        self.connected_to = None
        self.logged_in = None
        self.appended = []
        self.logged_out = False

    def __call__(self, host, port):
        self.connected_to = (host, port)
        return self

    def login(self, user, password):
        if self.login_error:
            raise self.login_error
        self.logged_in = (user, password)
        return "OK", [b"done"]

    def list(self):
        return "OK", self.lines

    def append(self, mailbox, flags, date_time, message):
        self.appended.append((mailbox, flags, date_time, message))
        return self.append_status, [b"done"]

    def logout(self):
        self.logged_out = True
        return "BYE", []


def test_drafts_mailbox_is_found_by_special_use_flag_only():
    assert find_drafts_mailbox(LIST_FR) == '"[Gmail]/Brouillons"'
    assert find_drafts_mailbox([b'(\\HasNoChildren \\Drafts) "/" Entwuerfe']) == "Entwuerfe"
    assert find_drafts_mailbox([b'(\\HasNoChildren) "/" "Drafts"', b'(\\HasNoChildren) "/" "[Gmail]/Drafts"']) is None
    assert find_drafts_mailbox([None, b"garbage"]) is None


def test_gmail_outbox_appends_a_draft_and_never_sends():
    imap = FakeImap()
    outbox = GmailDraftOutbox("me@gmail.com", "app-pass", imap_factory=imap)
    reference = outbox.create_draft("r1", "claire@novatech.example", "Votre séminaire", "Bonjour,\n\n14 504,00 €")
    assert reference == "gmail:[Gmail]/Brouillons"
    assert imap.connected_to == ("imap.gmail.com", 993) and imap.logged_in == ("me@gmail.com", "app-pass")
    mailbox, flags, _, raw = imap.appended[0]
    assert mailbox == '"[Gmail]/Brouillons"' and flags == "(\\Draft)" and imap.logged_out
    message = email.message_from_bytes(raw, policy=email.policy.default)
    assert message["To"] == "claire@novatech.example" and message["From"] == "me@gmail.com"
    assert message["Subject"] == "Votre séminaire" and "14 504,00 €" in message.get_content()
    assert not hasattr(imap, "sendmail")


def test_gmail_outbox_quotes_unquoted_names_with_spaces():
    imap = FakeImap(lines=[b'(\\Drafts) "/" My Drafts'])
    GmailDraftOutbox("me@gmail.com", "p", imap_factory=imap).create_draft("r1", "a@b.fr", "s", "b")
    assert imap.appended[0][0] == '"My Drafts"'


@pytest.mark.parametrize("imap,message", [
    (FakeImap(login_error=imaplib.IMAP4.error("AUTHENTICATIONFAILED app-pass")), "GMAIL_APP_PASSWORD"),
    (FakeImap(login_error=ConnectionRefusedError("refused")), "injoignable"),
    (FakeImap(lines=[b'(\\HasNoChildren) "/" "INBOX"']), "Aucun dossier Brouillons"),
    (FakeImap(append_status="NO"), "refusé"),
])
def test_gmail_outbox_errors_are_clear(imap, message):
    with pytest.raises(OutboxError, match=message) as info:
        GmailDraftOutbox("me@gmail.com", "app-pass", imap_factory=imap).create_draft("r1", "a@b.fr", "s", "b")
    assert "app-pass" not in str(info.value)


def test_gmail_failure_surfaces_as_a_french_message_on_approve(pipeline, by_id):
    broken = GmailDraftOutbox("me@gmail.com", "p", imap_factory=FakeImap(login_error=imaplib.IMAP4.error("no")))
    gmail = Pipeline(pipeline.settings, pipeline.store, broken, FakeLLM(), pipeline.knowledge)
    gmail.process(by_id["demo-01"].text, "demo-01")
    with pytest.raises(AdapterError, match="GmailDraftOutbox"):
        gmail.approve("demo-01")
    assert gmail.get("demo-01").status is Status.TO_VALIDATE and gmail.health()["outbox"] == "GmailDraftOutbox"


# ===================================================================== Notion

def rich(text):
    return {"rich_text": [{"plain_text": text}]}


def block(kind, text, block_id="b", has_children=False):
    return {"id": block_id, "type": kind, "has_children": has_children, kind: rich(text)}


def child_page(page_id, title):
    return {"id": page_id, "type": "child_page", "has_children": True, "child_page": {"title": title}}


class FakeNotion:
    def __init__(self):
        self.children = {
            "root": [child_page("p1", "Ton et style"), child_page("p2", "FAQ")],
            "p1": [block("heading_2", "Style"), block("bulleted_list_item", "Vouvoiement", "list1", True),
                   block("paragraph", "Signature : L'équipe Notion"), {"id": "d", "type": "divider", "divider": {}},
                   {"id": "img", "type": "image", "image": {}}],
            "list1": [block("bulleted_list_item", "Toujours")],
            "p2": [block("paragraph", "Acompte de 30 %."), child_page("p3", "Annulation")],
            "p3": [block("numbered_list_item", "Plus de 60 jours : remboursé.")],
        }
        self.calls = []
        self.fail_with = None
        self.created = []
        self.page_size = 100

    def transport(self):
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer secret" and request.headers["Notion-Version"]
        self.calls.append((request.method, request.url.path))
        if self.fail_with == "network":
            raise httpx.ConnectTimeout("timeout")
        if self.fail_with:
            return httpx.Response(self.fail_with, json={"message": "nope"})
        parts = request.url.path.split("/")[2:]
        if request.method == "POST" and parts == ["pages"]:
            self.created.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "new"})
        if parts[0] == "pages":
            return httpx.Response(200, json={"properties": {"title": {"type": "title", "title": [{"plain_text": "Base BriefPilot"}]}}})
        blocks = self.children.get(parts[1], [])
        start = int(request.url.params.get("start_cursor", 0))
        page = blocks[start:start + self.page_size]
        more = start + self.page_size < len(blocks)
        return httpx.Response(200, json={"results": page, "has_more": more,
                                         "next_cursor": str(start + self.page_size) if more else None})


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def notion_knowledge(fake, settings, clock=None):
    return NotionKnowledge("secret", "root", fallback=LocalKnowledge(settings.knowledge_dir),
                           transport=fake.transport(), clock=clock or Clock())


def test_notion_reads_the_page_and_its_child_pages_as_plain_text(settings):
    bundle = notion_knowledge(FakeNotion(), settings).load()
    assert bundle.source == "NotionKnowledge" and bundle.warning is None
    assert bundle.titles == ["Ton et style", "FAQ", "Annulation"]
    assert bundle.pages[0].text == "## Style\n- Vouvoiement\n  - Toujours\nSignature : L'équipe Notion\n---"
    assert bundle.pages[1].text == "Acompte de 30 %." and bundle.pages[2].text == "1. Plus de 60 jours : remboursé."


def test_notion_includes_text_written_on_the_root_page(settings):
    fake = FakeNotion()
    fake.children["root"].insert(0, block("paragraph", "Consignes générales."))
    bundle = notion_knowledge(fake, settings).load()
    assert bundle.titles[0] == "Base BriefPilot" and bundle.pages[0].text == "Consignes générales."


def test_notion_follows_pagination(settings):
    fake = FakeNotion()
    fake.page_size = 1
    assert notion_knowledge(fake, settings).load().titles == ["Ton et style", "FAQ", "Annulation"]


def test_notion_is_cached_for_ten_minutes(settings):
    fake, clock = FakeNotion(), Clock()
    knowledge = notion_knowledge(fake, settings, clock)
    first = knowledge.load()
    calls = len(fake.calls)
    clock.now += 599
    assert knowledge.load() is first and len(fake.calls) == calls
    clock.now += 2
    fake.children["p2"][0] = block("paragraph", "Acompte de 40 %.")
    assert knowledge.load().pages[1].text == "Acompte de 40 %." and len(fake.calls) > calls


@pytest.mark.parametrize("failure", [401, 404, 500, "network"])
def test_notion_failure_falls_back_to_local_knowledge_with_a_warning(settings, caplog, failure):
    fake = FakeNotion()
    fake.fail_with = failure
    knowledge = notion_knowledge(fake, settings)
    with caplog.at_level("WARNING", logger="briefpilot.notion"):
        bundle = knowledge.load()
    assert bundle.source == "LocalKnowledge (fallback from NotionKnowledge)" and bundle.warning
    assert bundle.titles[0] == "Ton et style des e-mails" and len(bundle.pages) == 4
    assert "falling back to LocalKnowledge" in caplog.text and "secret" not in caplog.text
    fake.fail_with = None                                         # a failure is not cached
    assert knowledge.load().source == "NotionKnowledge"


def test_empty_notion_page_falls_back(settings):
    fake = FakeNotion()
    fake.children = {"root": []}
    bundle = notion_knowledge(fake, settings).load()
    assert bundle.source.startswith("LocalKnowledge") and "empty" in bundle.warning


def test_flow_logs_notion_source_and_pages(pipeline, settings, by_id):
    fake = FakeNotion()
    notion = Pipeline(pipeline.settings, pipeline.store, pipeline.outbox, FakeLLM(), notion_knowledge(fake, settings))
    proposal, _ = notion.process(by_id["demo-01"].text, "n-1")
    event = next(e for e in notion.logs("n-1") if e.step == "draft")
    assert "knowledge_source=NotionKnowledge" in event.input_summary and "'FAQ'" in event.input_summary
    assert proposal.email_body.endswith("L'équipe Notion") and proposal.knowledge_source == "NotionKnowledge"
    assert notion.health()["knowledge"] == "NotionKnowledge"

    fake.fail_with = 500
    down = Pipeline(pipeline.settings, pipeline.store, pipeline.outbox, FakeLLM(), notion_knowledge(fake, settings))
    fallback, _ = down.process(by_id["demo-01"].text, "n-2")
    event = next(e for e in down.logs("n-2") if e.step == "draft")
    assert "fallback from NotionKnowledge" in event.input_summary and "warning=Notion answered 500" in event.input_summary
    assert fallback.status is Status.TO_VALIDATE and fallback.email_body.endswith("L'équipe BriefPilot")
    assert [c.total_price for c in fallback.candidates] == [c.total_price for c in proposal.candidates]


def test_block_and_markdown_conversion():
    assert block_to_text(block("quote", "Citation")) == "> Citation"
    assert block_to_text({"type": "paragraph", "paragraph": {"rich_text": []}}) == ""
    assert block_to_text({"type": "unsupported"}) == ""
    blocks = markdown_to_blocks("## Titre\n\n- point\n   - sous-point\n1. étape\nTexte libre\n### Petit\n# Grand")
    assert [b["type"] for b in blocks] == ["heading_2", "bulleted_list_item", "bulleted_list_item",
                                          "numbered_list_item", "paragraph", "heading_3", "heading_1"]
    assert blocks[3]["numbered_list_item"]["rich_text"][0]["text"]["content"] == "étape"
    long = markdown_to_blocks("x" * 4500)[0]["paragraph"]["rich_text"]
    assert [len(item["text"]["content"]) for item in long] == [2000, 2000, 500]


def test_setup_notion_creates_the_four_pages_once(settings):
    fake = FakeNotion()
    fake.children["root"] = [child_page("p9", "Questions fréquentes")]
    summary = setup_pages(NotionClient("secret", transport=fake.transport()), "root", settings.knowledge_dir)
    assert summary == {"created": ["Ton et style des e-mails", "Structure de l'e-mail de proposition",
                                   "Mots et tournures à éviter"], "skipped": ["Questions fréquentes"]}
    first = fake.created[0]
    assert first["parent"] == {"page_id": "root"}
    assert first["properties"]["title"]["title"][0]["text"]["content"] == "Ton et style des e-mails"
    texts = [b[b["type"]]["rich_text"][0]["text"]["content"] for b in first["children"]]
    assert "Signature : L'équipe BriefPilot" in texts and first["children"][0]["type"] == "bulleted_list_item"


def test_notion_round_trip_keeps_the_guidance(settings):
    """Pages created by setup_notion read back with the same signature lines."""
    fake = FakeNotion()
    fake.children = {"root": []}
    setup_pages(NotionClient("secret", transport=fake.transport()), "root", settings.knowledge_dir)
    for index, page in enumerate(fake.created):
        title = page["properties"]["title"]["title"][0]["text"]["content"]
        fake.children["root"].append(child_page(f"c{index}", title))
        fake.children[f"c{index}"] = [
            {"id": f"c{index}-{n}", "type": b["type"], "has_children": False,
             b["type"]: {"rich_text": [{"plain_text": t["text"]["content"]} for t in b[b["type"]]["rich_text"]]}}
            for n, b in enumerate(page["children"])]
    bundle = notion_knowledge(fake, settings).load()
    assert bundle.titles == LocalKnowledge(settings.knowledge_dir).load().titles
    assert "Signature : L'équipe BriefPilot" in bundle.text and "Formule de fin : Bien cordialement," in bundle.text


# ================================================================== selection

def test_adapters_are_selected_from_settings(settings):
    connected = dataclasses.replace(
        settings, airtable_token="tok", airtable_base_id="app", gmail_address="me@gmail.com",
        gmail_app_password="p", notion_token="secret", notion_page_id="root", gemini_api_key="k")
    health = Pipeline.from_settings(connected).health()
    assert health == {"status": "ok", "mode": "connected", "store": "AirtableStore", "outbox": "GmailDraftOutbox",
                      "llm": "GeminiClient", "knowledge": "NotionKnowledge", "model": "gemini-3.5-flash-lite"}
    partial = Pipeline.from_settings(dataclasses.replace(settings, airtable_token="tok", notion_token="secret"))
    assert (partial.health()["store"], partial.health()["knowledge"]) == ("LocalStore", "LocalKnowledge")
