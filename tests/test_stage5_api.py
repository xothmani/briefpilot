import dataclasses
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from briefpilot.api import create_app
from briefpilot.models import Status
from briefpilot.service import Pipeline
from briefpilot.store.base import StoreError


@pytest.fixture
def client(pipeline):
    return TestClient(create_app(pipeline=pipeline))


def post_demo(client, by_id, request_id):
    return client.post("/webhook/request", json={"request_id": request_id, "text": by_id[request_id].text})


# ----------------------------------------------------------------- webhook

def test_webhook_runs_the_flow_and_returns_the_proposal(client, by_id):
    response = post_demo(client, by_id, "demo-01")
    assert response.status_code == 200 and response.headers["X-BriefPilot-Duplicate"] == "false"
    data = response.json()
    assert data["request_id"] == "demo-01" and data["status"] == "À valider"
    assert [c["venue"]["id"] for c in data["candidates"]] == ["v01", "v02"]
    assert data["candidates"][0]["total_price"] == 14504.0 and "14 504,00 €" in data["email_body"]
    assert all(check["passed"] for check in data["checks"])


def test_webhook_generates_an_id_when_none_is_given(client, by_id):
    data = client.post("/webhook/request", json={"text": by_id["demo-06"].text}).json()
    assert data["request_id"].startswith("req-") and data["status"] == "Hors périmètre"


def test_webhook_is_idempotent(client, by_id):
    first = post_demo(client, by_id, "demo-01")
    second = client.post("/webhook/request", json={"request_id": "demo-01", "text": "autre texte"})
    assert second.status_code == 200 and second.headers["X-BriefPilot-Duplicate"] == "true"
    assert second.json() == first.json() and len(client.get("/requests").json()) == 1


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": 12}, {"request_id": "x" * 65, "text": "a"}])
def test_webhook_rejects_invalid_payloads_in_french(client, payload):
    response = client.post("/webhook/request", json=payload)
    assert response.status_code == 422 and response.json()["detail"].startswith("Requête invalide")


def test_webhook_rejects_unsafe_request_ids(client):
    response = client.post("/webhook/request", json={"request_id": "../../etc/passwd", "text": "Bonjour"})
    assert response.status_code == 400 and "Identifiant de demande invalide" in response.json()["detail"]


def test_webhook_secret_is_enforced_when_configured(pipeline, by_id):
    settings = dataclasses.replace(pipeline.settings, webhook_secret="s3cret")
    secured = Pipeline(settings, pipeline.store, pipeline.outbox, pipeline.llm, pipeline.knowledge)
    client = TestClient(create_app(pipeline=secured))
    payload = {"request_id": "demo-06", "text": by_id["demo-06"].text}
    assert client.post("/webhook/request", json=payload).status_code == 401
    wrong = client.post("/webhook/request", json=payload, headers={"X-Webhook-Secret": "nope"})
    assert wrong.status_code == 401 and "Secret du webhook" in wrong.json()["detail"]
    assert client.get("/requests").json() == []
    assert client.post("/webhook/request", json=payload, headers={"X-Webhook-Secret": "s3cret"}).status_code == 200


# -------------------------------------------------------- requests endpoints

def test_list_and_get_requests(client, by_id):
    assert client.get("/requests").json() == []
    post_demo(client, by_id, "demo-01")
    post_demo(client, by_id, "demo-05")
    listed = client.get("/requests").json()
    assert [p["request_id"] for p in listed] == ["demo-05", "demo-01"]
    detail = client.get("/requests/demo-01").json()
    assert detail["status"] == "À valider" and detail["brief"]["group_size"] == 35
    assert [e["step"] for e in detail["logs"]] == ["extract", "route", "match", "rank", "price", "draft", "verify", "save"]
    assert "claire.dubois" not in str(detail["logs"])


def test_get_unknown_request_is_a_french_404(client):
    response = client.get("/requests/unknown")
    assert response.status_code == 404 and response.json() == {"detail": "Demande introuvable."}


def test_approve_endpoint_creates_an_eml_draft(client, by_id, pipeline):
    post_demo(client, by_id, "demo-01")
    response = client.post("/requests/demo-01/approve")
    assert response.status_code == 200 and response.json()["status"] == "Approuvée"
    assert Path(response.json()["outbox_ref"]).exists()
    assert [p.name for p in pipeline.settings.outbox_path.glob("*.eml")] == ["demo-01.eml"]
    again = client.post("/requests/demo-01/approve")
    assert again.status_code == 409 and "Approuvée" in again.json()["detail"]


def test_approve_endpoint_accepts_edits(client, by_id):
    body = post_demo(client, by_id, "demo-05").json()["email_body"]
    response = client.post("/requests/demo-05/approve", json={
        "subject": "Précisions sur votre séminaire", "body": body + "\n\nPS : à très vite."})
    assert response.status_code == 200
    data = response.json()
    assert data["email_subject"] == "Précisions sur votre séminaire" and data["email_body"].endswith("PS : à très vite.")


def test_approve_endpoint_blocks_wrong_amounts(client, by_id, pipeline):
    body = post_demo(client, by_id, "demo-01").json()["email_body"]
    response = client.post("/requests/demo-01/approve", json={"body": body.replace("14 504,00 €", "5 000,00 €")})
    assert response.status_code == 422
    data = response.json()
    assert "5 000,00 €" in data["detail"] and any(c["name"] == "amounts" and not c["passed"] for c in data["checks"])
    assert client.get("/requests/demo-01").json()["status"] == "À valider"
    assert not pipeline.settings.outbox_path.exists()


def test_approve_and_reject_unknown_or_unapprovable(client, by_id):
    assert client.post("/requests/unknown/approve").status_code == 404
    assert client.post("/requests/unknown/reject").status_code == 404
    post_demo(client, by_id, "demo-08")
    assert client.post("/requests/demo-08/approve").status_code == 409


def test_reject_endpoint(client, by_id, pipeline):
    post_demo(client, by_id, "demo-01")
    response = client.post("/requests/demo-01/reject", json={"reason": "Doublon"})
    assert response.status_code == 200
    assert response.json()["status"] == "Rejetée" and response.json()["reject_reason"] == "Doublon"
    assert not pipeline.settings.outbox_path.exists()
    assert client.post("/requests/demo-01/reject").status_code == 409
    post_demo(client, by_id, "demo-08")
    assert client.post("/requests/demo-08/reject").json()["status"] == "Rejetée"


# --------------------------------------------------------- health and metrics

def test_health_reports_active_implementations(client):
    assert client.get("/health").json() == {
        "status": "ok", "mode": "demo", "store": "LocalStore", "outbox": "FileOutbox", "llm": "FakeLLM",
        "knowledge": "LocalKnowledge", "model": None}


def test_metrics_endpoint(client, by_id):
    for request_id in ["demo-01", "demo-02", "demo-06"]:
        post_demo(client, by_id, request_id)
    client.post("/requests/demo-02/approve")
    metrics = client.get("/metrics").json()
    assert metrics["total"] == 3 and set(metrics["by_status"]) == {s.value for s in Status}
    assert metrics["by_status"]["À valider"] == 1 and metrics["by_status"]["Approuvée"] == 1
    assert metrics["by_status"]["Hors périmètre"] == 1 and metrics["average_duration_ms"] >= 0
    assert metrics["tokens_in"] == 0 and metrics["tokens_out"] == 0


# ------------------------------------------------------------------------ UI

def test_page_renders_empty_state_in_french(client):
    response = client.get("/")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/html")
    html = response.text
    assert '<html lang="fr">' in html and "Bienvenue sur BriefPilot" in html
    assert "Données fictives de démonstration" in html and "Analyser la demande" in html
    assert html.count("<option value=") == 16                     # placeholder + the 15 demo requests
    assert "FakeLLM" in html and "LocalStore" in html and "LocalKnowledge" in html


def test_page_shows_a_processed_request(client, by_id):
    post_demo(client, by_id, "demo-12")
    html = client.get("/?id=demo-12").text
    for expected in ["Maritima", "À valider", "Demande d'origine", "Brief extrait", "Lieux proposés",
                     "la recherche a été élargie", "Brouillon", "Vérifications", "Chronologie", "Approuver",
                     "Rejeter", "Budget par personne", "manquant", "Calcul des prix"]:
        assert expected in html, expected
    assert html.count('class="candidate"') == 3 and "✗" not in html


def test_page_defaults_to_latest_request_and_reports_unknown_ids(client, by_id):
    post_demo(client, by_id, "demo-06")
    assert "Hors périmètre" in client.get("/").text and "Refus poli" in client.get("/").text
    missing = client.get("/?id=nope")
    assert missing.status_code == 200 and "Demande introuvable." in missing.text


def test_page_hides_actions_when_they_do_not_apply(client, by_id):
    post_demo(client, by_id, "demo-08")
    manual = client.get("/?id=demo-08").text
    assert ">Approuver<" not in manual and ">Rejeter<" in manual and "Aucun lieu du catalogue" in manual
    post_demo(client, by_id, "demo-01")
    client.post("/requests/demo-01/approve")
    approved = client.get("/?id=demo-01").text
    assert ">Approuver<" not in approved and ">Rejeter<" not in approved and "Aucun e-mail n'a été envoyé" in approved


def test_ui_new_request_form(client, by_id):
    response = client.post("/ui/request", data={"text": by_id["demo-01"].text.replace("\n", "\r\n")},
                           follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"].startswith("/?id=req-")
    page = client.get(response.headers["location"])
    assert "Demande traitée." in page.text and "Novatech" in page.text
    assert "\r" not in client.get("/requests").json()[0]["request_text"]
    empty = client.post("/ui/request", data={"text": "  "}, follow_redirects=True)
    assert "Le texte de la demande est vide." in empty.text


def test_ui_approve_and_reject_forms(client, by_id, pipeline):
    proposal = post_demo(client, by_id, "demo-01").json()
    form = {"subject": proposal["email_subject"], "body": proposal["email_body"].replace("\n", "\r\n")}
    bad = client.post("/ui/requests/demo-01/approve", data={**form, "body": form["body"] + "\r\nRemise de 20 %."},
                      follow_redirects=True)
    assert "Le brouillon ne passe pas les vérifications" in bad.text and "Mention interdite" in bad.text
    assert not pipeline.settings.outbox_path.exists()
    good = client.post("/ui/requests/demo-01/approve", data=form, follow_redirects=True)
    assert "Brouillon créé." in good.text and "Approuvée" in good.text
    assert (pipeline.settings.outbox_path / "demo-01.eml").exists()
    assert pipeline.get("demo-01").email_body == proposal["email_body"]

    post_demo(client, by_id, "demo-02")
    rejected = client.post("/ui/requests/demo-02/reject", data={"reason": "Hors budget"}, follow_redirects=True)
    assert "Demande rejetée." in rejected.text and "Hors budget" in rejected.text
    twice = client.post("/ui/requests/demo-02/reject", data={}, follow_redirects=True)
    assert "ne peut plus être rejetée" in twice.text


def test_static_stylesheet_is_served(client):
    response = client.get("/static/style.css")
    assert response.status_code == 200 and "--accent" in response.text


# ---------------------------------------------------------- failing adapters

class BrokenStore:
    name = "BrokenStore"

    def __getattr__(self, _):
        def fail(*args, **kwargs):
            raise StoreError("Connexion au service distant impossible.")
        return fail


def test_failing_store_gives_clear_messages_never_a_stack_trace(pipeline, by_id):
    broken = Pipeline(pipeline.settings, BrokenStore(), pipeline.outbox, pipeline.llm, pipeline.knowledge)
    client = TestClient(create_app(pipeline=broken), raise_server_exceptions=False)
    for response in [client.get("/requests"), client.get("/requests/demo-01"), client.get("/metrics"),
                     client.post("/webhook/request", json={"text": by_id["demo-01"].text})]:
        assert response.status_code == 502
        assert response.json()["detail"] == "Stockage indisponible (BrokenStore). Connexion au service distant impossible."
    page = client.get("/")
    assert page.status_code == 200 and "Stockage indisponible (BrokenStore)" in page.text
    assert "Traceback" not in page.text
    form = client.post("/ui/request", data={"text": "Bonjour"}, follow_redirects=True)
    assert "Stockage indisponible" in form.text and "Traceback" not in form.text


def test_unexpected_errors_are_hidden_behind_a_french_message(pipeline):
    class Exploding(Pipeline):
        def metrics(self):
            raise RuntimeError("secret internal detail")

    exploding = Exploding(pipeline.settings, pipeline.store, pipeline.outbox, pipeline.llm, pipeline.knowledge)
    client = TestClient(create_app(pipeline=exploding), raise_server_exceptions=False)
    response = client.get("/metrics")
    assert response.status_code == 500 and response.json()["detail"].startswith("Erreur interne du serveur")
    assert "secret internal detail" not in response.text


def test_timeline_shows_the_status_code_and_message_from_google_never_the_key(pipeline, by_id):
    from briefpilot.llm.gemini import GeminiClient

    class GoogleError(Exception):
        code, status = 404, "NOT_FOUND"
        message = "This model models/old-model is no longer available. key=SECRET-KEY"

    class FailingGenai:
        def __init__(self):
            self.models = self

        def generate_content(self, **kwargs):
            raise GoogleError()

    llm = GeminiClient(api_key="SECRET-KEY", model="old-model", client=FailingGenai(), sleep=lambda _: None)
    failing = Pipeline(pipeline.settings, pipeline.store, pipeline.outbox, llm, pipeline.knowledge)
    client = TestClient(create_app(pipeline=failing))
    response = client.post("/webhook/request", json={"request_id": "google-404", "text": by_id["demo-01"].text})
    assert response.json()["status"] == Status.ERROR.value

    events = client.get("/requests/google-404").json()["logs"]
    assert "HTTP 404 NOT_FOUND: This model models/old-model is no longer available." in events[0]["error"]
    page = client.get("/?id=google-404").text
    assert "HTTP 404 NOT_FOUND" in page and "no longer available" in page
    assert "SECRET-KEY" not in page and "SECRET-KEY" not in str(events) and "GoogleError" not in page
