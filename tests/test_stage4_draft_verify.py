from datetime import date

import pytest

from briefpilot.drafting import (
    all_passed, build_context, build_values, fill, find_amounts, format_date_fr, format_eur, missing_labels,
    region_note, sanitize, verify,
)
from briefpilot.llm.fake import FakeLLM
from briefpilot.models import Candidate, DraftKind, SeminarBrief, Venue

REQUEST = "Bonjour, merci d'écrire à claire.dubois@novatech.example. Claire Dubois"


def venue(vid, name, price=100):
    return Venue(id=vid, name=name, region="Bretagne", nearest_city="Rennes", capacity_min=10, capacity_max=60,
                 bedrooms=20, price_per_person_per_night_eur=price, meeting_rooms=1)


def brief(**overrides):
    base = dict(company="Novatech", contact_name="Claire Dubois", contact_email="claire.dubois@novatech.example",
                group_size=35, start_date=date(2027, 3, 16), end_date=date(2027, 3, 18), nights=2,
                region_preference="Normandie")
    base.update(overrides)
    return SeminarBrief(**base)


CANDIDATES = [
    Candidate(venue=venue("a", "Manoir A"), total_price=14504.0, price_per_person=414.4, reason="Idéal pour le yoga."),
    Candidate(venue=venue("b", "Château B"), total_price=7840.0, price_per_person=224.0, reason=""),
]


def proposal_draft(relaxed=False, candidates=CANDIDATES, the_brief=None):
    the_brief = the_brief or brief()
    values = build_values(DraftKind.PROPOSAL, the_brief, candidates, relaxed)
    context = build_context(DraftKind.PROPOSAL, the_brief, candidates, relaxed, values)
    data = FakeLLM().draft(context, "").data
    return fill(data["subject"], values), fill(data["body"], values)


def run_verify(subject, body, recipient="claire.dubois@novatech.example", kind=DraftKind.PROPOSAL, relaxed=False,
               candidates=CANDIDATES):
    return verify(kind, subject, body, recipient, REQUEST, brief(), candidates, relaxed)


def failed(checks):
    return [c.name for c in checks if not c.passed]


# ----------------------------------------------------------------- formatting

@pytest.mark.parametrize("value,text", [
    (14504.0, "14 504,00 €"), (414.4, "414,40 €"), (0.05, "0,05 €"), (1234567.89, "1 234 567,89 €"), (999, "999,00 €"),
])
def test_format_eur(value, text):
    assert format_eur(value) == text


def test_format_date_fr():
    assert format_date_fr(date(2027, 3, 16)) == "16 mars 2027"
    assert format_date_fr(date(2027, 8, 1)) == "1er août 2027"


def test_sanitize_removes_long_dashes_and_blank_runs():
    assert sanitize("Un lieu — calme – et beau.\n\n\n\nFin. ") == "Un lieu, calme, et beau.\n\nFin."


# ------------------------------------------------------- placeholder filling

def test_values_come_from_code():
    values = build_values(DraftKind.PROPOSAL, brief(), CANDIDATES, False)
    assert values["greeting"] == "Bonjour Claire Dubois,"
    assert values["venue_1_total"] == "14 504,00 €" and values["venue_2_price_per_person"] == "224,00 €"
    assert values["start_date"] == "16 mars 2027" and values["nights_label"] == "2 nuits"
    assert values["venue_2_reason"] == "Ce lieu correspond aux critères de votre demande."
    assert "region_note" not in values and "venue_3_name" not in values


def test_values_adapt_to_missing_names_and_single_night():
    values = build_values(DraftKind.PROPOSAL, brief(contact_name=None, company=None, nights=1), CANDIDATES, True)
    assert values["greeting"] == "Bonjour," and "company" not in values and "contact_name" not in values
    assert values["nights_label"] == "1 nuit" and values["region_note"] == region_note("Normandie")


def test_fill_replaces_known_placeholders_only():
    assert fill("A {venue_1_name} B {unknown_thing}", {"venue_1_name": "Manoir A"}) == "A Manoir A B {unknown_thing}"


def test_filled_proposal_contains_every_number_and_name():
    subject, body = proposal_draft()
    assert subject == "Votre séminaire du 16 mars 2027 au 18 mars 2027 : notre proposition"
    for expected in ["Bonjour Claire Dubois,", "Novatech", "35 personnes", "Manoir A", "14 504,00 €", "414,40 €",
                     "Château B", "7 840,00 €", "224,00 €", "Idéal pour le yoga.", "L'équipe BriefPilot"]:
        assert expected in body
    assert "{" not in body and "—" not in body


def test_context_sent_to_the_llm_contains_no_amount_or_contact():
    values = build_values(DraftKind.PROPOSAL, brief(), CANDIDATES, False)
    context = str(build_context(DraftKind.PROPOSAL, brief(), CANDIDATES, False, values))
    assert "14504" not in context and "14 504" not in context and "414" not in context
    assert "claire.dubois" not in context and "Novatech" not in context


def test_clarification_asks_only_for_missing_fields():
    partial = brief(group_size=None, start_date=None, end_date=None, nights=None)
    assert missing_labels(partial) == ["le nombre de participants", "les dates de votre séjour (arrivée et départ)"]
    assert missing_labels(brief(end_date=None, nights=None)) == ["la date de fin de votre séjour ou le nombre de nuits"]
    only_size = brief(group_size=None)
    values = build_values(DraftKind.CLARIFICATION, only_size, [], False)
    context = build_context(DraftKind.CLARIFICATION, only_size, [], False, values)
    body = fill(FakeLLM().draft(context, "").data["body"], values)
    assert "- le nombre de participants" in body and "dates" not in body and "€" not in body
    assert all_passed(verify(DraftKind.CLARIFICATION, "Objet", body, only_size.contact_email, REQUEST, only_size, [], False))


def test_decline_draft_passes_verify():
    out = brief(in_scope=False)
    values = build_values(DraftKind.DECLINE, out, [], False)
    data = FakeLLM().draft(build_context(DraftKind.DECLINE, out, [], False, values), "").data
    body = fill(data["body"], values)
    assert "séminaires d'entreprise" in body
    assert all_passed(verify(DraftKind.DECLINE, data["subject"], body, out.contact_email, REQUEST, out, [], False))


def test_fake_llm_takes_closing_and_signature_from_knowledge():
    knowledge = "## Ton\n- Vouvoiement\nFormule de fin : Très cordialement,\nSignature : Camille, pour BriefPilot"
    values = build_values(DraftKind.DECLINE, brief(), [], False)
    body = FakeLLM().draft(build_context(DraftKind.DECLINE, brief(), [], False, values), knowledge).data["body"]
    assert body.endswith("Très cordialement,\nCamille, pour BriefPilot")


# ------------------------------------------------------------ amount parsing

@pytest.mark.parametrize("text,cents", [
    ("14 504,00 € au total", [1450400]),
    ("soit 414,40 € par personne", [41440]),
    ("le 18 mars 2027, 7 840,00 €", [784000]),
    ("pour 2027 4 032,00 €", [403200]),
    ("1.500 € ou 12.50 € ou 300 euros ou 80 EUR", [150000, 1250, 30000, 8000]),
    ("4.032,00 €", [403200]),
    ("1 234,5 €", [123450]),
    ("€ 250 et EUR 1 000,50", [25000, 100050]),
    ("35 personnes, 2 nuits, 30 % d'acompte", []),
])
def test_find_amounts(text, cents):
    assert find_amounts(text) == cents


# ------------------------------------------------------------ verify failures

def test_verify_passes_on_a_clean_draft():
    checks = run_verify(*proposal_draft())
    assert all_passed(checks)
    assert [c.name for c in checks] == ["not_empty", "no_placeholder", "amounts", "recipient", "no_discount", "language",
                                       "candidates"]


def test_verify_fails_on_leftover_placeholder():
    subject, body = proposal_draft()
    checks = run_verify(subject, body + "\n{venue_3_name}")
    assert failed(checks) == ["no_placeholder"]
    assert "{venue_3_name}" in next(c.detail for c in checks if c.name == "no_placeholder")
    assert failed(run_verify("Offre pour {company}", body)) == ["no_placeholder"]


@pytest.mark.parametrize("extra", [
    "Tarif exceptionnel : 1 450,40 € au total.",
    "Soit seulement 41 € par personne.",
    "Total : 14 504,01 €.",
    "Comptez 500 euros de plus pour le transport.",
])
def test_verify_fails_on_an_amount_not_computed_by_code(extra):
    subject, body = proposal_draft()
    assert failed(run_verify(subject, body + "\n" + extra)) == ["amounts"]


def test_verify_fails_on_changed_price():
    subject, body = proposal_draft()
    assert "amounts" in failed(run_verify(subject, body.replace("14 504,00 €", "1 450,40 €")))


def test_verify_fails_on_any_amount_in_a_clarification():
    checks = run_verify("Objet", "Bonjour,\nVotre budget de 500 € est noté.", kind=DraftKind.CLARIFICATION)
    assert failed(checks) == ["amounts"]


@pytest.mark.parametrize("recipient", [None, "", "attacker@evil.example", "claire.dubois@novatech.example.evil.com"])
def test_verify_fails_on_wrong_recipient(recipient):
    assert failed(run_verify(*proposal_draft(), recipient=recipient)) == ["recipient"]


def test_verify_recipient_is_case_insensitive():
    assert all_passed(run_verify(*proposal_draft(), recipient="Claire.Dubois@Novatech.example"))


@pytest.mark.parametrize("sentence", [
    "Nous vous accordons une remise de 90 %.", "Une réduction est possible.", "90% discount applied.",
    "Le petit-déjeuner est offert.", "Offre promotionnelle en cours.",
])
def test_verify_fails_on_discount_wording(sentence):
    subject, body = proposal_draft()
    assert failed(run_verify(subject, body + "\n" + sentence)) == ["no_discount"]


def test_verify_fails_when_a_candidate_is_missing():
    subject, body = proposal_draft(candidates=CANDIDATES[:1])
    checks = run_verify(subject, body)
    assert failed(checks) == ["candidates"]
    assert "Château B" in next(c.detail for c in checks if c.name == "candidates")


def test_verify_fails_when_region_relaxation_is_not_mentioned():
    assert failed(run_verify(*proposal_draft(relaxed=False), relaxed=True)) == ["region_note"]
    subject, body = proposal_draft(relaxed=True)
    assert "élargi notre recherche" in body and all_passed(run_verify(subject, body, relaxed=True))


def test_verify_fails_on_empty_draft():
    assert "not_empty" in failed(run_verify("", ""))
    assert "not_empty" in failed(run_verify("Objet", "   "))
