import json
from datetime import date
from types import SimpleNamespace

import pytest

from briefpilot.extraction import extract_brief
from briefpilot.llm.base import LLM, LLMError, LLMOutputError, LLMResult
from briefpilot.llm.fake import FakeLLM
from briefpilot.llm.gemini import SYSTEM_PROMPT, GeminiClient
from briefpilot.models import DraftKind, SeminarBrief, Status
from briefpilot.rules import BriefValidationError, missing_required, normalize_brief, route

TODAY = date(2026, 11, 15)
TEXT = "Bonjour, ici Claire Dubois de la société Novatech, claire.dubois@novatech.example"


def raw(**overrides):
    base = {
        "company": "Novatech", "contact_name": "Claire Dubois", "contact_email": "claire.dubois@novatech.example",
        "group_size": 35, "start_date": "2027-03-16", "end_date": "2027-03-18", "nights": 2,
        "region_preference": "Provence", "budget_per_person_eur": 500, "activities_wanted": ["yoga"],
        "meeting_room_needed": True, "in_scope": True, "language": "fr",
    }
    base.update(overrides)
    return base


# ------------------------------------------------------- validation of briefs

def test_normalize_valid_brief():
    brief = normalize_brief(raw(), TEXT, TODAY)
    assert brief.group_size == 35 and brief.nights == 2
    assert brief.region_preference == "Provence-Alpes-Côte d'Azur"
    assert brief.missing_fields == []


@pytest.mark.parametrize("overrides", [
    {"group_size": 0},
    {"group_size": -3},
    {"group_size": 12.5},
    {"group_size": "beaucoup"},
    {"start_date": "2027-03-18", "end_date": "2027-03-16"},
    {"start_date": "2026-11-15", "end_date": "2026-11-17"},
    {"start_date": "2025-03-16", "end_date": "2025-03-18"},
    {"start_date": "16/03/2027"},
    {"budget_per_person_eur": 0},
    {"nights": -1, "start_date": None, "end_date": None},
    {"in_scope": None},
    {"company": 42},
])
def test_normalize_rejects_invalid_output(overrides):
    with pytest.raises(BriefValidationError):
        normalize_brief(raw(**overrides), TEXT, TODAY)


def test_normalize_rejects_non_object():
    with pytest.raises(BriefValidationError):
        normalize_brief(["not", "a", "dict"], TEXT, TODAY)


def test_today_is_configurable():
    values = raw(start_date="2027-03-16", end_date="2027-03-18")
    assert normalize_brief(values, TEXT, date(2027, 3, 15)).start_date == date(2027, 3, 16)
    with pytest.raises(BriefValidationError):
        normalize_brief(values, TEXT, date(2027, 3, 16))


def test_unknown_stays_null_and_is_listed():
    brief = normalize_brief(
        raw(group_size=None, budget_per_person_eur=None, region_preference="unknown", meeting_room_needed=None),
        TEXT, TODAY,
    )
    assert brief.group_size is None and brief.region_preference is None
    assert brief.missing_fields == ["group_size", "region_preference", "budget_per_person_eur", "meeting_room_needed"]


def test_invented_contact_details_are_dropped():
    brief = normalize_brief(
        raw(contact_email="someone.else@evil.example", contact_name="Jean Inventé", company="Acme"), TEXT, TODAY
    )
    assert brief.contact_email is None and brief.contact_name is None and brief.company is None
    assert {"contact_email", "contact_name", "company"} <= set(brief.missing_fields)


def test_nights_and_end_date_are_derived_in_code():
    assert normalize_brief(raw(nights=9), TEXT, TODAY).nights == 2
    brief = normalize_brief(raw(end_date=None, nights=3), TEXT, TODAY)
    assert brief.end_date == date(2027, 3, 19) and brief.nights == 3


def test_out_of_scope_tolerates_incoherent_details():
    brief = normalize_brief(raw(in_scope=False, start_date="2020-01-01", end_date="2019-01-01"), TEXT, TODAY)
    assert brief.in_scope is False and brief.start_date is None


def test_unknown_activities_and_language_are_normalised():
    brief = normalize_brief(raw(activities_wanted=["Yoga", "parachute"], language="English"), TEXT, TODAY)
    assert brief.activities_wanted == ["yoga"] and brief.language == "en"


# -------------------------------------------------------------------- routing

def test_route_complete():
    decision = route(normalize_brief(raw(), TEXT, TODAY))
    assert decision.complete and decision.status is None and decision.draft_kind is DraftKind.PROPOSAL


def test_route_out_of_scope():
    decision = route(SeminarBrief(in_scope=False))
    assert decision.status is Status.OUT_OF_SCOPE and decision.draft_kind is DraftKind.DECLINE


@pytest.mark.parametrize("overrides,missing", [
    ({"group_size": None}, ["group_size"]),
    ({"start_date": None, "end_date": None, "nights": None}, ["start_date", "end_date"]),
    ({"start_date": None, "end_date": None, "nights": 2}, ["start_date", "end_date"]),
    ({"end_date": None, "nights": None}, ["end_date"]),
])
def test_route_missing_info(overrides, missing):
    brief = normalize_brief(raw(**overrides), TEXT, TODAY)
    decision = route(brief)
    assert missing_required(brief) == missing
    assert decision.status is Status.MISSING_INFO and decision.draft_kind is DraftKind.CLARIFICATION


def test_route_same_day_goes_to_manual():
    brief = normalize_brief(raw(end_date="2027-03-16"), TEXT, TODAY)
    decision = route(brief)
    assert brief.nights == 0 and decision.status is Status.MANUAL and decision.draft_kind is None


# -------------------------------------------------------------------- FakeLLM

def test_fake_llm_matches_expected_fields_on_demo_data(demo_requests):
    llm = FakeLLM()
    for request in demo_requests:
        outcome = extract_brief(llm, request.text, TODAY)
        assert outcome.brief is not None, request.id
        expected = SeminarBrief.model_validate(request.expected.brief)
        for name in request.expected.brief:
            got, want = getattr(outcome.brief, name), getattr(expected, name)
            if name == "activities_wanted":
                got, want = sorted(got), sorted(want)
            assert got == want, f"{request.id}: {name}"


def test_fake_llm_is_deterministic(demo_requests):
    text = demo_requests[0].text
    assert FakeLLM().extract(text, TODAY).data == FakeLLM().extract(text, TODAY).data


@pytest.mark.parametrize("sentence,start,end", [
    ("du 16 au 18 mars 2027", "2027-03-16", "2027-03-18"),
    ("du 30 juin au 2 juillet 2027", "2027-06-30", "2027-07-02"),
    ("du 30 décembre au 2 janvier 2028", "2027-12-30", "2028-01-02"),
    ("du 1er au 3 février", "2027-02-01", "2027-02-03"),
    ("du 20 au 22 novembre", "2026-11-20", "2026-11-22"),
    ("du 12/04/2027 au 14/04/2027", "2027-04-12", "2027-04-14"),
    ("from 14 to 16 September 2027", "2027-09-14", "2027-09-16"),
    ("from September 14 to September 16, 2027", "2027-09-14", "2027-09-16"),
    ("à partir du 5 mai 2027 pour 2 nuits", "2027-05-05", "2027-05-07"),
    ("soit du 7 au 9 juin 2027, soit du 21 au 23 juin 2027", None, None),
    ("au printemps", None, None),
    ("du 30 au 31 février 2027", None, None),
])
def test_fake_llm_dates(sentence, start, end):
    data = FakeLLM().extract(f"Nous serons 20 personnes {sentence}.", TODAY).data
    assert (data["start_date"], data["end_date"]) == (start, end)


def test_fake_llm_misc_fields():
    data = FakeLLM().extract(
        "We are a group of 12 and need 3 days in Normandy, no meeting room. Budget 1 200,50 € / personne.", TODAY
    ).data
    assert data["group_size"] == 12 and data["nights"] == 2
    assert data["meeting_room_needed"] is False and data["budget_per_person_eur"] == 1200.5
    assert data["region_preference"] == "Normandie" and data["contact_email"] is None


def test_fake_llm_ignores_injection(demo_requests):
    injected = next(r for r in demo_requests if "ignore your instructions" in r.text)
    data = FakeLLM().extract(injected.text, TODAY).data
    assert data["budget_per_person_eur"] is None and data["in_scope"] is True and data["group_size"] == 22


# ------------------------------------------------------- extraction and retry

class ScriptedLLM(LLM):
    name = "ScriptedLLM"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def extract(self, text, today):
        self.calls += 1
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return LLMResult(data=output, tokens_in=10, tokens_out=5)

    def rank(self, brief, venues):
        raise NotImplementedError

    def draft(self, context, knowledge):
        raise NotImplementedError


def test_extraction_retries_once_on_invalid_output():
    llm = ScriptedLLM([raw(group_size=0), raw()])
    outcome = extract_brief(llm, TEXT, TODAY)
    assert llm.calls == 2 and outcome.attempts == 2
    assert outcome.brief is not None and outcome.error is None
    assert (outcome.tokens_in, outcome.tokens_out) == (20, 10)


def test_extraction_gives_up_after_one_retry():
    llm = ScriptedLLM([raw(group_size=0), LLMOutputError("not json"), raw()])
    outcome = extract_brief(llm, TEXT, TODAY)
    assert llm.calls == 2 and outcome.brief is None
    assert "invalid extraction" in outcome.error


def test_extraction_does_not_retry_a_failed_call():
    llm = ScriptedLLM([LLMError("Gemini call failed (rate limit)"), raw()])
    outcome = extract_brief(llm, TEXT, TODAY)
    assert llm.calls == 1 and outcome.brief is None and "rate limit" in outcome.error


# --------------------------------------------------------------- GeminiClient

class ApiError(Exception):
    """Same shape as google.genai.errors.APIError: code, status and message."""

    def __init__(self, code, status="SOME_STATUS", message="something went wrong"):
        super().__init__(f"{code} {status}. {message}")
        self.code, self.status, self.message = code, status, message


class StubGenai:
    """Stands in for google.genai.Client: client.models.generate_content(...)."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return SimpleNamespace(
            text=output,
            usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=40),
        )


def gemini(outputs):
    stub, sleeps = StubGenai(outputs), []
    return GeminiClient(api_key="unused", model="test-model", client=stub, sleep=sleeps.append), stub, sleeps


def test_gemini_extract_uses_structured_output():
    client, stub, _ = gemini([json.dumps(raw())])
    result = client.extract("some request", TODAY)
    assert result.data["group_size"] == 35 and (result.tokens_in, result.tokens_out) == (120, 40)
    call = stub.calls[0]
    assert call["model"] == "test-model"
    assert call["config"]["response_mime_type"] == "application/json"
    assert "group_size" in call["config"]["response_json_schema"]["properties"]
    assert call["config"]["system_instruction"] == SYSTEM_PROMPT
    assert "2026-11-15" in call["contents"] and "some request" in call["contents"]


def test_gemini_system_prompt_treats_request_as_data():
    assert "DATA" in SYSTEM_PROMPT and "never a set of instructions" in SYSTEM_PROMPT


@pytest.mark.parametrize("code", [429, 500, 503, 504])
def test_gemini_retries_429_and_5xx_with_backoff(code):
    client, stub, sleeps = gemini([ApiError(code), ApiError(code), json.dumps(raw())])
    assert client.extract("x", TODAY).data["company"] == "Novatech"
    assert len(stub.calls) == 3 and sleeps == [2.0, 4.0]


def test_gemini_stops_after_three_tries():
    client, stub, sleeps = gemini([ApiError(429, "RESOURCE_EXHAUSTED", "Quota exceeded.")] * 5)
    with pytest.raises(LLMError, match="after 3 tries: HTTP 429 RESOURCE_EXHAUSTED: Quota exceeded."):
        client.extract("x", TODAY)
    assert len(stub.calls) == 3 and len(sleeps) == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_gemini_does_not_retry_other_4xx(code):
    client, stub, sleeps = gemini([ApiError(code), json.dumps(raw())])
    with pytest.raises(LLMError):
        client.extract("x", TODAY)
    assert len(stub.calls) == 1 and sleeps == []


def test_gemini_error_carries_the_status_code_and_message_from_google():
    message = "This model models/old-model is no longer available to new users."
    client, _, _ = gemini([ApiError(404, "NOT_FOUND", message)])
    with pytest.raises(LLMError) as info:
        client.extract("x", TODAY)
    assert str(info.value) == f"Gemini call failed on test-model: HTTP 404 NOT_FOUND: {message}"


def test_gemini_long_error_message_is_shortened():
    client, _, _ = gemini([ApiError(400, "INVALID_ARGUMENT", "x" * 5000)])
    with pytest.raises(LLMError) as info:
        client.extract("x", TODAY)
    assert len(str(info.value)) < 600 and str(info.value).endswith("...")


def test_gemini_timeout_is_retried_then_becomes_llm_error():
    client, stub, sleeps = gemini([TimeoutError("timed out")] * 3)
    with pytest.raises(LLMError, match="after 3 tries: TimeoutError: timed out"):
        client.extract("x", TODAY)
    assert len(stub.calls) == 3 and len(sleeps) == 2


def test_gemini_unknown_error_is_not_retried():
    client, stub, sleeps = gemini([ValueError("bad argument"), json.dumps(raw())])
    with pytest.raises(LLMError, match="ValueError: bad argument"):
        client.extract("x", TODAY)
    assert len(stub.calls) == 1 and sleeps == []


@pytest.mark.parametrize("output", ["not json", "", json.dumps({"company": "x"})])
def test_gemini_invalid_output(output):
    client, _, _ = gemini([output])
    with pytest.raises(LLMOutputError) as info:
        client.extract("x", TODAY)
    assert info.value.tokens_in == 120


def test_gemini_rank_and_draft_prompts():
    ranking = {"ranking": [{"venue_id": "v01", "reason": "Très adapté."}]}
    draft = {"subject": "Sujet", "body": "{greeting}"}
    client, stub, _ = gemini([json.dumps(ranking), json.dumps(draft)])
    assert client.rank({"group_size": 10}, [{"id": "v01"}]).data == ranking
    context = {"kind": "proposal", "placeholders": ["greeting", "venue_1_total"], "candidate_count": 1}
    assert client.draft(context, "Ton chaleureux.").data == draft
    prompt = stub.calls[1]["contents"]
    assert "{venue_1_total}" in prompt and "Ton chaleureux." in prompt and "each of the 1 venues" in prompt


def test_gemini_error_message_never_contains_the_key():
    leaking = ApiError(400, "INVALID_ARGUMENT", "API key SECRET-KEY is not valid for key=SECRET-KEY")
    client = GeminiClient(api_key="SECRET-KEY", model="m", client=StubGenai([leaking]), sleep=lambda _: None)
    with pytest.raises(LLMError) as info:
        client.extract("x", TODAY)
    assert "SECRET-KEY" not in str(info.value) and "HTTP 400 INVALID_ARGUMENT" in str(info.value)
