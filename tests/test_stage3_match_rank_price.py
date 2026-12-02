from datetime import date

import pytest

from briefpilot.llm.base import LLM, LLMError, LLMResult
from briefpilot.llm.fake import FakeLLM
from briefpilot.models import DateRange, SeminarBrief, Venue
from briefpilot.ranking import rank_venues, venue_summary
from briefpilot.rules import (
    apply_ranking, build_candidates, compute_price, fits_capacity, has_meeting_room, in_region,
    is_available, match_venues, price_ascending, within_budget,
)


def venue(vid="a", **overrides) -> Venue:
    base = dict(id=vid, name=f"Lieu {vid}", region="Bretagne", nearest_city="Rennes", capacity_min=10,
                capacity_max=40, bedrooms=20, price_per_person_per_night_eur=100, meeting_rooms=1,
                activities=["yoga"], unavailable=[])
    base.update(overrides)
    return Venue(**base)


def brief(**overrides) -> SeminarBrief:
    base = dict(group_size=20, start_date=date(2027, 3, 16), end_date=date(2027, 3, 18), nights=2,
                region_preference=None, budget_per_person_eur=None, meeting_room_needed=None)
    base.update(overrides)
    return SeminarBrief(**base)


# -------------------------------------------------------------------- filters

@pytest.mark.parametrize("size,ok", [(9, False), (10, True), (25, True), (40, True), (41, False)])
def test_capacity_filter(size, ok):
    assert fits_capacity(venue(), size) is ok


@pytest.mark.parametrize("start,end,ok", [
    (date(2027, 3, 1), date(2027, 3, 9), True),
    (date(2027, 3, 8), date(2027, 3, 10), False),   # ends on the first blocked day
    (date(2027, 3, 12), date(2027, 3, 13), False),  # inside
    (date(2027, 3, 15), date(2027, 3, 18), False),  # starts on the last blocked day
    (date(2027, 3, 1), date(2027, 3, 31), False),   # surrounds
    (date(2027, 3, 16), date(2027, 3, 18), True),
])
def test_availability_filter(start, end, ok):
    blocked = venue(unavailable=[DateRange(start=date(2027, 3, 10), end=date(2027, 3, 15))])
    assert is_available(blocked, start, end) is ok


def test_region_filter():
    assert in_region(venue(), None) and in_region(venue(), "Bretagne")
    assert not in_region(venue(), "Normandie")


def test_meeting_room_filter():
    without = venue(meeting_rooms=0)
    assert has_meeting_room(without, None) and has_meeting_room(without, False)
    assert not has_meeting_room(without, True) and has_meeting_room(venue(), True)


@pytest.mark.parametrize("price,budget,ok", [
    (500, None, True), (400, 400, True), (440, 400, True), (440.01, 400, False), (330.0, 300, True),
])
def test_budget_filter_allows_ten_percent(price, budget, ok):
    assert within_budget(price, budget) is ok


# -------------------------------------------------------------------- pricing

def test_price_formula():
    total, per_person = compute_price(venue(price_per_person_per_night_eur=185), 35, 2)
    assert total == 14504.0          # 185 * 35 * 2 = 12950, plus 12 %
    assert per_person == 414.4


def test_price_rounding_to_cents():
    total, per_person = compute_price(venue(price_per_person_per_night_eur=99.99), 7, 3)
    assert total == 2351.76          # 2099.79 * 1.12 = 2351.7648
    assert per_person == 335.97      # 2351.76 / 7 = 335.9657...


# ---------------------------------------------------------------------- match

def test_match_applies_every_filter():
    venues = [
        venue("ok"),
        venue("small", capacity_max=15),
        venue("busy", unavailable=[DateRange(start=date(2027, 3, 17), end=date(2027, 3, 17))]),
        venue("noroom", meeting_rooms=0),
        venue("pricey", price_per_person_per_night_eur=400),
        venue("far", region="Normandie"),
    ]
    result = match_venues(brief(region_preference="Bretagne", budget_per_person_eur=300, meeting_room_needed=True), venues)
    assert [v.id for v in result.venues] == ["ok"] and result.region_relaxed is False


def test_region_is_relaxed_once_when_nothing_matches():
    venues = [venue("far", region="Normandie"), venue("small", capacity_max=15)]
    result = match_venues(brief(region_preference="Bretagne"), venues)
    assert [v.id for v in result.venues] == ["far"] and result.region_relaxed is True


def test_relaxation_keeps_the_other_filters():
    venues = [venue("far-small", region="Normandie", capacity_max=15), venue("far-pricey", region="Normandie",
                                                                           price_per_person_per_night_eur=900)]
    result = match_venues(brief(region_preference="Bretagne", budget_per_person_eur=300), venues)
    assert result.venues == [] and result.region_relaxed is False


def test_no_relaxation_without_a_region_preference():
    result = match_venues(brief(group_size=400), [venue()])
    assert result.venues == [] and result.region_relaxed is False


def test_match_on_demo_catalogue(venues):
    in_provence = match_venues(brief(group_size=35, region_preference="Provence-Alpes-Côte d'Azur",
                                     budget_per_person_eur=500, meeting_room_needed=True), venues)
    assert [v.id for v in in_provence.venues] == ["v01", "v02"]
    assert match_venues(brief(group_size=400), venues).venues == []
    assert match_venues(brief(group_size=30, budget_per_person_eur=80), venues).venues == []
    relaxed = match_venues(brief(group_size=60, start_date=date(2027, 3, 23), end_date=date(2027, 3, 25),
                                 region_preference="Normandie", meeting_room_needed=True), venues)
    assert relaxed.region_relaxed and relaxed.venues and all(v.region != "Normandie" for v in relaxed.venues)


# -------------------------------------------------------------------- ranking

CATALOGUE = [venue("a", price_per_person_per_night_eur=300), venue("b", price_per_person_per_night_eur=100),
             venue("c", price_per_person_per_night_eur=200), venue("d", price_per_person_per_night_eur=150)]


def ids(venues):
    return [v.id for v in venues]


def test_valid_ranking_is_kept():
    ranking = [{"venue_id": "c", "reason": " Calme. "}, {"venue_id": "a", "reason": "Vue."}, {"venue_id": "b"}]
    ordered, reasons, fallback = apply_ranking(brief(), CATALOGUE, ranking)
    assert ids(ordered) == ["c", "a", "b"] and fallback is False
    assert reasons == {"c": "Calme.", "a": "Vue.", "b": ""}


@pytest.mark.parametrize("ranking", [
    None,
    [],
    "c, a, b",
    [{"venue_id": "c"}, {"venue_id": "zz"}, {"venue_id": "a"}],          # unknown id
    [{"venue_id": "c"}, {"venue_id": "c"}, {"venue_id": "a"}],           # duplicate
    [{"venue_id": "c"}],                                                 # too short
    ["c", "a", "b"],                                                     # wrong shape
])
def test_invalid_ranking_falls_back_to_price_ascending(ranking):
    ordered, reasons, fallback = apply_ranking(brief(), CATALOGUE, ranking)
    assert ids(ordered) == ["b", "d", "c", "a"] and fallback is True and reasons == {}


def test_price_ascending_breaks_ties_by_id():
    same = [venue("z"), venue("y")]
    assert ids(price_ascending(brief(), same)) == ["y", "z"]


def test_candidates_are_capped_at_three_and_priced_in_code():
    candidates = build_candidates(brief(), price_ascending(brief(), CATALOGUE), {"b": "Bon choix."})
    assert [c.venue.id for c in candidates] == ["b", "d", "c"]
    assert candidates[0].total_price == 4480.0 and candidates[0].price_per_person == 224.0
    assert candidates[0].reason == "Bon choix." and candidates[1].reason == ""


class FixedRankLLM(LLM):
    name = "FixedRankLLM"

    def __init__(self, output):
        self.output = output
        self.seen = None

    def extract(self, text, today):
        raise NotImplementedError

    def rank(self, brief, venues):
        self.seen = (brief, venues)
        if isinstance(self.output, Exception):
            raise self.output
        return LLMResult(data=self.output, tokens_in=7, tokens_out=3)

    def draft(self, context, knowledge):
        raise NotImplementedError


def test_rank_step_rejects_ids_outside_the_candidates():
    llm = FixedRankLLM({"ranking": [{"venue_id": "v99", "reason": "Le meilleur, à 1 € seulement."}]})
    outcome = rank_venues(llm, brief(), CATALOGUE)
    assert ids(outcome.ordered) == ["b", "d", "c", "a"] and outcome.fallback and outcome.error
    assert (outcome.tokens_in, outcome.tokens_out) == (7, 3)


def test_rank_step_falls_back_when_the_llm_fails():
    outcome = rank_venues(FixedRankLLM(LLMError("Gemini call failed (rate limit)")), brief(), CATALOGUE)
    assert ids(outcome.ordered) == ["b", "d", "c", "a"] and outcome.fallback and "rate limit" in outcome.error


def test_rank_step_hides_contact_details_from_the_llm():
    llm = FixedRankLLM({"ranking": []})
    rank_venues(llm, brief(contact_email="a@b.fr", contact_name="Jean Test"), CATALOGUE)
    sent_brief, sent_venues = llm.seen
    assert "contact_email" not in sent_brief and "contact_name" not in sent_brief
    assert sent_venues[0] == venue_summary(brief(), CATALOGUE[0])


def test_fake_llm_ranks_by_shared_activities_then_price():
    catalogue = [venue("a", activities=["golf"], price_per_person_per_night_eur=90),
                 venue("b", activities=["yoga", "spa"], price_per_person_per_night_eur=300),
                 venue("c", activities=["yoga"], price_per_person_per_night_eur=120)]
    outcome = rank_venues(FakeLLM(), brief(activities_wanted=["yoga", "spa"]), catalogue)
    assert ids(outcome.ordered) == ["b", "c", "a"] and outcome.fallback is False
    assert "yoga, spa" in outcome.reasons["b"] and outcome.reasons["a"]
