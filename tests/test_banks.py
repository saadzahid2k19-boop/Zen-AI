import pytest

from tests.fixture import SVB
from zen.banks import BankData, money, parse_quarter


@pytest.fixture(scope="module")
def banks():
    return BankData()


def test_money_and_quarters_read_like_people_write_them():
    assert money(209_026_000) == "$209.0 billion"
    assert money(450_000) == "$450 million"
    assert parse_quarter("December 2022") == parse_quarter("Q4 2022") == parse_quarter("2022-12-31") == 20221231
    assert parse_quarter("June 2020") == 20200630


def test_find_bank_by_part_of_the_name(banks):
    found = banks.find_bank("silicon valley")["matches"]
    assert found[0]["cert"] == SVB and found[0]["failed_on"] == "2023-03-10"
    assert banks.find_bank("no such bank anywhere")["matches"] == []


def test_bank_risk_has_both_scores_and_reasons(banks):
    risk = banks.bank_risk(SVB, "December 2022")
    assert risk["quarter"] == "December 2022"
    assert 0 <= risk["classic_failure_risk"]["riskier_than_percent_of_banks"] <= 100
    assert risk["bank_run_risk"]["level"] == "High"
    assert risk["bank_run_risk"]["signs"]["uninsured_deposits_pct_of_deposits"]["points"] == 2


def test_unknown_bank_or_quarter_gives_a_clear_error(banks):
    with pytest.raises(ValueError, match="No bank"):
        banks.bank_risk(999999)
    with pytest.raises(ValueError, match="No report for"):
        banks.bank_risk(SVB, "2026-03-31")


def test_history_similar_failures_and_watch_list(banks):
    history = banks.bank_history(SVB, 4)["quarters"]
    assert [q["quarter"] for q in history][-1] == "December 2022"
    similar = banks.similar_failures(SVB, "2022-12-31", 3)["most_similar_past_failures"]
    assert len(similar) == 3 and all(s["name"] != "Silicon Valley Bank" for s in similar)
    listing = banks.watch_list("bank_run", limit=5)
    assert listing["banks"] and all(b["name"] != "Silicon Valley Bank" for b in listing["banks"])  # failed banks left out
