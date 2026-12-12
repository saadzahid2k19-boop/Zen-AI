import numpy as np
import pandas as pd

from tests.fixture import bank_row
from zen.bank_run import score
from zen.features import add_labels, build


def rows(**changes):
    rng = np.random.default_rng(0)
    out = []
    for q in (20211231, 20220331, 20220630, 20220930, 20221231):
        r = bank_row(1, "Test Bank", q, rng, 1000.0)
        r.update(changes)
        out.append(r)
    return pd.DataFrame(out)


def test_ratios_are_shares_of_the_right_total():
    df = build(rows(ASSET=1000.0, DEP=800.0, EQ=100.0, BRO=80.0, DEPUNINS=400.0, LNRECONS=50.0))
    last = df.iloc[-1]
    assert last["brokered_deposits"] == 10.0          # % of deposits
    assert last["uninsured_deposits"] == 50.0         # % of deposits
    assert last["construction_loans"] == 5.0          # % of assets


def test_hidden_losses_compare_cost_with_market_value():
    df = build(rows(EQ=100.0, SCHA=150.0, SCHF=100.0, SCAA=20.0, SCAF=10.0))
    assert df.iloc[-1]["unrealized_losses"] == 60.0   # (50 + 10) / 100 equity


def test_growth_matches_the_same_quarter_a_year_earlier_not_the_row_before():
    data = rows()
    data.loc[data["REPDTE"] == 20211231, "ASSET"] = 1000.0
    data.loc[data["REPDTE"] == 20221231, "ASSET"] = 1200.0
    shuffled = data.sample(frac=1, random_state=1)  # order must not matter
    df = build(shuffled)
    assert round(df[df["REPDTE"] == 20221231]["asset_growth_1y"].iloc[0], 6) == 20.0
    assert np.isnan(df[df["REPDTE"] == 20211231]["asset_growth_1y"].iloc[0])  # no year-earlier report


def test_label_is_failed_within_two_years_after_the_report():
    df = build(rows())
    df = add_labels(df, pd.Series({1: pd.Timestamp("2024-06-01")}))
    labels = dict(zip(df["REPDTE"], df["FAILED_SOON"]))
    assert labels[20220930] == 1 and labels[20221231] == 1
    assert labels[20211231] == 0  # more than two years before


def test_bank_run_points_for_an_svb_like_bank():
    df = build(rows(DEP=100.0, DEPUNINS=90.0, EQ=10.0, SCHA=30.0, SCHF=18.0, SCAA=5.0, SCAF=5.0, CHBAL=5.0))
    s = score(df).iloc[-1]
    assert s["pts_uninsured"] == 2          # 90% uninsured
    assert s["pts_losses"] == 2             # losses 120% of equity
    assert s["pts_cash_cover"] == 2         # (5 + 5) / 90 = 11%
    assert s["bank_run_level"] == "High"


def test_bank_run_points_for_an_ordinary_bank():
    s = score(build(rows())).iloc[-1]
    assert s["bank_run_level"] == "Low"
