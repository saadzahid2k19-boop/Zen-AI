"""Looking up banks and their scores: the functions behind the assistant's tools and the API.

Everything comes from data/app/ (made by build_app_data.py). Amounts from the FDIC are in thousands of
dollars; this file turns them into plain billions/millions for people.
"""
import difflib
import json
import re

import joblib
import numpy as np
import pandas as pd

from zen.bank_run import SIGNS
from zen.config import DATA, MODELS
from zen.features import FEATURES

APP = DATA / "app"
SHOW_SIGNS = ["equity_ratio", "leverage_ratio", "roa", "noncurrent_loans", "nonaccrual", "real_estate_loans",
              "construction_loans", "brokered_deposits", "uninsured_deposits", "unrealized_losses", "cash",
              "securities", "loans_to_deposits", "asset_growth_1y", "deposit_growth_1y", "deposit_change_1q"]
SIMILAR_SIGNS = ["equity_ratio", "leverage_ratio", "roa", "noncurrent_loans", "nonaccrual", "real_estate_loans",
                 "construction_loans", "brokered_deposits", "uninsured_deposits", "unrealized_losses", "cash",
                 "securities", "loans_to_deposits", "asset_growth_1y", "deposit_growth_1y", "log_assets"]
NOTE = ("Screening scores from public quarterly reports, not a prediction that a bank will fail. "
        "Reports come out about two months after each quarter ends.")


def money(thousands):
    if thousands is None or pd.isna(thousands):
        return None
    dollars = float(thousands) * 1000
    if abs(dollars) >= 1e9:
        return f"${dollars / 1e9:,.1f} billion"
    return f"${dollars / 1e6:,.0f} million"


def quarter_name(repdte):
    s = str(int(repdte))
    return f"{['', 'March', 'June', 'September', 'December'][int(s[4:6]) // 3]} {s[:4]}"


def parse_quarter(text):
    """'2022-12-31', '20221231', 'Q4 2022', 'December 2022', '2022' -> 20221231-style number (or None)."""
    if text in (None, ""):
        return None
    s = str(text).strip().lower()
    digits = re.sub(r"\D", "", s)
    if len(digits) == 8:
        return int(digits)
    year = re.search(r"(19|20)\d\d", s)
    if not year:
        return None
    y = int(year.group())
    q = re.search(r"q([1-4])", s)
    months = {"mar": 1, "jun": 2, "sep": 3, "dec": 4, "first": 1, "second": 2, "third": 3, "fourth": 4}
    n = int(q.group(1)) if q else next((v for k, v in months.items() if k in s), 4)
    return int(f"{y}{[0, 331, 630, 930, 1231][n]:04d}")


def _clean(value, digits=1):
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return None
    if isinstance(value, (np.floating, float)):
        return round(float(value), digits)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _simple(name):
    name = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    name = re.sub(r"\b(the|national association|na|n a|inc|co|company|corporation|corp)\b", " ", name)
    return re.sub(r"\s+", " ", name).strip()


class BankData:
    def __init__(self):
        if not (APP / "bank_scores.pkl.gz").exists():
            raise FileNotFoundError("No app data yet: run \"Build app data.bat\" first.")
        self.df = pd.read_pickle(APP / "bank_scores.pkl.gz", compression="gzip")
        self.failed = pd.read_pickle(APP / "failed_banks.pkl.gz", compression="gzip")
        self.info = json.loads((APP / "info.json").read_text(encoding="utf-8"))
        self.latest = int(self.info["latest_quarter"])
        model = joblib.load(MODELS / "stronger_model.joblib")
        self.model, self.cols = model["model"], model["features"]
        self.medians = self.df.groupby("REPDTE")[list(FEATURES) + ["cash_cover"]].median()
        last = self.df.sort_values("REPDTE").groupby("CERT").tail(1)
        self.banks = last[["CERT", "NAME", "STNAME", "ASSET", "REPDTE", "FAIL_DATE"]].copy()
        self.banks["simple"] = self.banks["NAME"].map(_simple)
        both = pd.concat([self.failed[list(SIMILAR_SIGNS)], self.df[self.df["REPDTE"] == self.latest][list(SIMILAR_SIGNS)]])
        self.center = both.median()
        self.spread = (both.quantile(0.9) - both.quantile(0.1)).replace(0, 1)

    # ----- helpers -----
    def _row(self, cert, quarter=None):
        cert = int(cert)
        rows = self.df[self.df["CERT"] == cert]
        if rows.empty:
            raise ValueError(f"No bank with FDIC number {cert} in the data (2018 onwards). Use find_bank first.")
        if quarter:
            q = parse_quarter(quarter)
            pick = rows[rows["REPDTE"] == q]
            if pick.empty:
                have = rows["REPDTE"]
                raise ValueError(f"No report for {quarter}. This bank has reports from {quarter_name(have.min())} "
                                 f"to {quarter_name(have.max())}.")
            return pick.iloc[0]
        return rows.sort_values("REPDTE").iloc[-1]

    def _failed_on(self, row):
        return None if pd.isna(row["FAIL_DATE"]) else str(pd.Timestamp(row["FAIL_DATE"]).date())

    def explain(self, row, top=5):
        """Which warning signs push this bank's classic score up most: each one is set to the typical bank's
        value that quarter, and the drop in the score is that sign's share of the risk."""
        typical = self.medians.loc[row["REPDTE"]]
        base = pd.DataFrame([row[self.cols].astype(float)])
        trials = pd.concat([base] * len(self.cols), ignore_index=True)
        for i, c in enumerate(self.cols):
            trials.loc[i, c] = typical[c]
        start = float(self.model.predict_proba(base)[0, 1])
        drops = start - self.model.predict_proba(trials)[:, 1]
        order = np.argsort(-drops)
        return [{"sign": self.cols[i], "meaning": FEATURES[self.cols[i]], "this_bank": _clean(row[self.cols[i]]),
                 "typical_bank": _clean(typical[self.cols[i]]), "risk_added": round(float(drops[i]), 3)}
                for i in order[:top] if drops[i] > 0.005]

    # ----- tools -----
    def overview(self):
        now = self.df[self.df["REPDTE"] == self.latest]
        return {"latest_quarter": quarter_name(self.latest), "banks": int(len(now)),
                "bank_run_high": int((now["bank_run_level"] == "High").sum()),
                "bank_run_elevated": int((now["bank_run_level"] == "Elevated").sum()),
                "classic_top_1_percent": int((now["classic_percentile"] >= 99).sum()),
                "failed_since_this_report": [{"name": r["NAME"], "failed_on": self._failed_on(r)}
                                             for _, r in now[now["FAIL_DATE"].notna()].iterrows()],
                "failures_since_2000": self.info["failed_banks_since_2000"], "latest_failure": self.info["latest_failure"],
                "classic_model": self.info["classic_model"], "note": NOTE}

    def find_bank(self, name, state=""):
        want = _simple(name)
        banks = self.banks
        if state:
            st = state.strip().lower()
            banks = banks[banks["STNAME"].str.lower().isin([st]) | (banks["STNAME"].str.lower().str[:len(st)] == st)]
        hits = banks[banks["simple"].str.contains(re.escape(want), na=False)] if want else banks.iloc[0:0]
        if hits.empty:
            close = difflib.get_close_matches(want, banks["simple"].tolist(), n=8, cutoff=0.6)
            hits = banks[banks["simple"].isin(close)]
        hits = hits.sort_values("ASSET", ascending=False).head(8)
        if hits.empty:
            return {"matches": [], "note": f"No bank name matches '{name}'. Try a shorter part of the name."}
        return {"matches": [{"cert": int(r["CERT"]), "name": r["NAME"], "state": r["STNAME"], "assets": money(r["ASSET"]),
                             "last_report": quarter_name(r["REPDTE"]), "failed_on": self._failed_on(r)}
                            for _, r in hits.iterrows()],
                "note": "Several banks can share a name: pick by state and size, or ask the user which one."}

    def bank_risk(self, cert, quarter=""):
        row = self._row(cert, quarter)
        typical = self.medians.loc[row["REPDTE"]]
        pct = float(row["classic_percentile"])
        return {
            "cert": int(row["CERT"]), "name": row["NAME"], "state": row["STNAME"], "quarter": quarter_name(row["REPDTE"]),
            "assets": money(row["ASSET"]), "deposits": money(row["DEP"]), "equity": money(row["EQ"]),
            "failed_on": self._failed_on(row),
            "classic_failure_risk": {
                "riskier_than_percent_of_banks": pct,
                "flag": "riskiest 1%" if pct >= 99 else "riskiest 5%" if pct >= 95 else "not flagged",
                "what": "Learned from the 2000-2012 failures (mostly bad loans and thin capital). Catches classic "
                        "failures well; missed SVB, Signature and First Republic.",
                "main_reasons": self.explain(row)},
            "bank_run_risk": {
                "level": row["bank_run_level"], "points": int(row["bank_run_points"]), "out_of": 8,
                "what": "Points system for SVB-style runs (designed after 2023): uninsured deposits, hidden bond "
                        "losses, cash cover, deposits leaving. High = 5+, Elevated = 3-4.",
                "signs": {
                    "uninsured_deposits_pct_of_deposits": {"value": _clean(row["uninsured_deposits"]), "points": int(row["pts_uninsured"]),
                                                           "typical_bank": _clean(typical["uninsured_deposits"])},
                    "hidden_bond_losses_pct_of_equity": {"value": _clean(row["unrealized_losses"]), "points": int(row["pts_losses"]),
                                                         "typical_bank": _clean(typical["unrealized_losses"])},
                    "cash_and_sellable_bonds_pct_of_uninsured": {"value": _clean(row["cash_cover"]), "points": int(row["pts_cash_cover"]),
                                                                 "typical_bank": _clean(typical["cash_cover"])},
                    "deposit_change_last_quarter_pct": {"value": _clean(row["deposit_change_1q"]), "points": int(row["pts_outflow"]),
                                                        "deposit_change_last_year_pct": _clean(row["deposit_growth_1y"])}}},
            "warning_signs_vs_typical_bank": {c: {"meaning": FEATURES[c], "this_bank": _clean(row[c]),
                                                  "typical_bank": _clean(typical[c])} for c in SHOW_SIGNS},
            "note": NOTE}

    def bank_history(self, cert, quarters=12):
        rows = self.df[self.df["CERT"] == int(cert)].sort_values("REPDTE").tail(int(quarters or 12))
        if rows.empty:
            raise ValueError(f"No bank with FDIC number {cert}. Use find_bank first.")
        first = rows.iloc[-1]
        return {"cert": int(cert), "name": first["NAME"], "failed_on": self._failed_on(first),
                "quarters": [{"quarter": quarter_name(r["REPDTE"]), "date": f"{str(int(r['REPDTE']))[:4]}-{str(int(r['REPDTE']))[4:6]}-{str(int(r['REPDTE']))[6:]}",
                              "assets": money(r["ASSET"]),
                              "classic_riskier_than_pct": _clean(r["classic_percentile"]),
                              "bank_run_level": r["bank_run_level"], "bank_run_points": int(r["bank_run_points"]),
                              "uninsured_deposits_pct": _clean(r["uninsured_deposits"]),
                              "hidden_losses_pct_of_equity": _clean(r["unrealized_losses"]),
                              "deposit_change_1q_pct": _clean(r["deposit_change_1q"]),
                              "equity_ratio": _clean(r["equity_ratio"]), "noncurrent_loans": _clean(r["noncurrent_loans"])}
                             for _, r in rows.iterrows()]}

    def similar_failures(self, cert, quarter="", n=5):
        row = self._row(cert, quarter)
        scaled = ((self.failed[SIMILAR_SIGNS] - self.center) / self.spread).clip(-5, 5).fillna(0)
        me = ((row[SIMILAR_SIGNS].astype(float) - self.center) / self.spread).clip(-5, 5).fillna(0)
        distance = np.sqrt(((scaled - me) ** 2).sum(axis=1))
        others = self.failed[self.failed["CERT"] != int(row["CERT"])].assign(distance=distance).nsmallest(int(n or 5), "distance")
        return {"bank": row["NAME"], "quarter": quarter_name(row["REPDTE"]),
                "compared_on": SIMILAR_SIGNS,
                "most_similar_past_failures": [
                    {"name": r["NAME"], "state": r["STNAME"], "failed_on": self._failed_on(r),
                     "last_report": quarter_name(r["REPDTE"]), "assets": money(r["ASSET"]),
                     "similarity": round(float(1 / (1 + r["distance"])), 2),
                     "signs": {c: _clean(r[c]) for c in ["equity_ratio", "noncurrent_loans", "construction_loans",
                                                         "uninsured_deposits", "unrealized_losses", "asset_growth_1y"]}}
                    for _, r in others.iterrows()],
                "note": "Similar numbers in the last report before failing; not the same causes. 1.0 = identical."}

    def watch_list(self, by="classic", state="", limit=10, min_assets_billion=0):
        now = self.df[self.df["REPDTE"] == self.latest]
        now = now[now["FAIL_DATE"].isna()]
        if state:
            now = now[now["STNAME"].str.lower() == state.strip().lower()]
        if min_assets_billion:
            now = now[now["ASSET"] >= float(min_assets_billion) * 1e6]
        key = ["bank_run_points", "classic_risk"] if by == "bank_run" else ["classic_risk"]
        top = now.sort_values(key, ascending=False).head(int(limit or 10))
        return {"quarter": quarter_name(self.latest), "sorted_by": by, "banks_considered": int(len(now)),
                "banks": [{"cert": int(r["CERT"]), "name": r["NAME"], "state": r["STNAME"], "assets": money(r["ASSET"]),
                           "classic_riskier_than_pct": _clean(r["classic_percentile"]),
                           "bank_run_level": r["bank_run_level"], "bank_run_points": int(r["bank_run_points"])}
                          for _, r in top.iterrows()],
                "note": NOTE}
