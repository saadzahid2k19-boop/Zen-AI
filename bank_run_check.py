"""Stage 2, step 3: the bank-run risk check, next to the early-warning model.

1. Scores every bank, every quarter, with the bank-run points system (zen/bank_run.py)
2. SVB, Signature and First Republic: their points quarter by quarter through 2022 and early 2023
3. Fair tests (things the points weren't designed around):
   - how many banks were "High" or "Elevated" each year, and in early 2023
   - of banks rated High before 2023, how many failed within 2 years, compared with all banks
   - the banks that failed since 2023 besides the three: what did the check say in their last report?
4. Today: every bank gets two scores, classic failure risk (the model) and bank-run risk (the points)

Results go to results/bank_run_results.json and results/watch_list_two_scores.csv.
Run train_model.py first (it makes models/final_model.joblib). Then:  python bank_run_check.py
"""
import json
import sys

import joblib
import pandas as pd

from zen.bank_run import SIGNS, score
from zen.config import DATA, RESULTS, ROOT
from zen.features import add_labels, build, load_failures

OUT = DATA / "fdic"
TARGETS = {"Silicon Valley Bank": 24735, "Signature Bank": 57053, "First Republic Bank": 59017}
SHOW_QUARTERS = [20211231, 20220331, 20220630, 20220930, 20221231, 20230331]
POINT_COLS = ["pts_uninsured", "pts_losses", "pts_cash_cover", "pts_outflow"]
VALUE_COLS = ["uninsured_deposits", "unrealized_losses", "cash_cover", "deposit_change_1q", "deposit_growth_1y"]


def rounded(row, cols):
    return {c: (None if pd.isna(row[c]) else round(float(row[c]), 1)) for c in cols}


def main():
    RESULTS.mkdir(exist_ok=True)
    print("1. Loading data and scoring every bank-quarter...")
    raw = pd.read_csv(OUT / "all_quarters.csv.gz", low_memory=False)
    failures = load_failures(OUT / "failures.csv")
    df = add_labels(build(raw), failures)
    df = pd.concat([df, score(df).drop(columns=["uninsured_deposits", "unrealized_losses",
                                                 "deposit_change_1q", "deposit_growth_1y"])], axis=1)
    results = {"signs": SIGNS, "thresholds": {
        "uninsured_deposits": "50%+ = 1 point, 75%+ = 2", "unrealized_losses": "25%+ of equity = 1, 50%+ = 2",
        "cash_cover": "under 50% = 1, under 25% = 2",
        "deposit_outflow": "down 5%+ in a quarter or 10%+ in a year = 1, down 10%+ in a quarter = 2",
        "levels": "High = 5+ points, Elevated = 3-4, Low = 0-2"}}

    print("2. SVB, Signature and First Republic...")
    targets = {}
    for name, cert in TARGETS.items():
        rows = df[(df["CERT"] == cert) & df["REPDTE"].isin(SHOW_QUARTERS)].sort_values("REPDTE")
        targets[name] = {str(r["REPDTE"]): {"level": r["bank_run_level"], "points": int(r["bank_run_points"]),
                                            "points_by_sign": {c: int(r[c]) for c in POINT_COLS},
                                            "values": rounded(r, VALUE_COLS)} for _, r in rows.iterrows()}
        dec = targets[name].get("20221231")
        if dec:
            print(f"   {name:20} Dec 2022: {dec['level']} ({dec['points']} of 8 points)")
    results["target_banks"] = targets

    print("3. Fair tests...")
    df["YEAR"] = df["REPDTE"] // 10000
    per_year = df[df["REPDTE"] % 10000 == 1231].groupby("YEAR")["bank_run_level"].value_counts().unstack(fill_value=0)
    results["banks_by_level_each_december"] = {int(y): {k: int(v) for k, v in row.items()} for y, row in per_year.iterrows()}
    for q in (20221231, 20230331):
        results[f"banks_by_level_{q}"] = df[df["REPDTE"] == q]["bank_run_level"].value_counts().to_dict()
        high = df[(df["REPDTE"] == q) & (df["bank_run_level"] == "High")].sort_values("bank_run_points", ascending=False)
        results[f"high_banks_{q}"] = [{"name": r["NAME"], "state": r["STNAME"], "assets_thousands": int(r["ASSET"]),
                                       "points": int(r["bank_run_points"]),
                                       "failed_on": None if pd.isna(r["FAIL_DATE"]) else str(r["FAIL_DATE"].date())}
                                      for _, r in high.head(40).iterrows()]

    known = df[(df["DATE"] + pd.DateOffset(years=2) <= failures.max()) & (df["REPDTE"] < 20230101)]
    backtest = {}
    for level in ("High", "Elevated", "Low"):
        part = known[known["bank_run_level"] == level]
        backtest[level] = {"bank_quarters": int(len(part)), "failed_within_2_years": int(part["FAILED_SOON"].sum()),
                           "rate_percent": round(100 * float(part["FAILED_SOON"].mean()), 3) if len(part) else None}
    backtest["all_banks_rate_percent"] = round(100 * float(known["FAILED_SOON"].mean()), 3)
    results["before_2023_backtest"] = backtest

    recent = []
    for cert, when in failures[failures >= "2023-01-01"].items():
        if cert in TARGETS.values():
            continue
        before = df[(df["CERT"] == cert) & (df["DATE"] < when)].sort_values("DATE").tail(1)
        if len(before):
            r = before.iloc[0]
            recent.append({"name": r["NAME"], "failed_on": str(when.date()), "last_report": int(r["REPDTE"]),
                           "level": r["bank_run_level"], "points": int(r["bank_run_points"]),
                           "values": rounded(r, VALUE_COLS)})
    results["other_failures_since_2023"] = recent

    print("4. Two scores for every bank today...")
    saved = joblib.load(ROOT / "models" / "final_model.joblib")
    latest = int(df["REPDTE"].max())
    now = df[df["REPDTE"] == latest].copy()
    now["classic_risk"] = saved["model"].predict_proba(now[saved["features"]])[:, 1]
    now["classic_percentile"] = (now["classic_risk"].rank(pct=True) * 100).round(1)
    now["already_failed_on"] = now["FAIL_DATE"].where(now["FAIL_DATE"] > now["DATE"]).dt.date
    cols = ["CERT", "NAME", "STNAME", "ASSET", "classic_risk", "classic_percentile", "bank_run_level",
            "bank_run_points"] + POINT_COLS + VALUE_COLS + ["already_failed_on"]
    now = now.sort_values(["bank_run_points", "classic_risk"], ascending=False)
    now[cols].to_csv(RESULTS / "watch_list_two_scores.csv", index=False)
    results["latest_quarter"] = latest
    results["latest_banks_by_level"] = now["bank_run_level"].value_counts().to_dict()
    results["latest_high_or_elevated_and_classic_top_5pct"] = now[(now["bank_run_level"] != "Low") & (now["classic_percentile"] >= 95)][
        ["NAME", "STNAME", "ASSET", "bank_run_points", "classic_percentile", "already_failed_on"]].head(20).astype(str).to_dict("records")
    results["latest_top_bank_run"] = now[["NAME", "STNAME", "ASSET", "bank_run_points", "classic_percentile", "already_failed_on"]].head(15).astype(str).to_dict("records")

    (RESULTS / "bank_run_results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("\nDone. Results saved to results/bank_run_results.json and results/watch_list_two_scores.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "bank_run_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/bank_run_error.txt")
        sys.exit(1)
