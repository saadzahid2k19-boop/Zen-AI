"""Stage 2, step 2: the early-warning model.

For every bank and every quarter: did this bank fail within the next 2 years? (yes/no)
Three ways to predict that are compared, all trained on 2000-2012 only and tested on 2015-2024,
years they have never seen (2013-2014 are left out so no training answer peeks into the test years):

  1. Rule of thumb: bad loans high and capital low (what an analyst might eyeball)
  2. Basic model: logistic regression (a weighted score of the warning signs)
  3. Stronger model: gradient boosted trees (many small decision trees, each fixing the last one's mistakes)

Then the big question: would each of them have flagged Silicon Valley Bank, Signature Bank and First
Republic Bank from their December 2022 reports, a few months before they failed?

Finally the stronger model is retrained on every year with known answers and scores the latest quarter
(the watch list). Results go to results/model_results.json and results/watch_list.csv; models to models/.
Takes a few minutes. Run:  python train_model.py   (or double-click "Train model.bat")
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from zen.config import DATA, RESULTS, ROOT
from zen.features import FEATURES, Clip, add_labels, build, load_failures

OUT = DATA / "fdic"
MODELS = ROOT / "models"
TRAIN_END = 20121231
TEST_START, TEST_END = 20150331, 20240930  # 2 years after Sept 2024 is the edge of the known failures
TARGETS = {"Silicon Valley Bank": 24735, "Signature Bank": 57053, "First Republic Bank": 59017}
CHECK_QUARTER = 20221231
TOP_SHARES = (0.01, 0.05)  # "flagged" = in the riskiest 1% / 5% of banks that quarter
X_COLS = list(FEATURES)


def rule_of_thumb(df):
    """Higher = riskier: noncurrent-loan rate minus the equity ratio, ranked within each quarter."""
    bad_loans = df["noncurrent_loans"].fillna(0).rank(pct=True)
    thin_capital = (-df["equity_ratio"].fillna(df["equity_ratio"].median())).rank(pct=True)
    return (bad_loans + thin_capital).to_numpy()


def basic_model():
    return make_pipeline(Clip(), SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5))


def strong_model():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0,
                                          class_weight="balanced", random_state=0)


def percentile_in_quarter(df, score):
    """100 = the riskiest bank that quarter, 0 = the safest."""
    return (pd.Series(score, index=df.index).groupby(df["REPDTE"]).rank(pct=True) * 100).round(1)


def evaluate(test, score):
    y = test["FAILED_SOON"].to_numpy()
    pct = percentile_in_quarter(test, score)
    out = {"roc_auc": round(float(roc_auc_score(y, score)), 3),
           "average_precision": round(float(average_precision_score(y, score)), 4),
           "share_of_rows_that_failed_soon": round(float(y.mean()), 4)}
    # Bank level: each bank that failed in the test years, looked at in its last report before failing,
    # and in the report about one year before failing
    failed = test[test["FAILED_SOON"] == 1].assign(pct=pct[test["FAILED_SOON"] == 1])
    failed = failed.sort_values("DATE")
    last = failed[(failed["FAIL_DATE"] - failed["DATE"]).dt.days <= 120].groupby("CERT").tail(1)  # truly the last report
    year_before = failed[(failed["FAIL_DATE"] - failed["DATE"]).dt.days.between(300, 450)].groupby("CERT").tail(1)
    for share in TOP_SHARES:
        cut = 100 * (1 - share)
        flagged = pct >= cut
        label = f"top_{int(share * 100)}pct"
        out[label] = {
            "failed_banks": int(last["CERT"].nunique()),
            "caught_in_last_report": int((last["pct"] >= cut).sum()),
            "caught_about_a_year_ahead": int((year_before["pct"] >= cut).sum()),
            "banks_checked_a_year_ahead": int(len(year_before)),
            "false_alarms_per_quarter": round(float((flagged & (test["FAILED_SOON"] == 0)).groupby(test["REPDTE"]).sum().mean()), 1),
            "banks_flagged_per_quarter": round(float(flagged.groupby(test["REPDTE"]).sum().mean()), 1),
        }
    return out


def target_check(df, scores):
    out = {}
    rows = df[df["REPDTE"].isin([20220930, CHECK_QUARTER]) & df["CERT"].isin(TARGETS.values())]
    medians = df[df["REPDTE"] == CHECK_QUARTER][X_COLS].median()
    for name, cert in TARGETS.items():
        bank = {}
        for _, row in rows[rows["CERT"] == cert].iterrows():
            q = str(row["REPDTE"])
            bank[q] = {model: float(scores[model].loc[row.name]) for model in scores}
        last = rows[(rows["CERT"] == cert) & (rows["REPDTE"] == CHECK_QUARTER)]
        if len(last):
            r = last.iloc[0]
            bank["warning_signs_dec_2022_vs_typical_bank"] = {
                c: {"this_bank": None if pd.isna(r[c]) else round(float(r[c]), 2), "typical_bank": round(float(medians[c]), 2)}
                for c in ("uninsured_deposits", "unrealized_losses", "deposit_change_1q", "deposit_growth_1y",
                          "asset_growth_1y", "securities", "equity_ratio", "leverage_ratio", "noncurrent_loans", "roa")}
        out[name] = bank
    return out


def importance(model, X, y, names, n=60000):
    rng = np.random.default_rng(0)
    pos = np.flatnonzero(y == 1)
    neg = rng.choice(np.flatnonzero(y == 0), size=min(n, int((y == 0).sum())), replace=False)
    idx = np.concatenate([pos, neg])
    result = permutation_importance(model, X.iloc[idx], y[idx], scoring="average_precision",
                                    n_repeats=3, random_state=0, n_jobs=-1)
    order = np.argsort(-result.importances_mean)
    return [{"feature": names[i], "meaning": FEATURES[names[i]], "importance": round(float(result.importances_mean[i]), 4)}
            for i in order[:15]]


def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    print("1. Loading data and building warning signs...")
    raw = pd.read_csv(OUT / "all_quarters.csv.gz", low_memory=False)
    failures = load_failures(OUT / "failures.csv")
    df = add_labels(build(raw), failures)
    last_known_failure = failures.max()
    print(f"   {len(df):,} bank-quarters, {len(failures)} failures since 2000 (latest {last_known_failure.date()})")

    train = df[df["REPDTE"] <= TRAIN_END]
    test = df[df["REPDTE"].between(TEST_START, TEST_END)]
    print(f"   Training years: {len(train):,} rows, {train['FAILED_SOON'].sum():,} of them 'failed within 2 years'")
    print(f"   Test years:     {len(test):,} rows, {test['FAILED_SOON'].sum():,} of them 'failed within 2 years'")

    print("2. Training the basic model...")
    basic = basic_model().fit(train[X_COLS], train["FAILED_SOON"])
    print("3. Training the stronger model...")
    strong = strong_model().fit(train[X_COLS], train["FAILED_SOON"])

    print("4. Testing on 2015-2024...")
    scores_all = {"rule_of_thumb": pd.Series(np.nan, index=df.index), "basic_model": None, "stronger_model": None}
    for q, part in df.groupby("REPDTE"):
        scores_all["rule_of_thumb"].loc[part.index] = rule_of_thumb(part)
    scores_all["basic_model"] = pd.Series(basic.predict_proba(df[X_COLS])[:, 1], index=df.index)
    scores_all["stronger_model"] = pd.Series(strong.predict_proba(df[X_COLS])[:, 1], index=df.index)
    percentiles = {m: percentile_in_quarter(df, s) for m, s in scores_all.items()}

    results = {"train_years": "2000-2012", "test_years": "2015-2024", "label": "failed within 2 years of the report",
               "rows": {"train": len(train), "test": len(test),
                        "train_failed_soon": int(train["FAILED_SOON"].sum()), "test_failed_soon": int(test["FAILED_SOON"].sum())},
               "test_results": {m: evaluate(test, s.loc[test.index].to_numpy()) for m, s in scores_all.items()}}
    for m, r in results["test_results"].items():
        print(f"   {m:15} ROC AUC {r['roc_auc']}  top 5%: caught {r['top_5pct']['caught_in_last_report']}"
              f"/{r['top_5pct']['failed_banks']} failed banks")

    print("5. Would they have flagged SVB, Signature and First Republic?")
    results["target_banks_percentile"] = target_check(df, percentiles)
    results["target_banks_probability"] = target_check(df, {m: scores_all[m] for m in ("basic_model", "stronger_model")})
    for name, info in results["target_banks_percentile"].items():
        dec = info.get(str(CHECK_QUARTER), {})
        print(f"   {name:20} Dec 2022 riskiness percentile: " + ", ".join(f"{m} {v:.1f}" for m, v in dec.items()))

    print("6. Which warning signs mattered most (stronger model)...")
    results["top_warning_signs"] = importance(strong, test[X_COLS], test["FAILED_SOON"].to_numpy(), X_COLS)
    coef = basic[-1].coef_[0][:len(X_COLS)]
    results["basic_model_weights"] = sorted(({"feature": c, "weight": round(float(w), 3)} for c, w in zip(X_COLS, coef)),
                                            key=lambda d: -abs(d["weight"]))[:15]

    print("7. Retraining on every year with known answers, and scoring the latest quarter...")
    known = df[df["DATE"] + pd.DateOffset(years=2) <= last_known_failure]
    final = strong_model().fit(known[X_COLS], known["FAILED_SOON"])
    latest = df["REPDTE"].max()
    now = df[df["REPDTE"] == latest].copy()
    now["risk"] = final.predict_proba(now[X_COLS])[:, 1]
    now["percentile"] = (now["risk"].rank(pct=True) * 100).round(1)
    watch = now.sort_values("risk", ascending=False).head(50)
    watch[["CERT", "NAME", "STNAME", "ASSET", "risk", "percentile"] + X_COLS].to_csv(RESULTS / "watch_list.csv", index=False)
    results["watch_list_quarter"] = int(latest)
    results["watch_list_top_10"] = watch[["CERT", "NAME", "STNAME", "ASSET", "risk"]].head(10).round(4).to_dict("records")
    results["final_model_rows"] = len(known)

    joblib.dump({"model": basic, "features": X_COLS}, MODELS / "basic_model.joblib")
    joblib.dump({"model": strong, "features": X_COLS}, MODELS / "stronger_model.joblib")
    joblib.dump({"model": final, "features": X_COLS, "trained_through": int(known["REPDTE"].max())}, MODELS / "final_model.joblib")
    (RESULTS / "model_results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("\nDone. Results saved to results/model_results.json and results/watch_list.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "model_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/model_error.txt")
        sys.exit(1)
