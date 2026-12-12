"""Stage 4, step 1: the data the assistant, the API and the app read (made once, loads in seconds).

From the full download it keeps every bank from 2018 to the latest quarter with:
  - the 30 warning signs (zen/features.py)
  - the classic failure-risk score from the stronger model trained on 2000-2012 only. Every quarter the app
    shows is one this model never saw, so its view of SVB in 2022 is exactly what it would have said then
  - the bank-run check (zen/bank_run.py)
And for every bank that failed since 2000: its last report before failing (to find "similar past failures").

Saves data/app/bank_scores.pkl.gz, data/app/failed_banks.pkl.gz and data/app/info.json.
Run:  python build_app_data.py   (or double-click "Build app data.bat")
"""
import json
import sys

import joblib
import pandas as pd

from zen.bank_run import score as bank_run_score
from zen.config import DATA, MODELS, RESULTS
from zen.features import FEATURES, add_labels, build, load_failures

APP = DATA / "app"
FIRST_QUARTER = 20180331
KEEP = ["CERT", "REPDTE", "NAME", "STNAME", "ASSET", "DEP", "EQ", "NETINC", "DEPUNINS", "FAIL_DATE"]


def make(raw, failures, saved, out=APP):
    """The app data from the raw quarterly table, the failure dates and the saved classic model.
    Also used by the tests, with small made-up data."""
    out.mkdir(parents=True, exist_ok=True)
    df = add_labels(build(raw), failures)
    cols = saved["features"]
    df["classic_risk"] = saved["model"].predict_proba(df[cols])[:, 1]
    df["classic_percentile"] = (df.groupby("REPDTE")["classic_risk"].rank(pct=True) * 100).round(1)
    run = bank_run_score(df)
    for c in ["cash_cover", "pts_uninsured", "pts_losses", "pts_cash_cover", "pts_outflow", "bank_run_points", "bank_run_level"]:
        df[c] = run[c]

    keep = KEEP + list(FEATURES) + ["cash_cover", "classic_risk", "classic_percentile", "pts_uninsured", "pts_losses",
                                    "pts_cash_cover", "pts_outflow", "bank_run_points", "bank_run_level"]
    recent = df[df["REPDTE"] >= FIRST_QUARTER][keep].copy()
    floats = recent.select_dtypes("float64").columns
    recent[floats] = recent[floats].astype("float32")
    recent.to_pickle(out / "bank_scores.pkl.gz", compression="gzip")

    last_reports = df[df["FAIL_DATE"].notna() & (df["DATE"] < df["FAIL_DATE"])].sort_values("DATE").groupby("CERT").tail(1)
    last_reports = last_reports[keep + ["DATE"]]
    last_reports.to_pickle(out / "failed_banks.pkl.gz", compression="gzip")

    latest = int(recent["REPDTE"].max())
    info = {"latest_quarter": latest, "first_quarter": FIRST_QUARTER, "rows": len(recent),
            "banks_latest_quarter": int((recent["REPDTE"] == latest).sum()),
            "failed_banks_since_2000": int(len(last_reports)), "latest_failure": str(failures.max().date()),
            "classic_model": "gradient boosted trees trained on 2000-2012 (never saw any quarter shown in the app)",
            "features": list(FEATURES)}
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def main():
    print("Loading data, building warning signs and scoring every bank-quarter (a minute or two)...")
    raw = pd.read_csv(DATA / "fdic" / "all_quarters.csv.gz", low_memory=False)
    failures = load_failures(DATA / "fdic" / "failures.csv")
    info = make(raw, failures, joblib.load(MODELS / "stronger_model.joblib"))
    print(f"\nDone. {info['rows']:,} bank-quarters ({info['banks_latest_quarter']:,} banks in the latest quarter), "
          f"{info['failed_banks_since_2000']} past failures.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "app_data_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/app_data_error.txt")
        sys.exit(1)
