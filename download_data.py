"""Stage 2, step 1: download every US bank's quarterly numbers since 2000 from the FDIC.

One file per quarter goes to data/fdic/financials/ (e.g. 20221231.csv). If the download stops halfway
(internet drops, laptop sleeps), just run it again: quarters already saved are skipped.
At the end everything is joined into data/fdic/all_quarters.csv.gz, and a short summary is written
to results/download_summary.json for Claude to read.

Takes roughly 20-60 minutes the first time (about 108 quarters, 4,000-10,000 banks each).
Run:  python download_data.py   (or double-click "Download data.bat")
"""
import json
import sys
from datetime import date

import pandas as pd

from zen import fdic
from zen.config import DATA, RESULTS

OUT = DATA / "fdic"
QUARTERS_DIR = OUT / "financials"
FIRST_YEAR = 2000

# The FDIC only sends 161 default columns unless we name the ones we want, so we name them all here.
FIELDS = {
    # who and when
    "CERT": "bank's FDIC number", "REPDTE": "quarter end date", "NAME": "bank name", "STNAME": "state",
    # size and earnings
    "ASSET": "total assets", "DEP": "total deposits", "EQ": "equity", "NETINC": "net income",
    "ROA": "return on assets", "ROE": "return on equity", "NIMY": "net interest margin", "INTEXPY": "cost of funds",
    "EQV": "equity / assets", "ELNATR": "provision for loan losses",
    # loans and how they're doing
    "LNLSNET": "net loans", "LNLSDEPR": "loans / deposits", "NTLNLSR": "net charge-off rate",
    "NCLNLSR": "noncurrent loans rate", "P3ASSET": "loans 30-89 days late", "P9ASSET": "loans 90+ days late",
    "NAASSET": "nonaccrual loans", "LNRE": "real estate loans", "LNRECONS": "construction loans",
    "LNREMULT": "multifamily loans", "LNCI": "business loans",
    # capital
    "RBC1AAJ": "leverage (tier 1) ratio", "RBCRWAJ": "total risk-based capital ratio",
    # funding: the SVB-style warning signs
    "BRO": "brokered deposits", "COREDEP": "core deposits", "DEPUNINS": "estimated uninsured deposits",
    "DEPUNA": "estimated uninsured deposits (older name)", "CHBAL": "cash and balances due",
    # securities: held-to-maturity at cost vs at market value shows hidden (unrealized) losses
    "SC": "securities", "SCHA": "held-to-maturity securities (cost)", "SCHF": "held-to-maturity securities (market value)",
    "SCAF": "available-for-sale securities (market value)", "SCAA": "available-for-sale securities (cost)",
}
TARGETS = {"Silicon Valley Bank": 24735, "Signature Bank": 57053, "First Republic Bank": 59017}


def known_fields():
    """Drop any field the FDIC's definitions file doesn't list (so one bad name can't break the download)."""
    path = OUT / "risview_properties.yaml"
    if not path.exists():
        return list(FIELDS), []
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    properties = data.get("properties", data)
    if "data" in properties and isinstance(properties["data"], dict):
        properties = properties["data"].get("properties", properties)
    keep = [f for f in FIELDS if f in properties]
    return keep, [f for f in FIELDS if f not in properties]


def quarter_ends(first_year, last):
    out = []
    for year in range(first_year, last.year + 1):
        for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
            if date(year, month, day) <= last:
                out.append(f"{year}{month:02d}{day:02d}")
    return out


def quarter_rows(quarter, fields):
    """All banks for one quarter. The API can't page past 10,000 rows, so busy quarters
    (around 2000 there were over 10,000 banks) are fetched in two halves by FDIC number."""
    out = []
    for low, high in ((0, 19999), (20000, 99999999)):
        out += fdic.rows("financials", filters=f"REPDTE:{quarter} AND CERT:[{low} TO {high}]",
                         fields=",".join(fields), sort_by="CERT")
    return out


def latest_quarter():
    reply = fdic.get("financials", fields="REPDTE", sort_by="REPDTE", sort_order="DESC", limit=1)
    value = str(reply["data"][0]["data"]["REPDTE"])
    return date(int(value[:4]), int(value[4:6]), int(value[6:8]))


def main():
    QUARTERS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    fields, skipped = known_fields()
    if skipped:
        print("Not in the FDIC's definitions, so skipped:", ", ".join(skipped))

    last = latest_quarter()
    quarters = quarter_ends(FIRST_YEAR, last)
    print(f"Quarters {quarters[0]} to {quarters[-1]}: {len(quarters)} in total\n")

    counts = {}
    for i, quarter in enumerate(quarters, 1):
        path = QUARTERS_DIR / f"{quarter}.csv"
        if path.exists():
            counts[quarter] = sum(1 for _ in path.open(encoding="utf-8")) - 1
            continue
        rows = quarter_rows(quarter, fields)
        table = pd.DataFrame(rows).reindex(columns=fields)
        tmp = path.with_suffix(".part")
        table.to_csv(tmp, index=False)
        tmp.replace(path)  # only counts as saved once fully written
        counts[quarter] = len(table)
        print(f"  {i:3}/{len(quarters)}  {quarter}: {len(table):,} banks")

    print("\nJoining all quarters into one file...")
    every = pd.concat((pd.read_csv(QUARTERS_DIR / f"{q}.csv", low_memory=False) for q in quarters), ignore_index=True)
    every.to_csv(OUT / "all_quarters.csv.gz", index=False, compression="gzip")

    # Summary for Claude: how complete each field is in different eras, and whether the 3 failed banks are there
    every["YEAR"] = every["REPDTE"].astype(str).str[:4].astype(int)
    eras = {"2000-2007": (2000, 2007), "2008-2014": (2008, 2014), "2015-2019": (2015, 2019), "2020-now": (2020, 9999)}
    filled = {}
    for field in fields:
        filled[field] = {name: round(float(every.loc[every["YEAR"].between(a, b), field].notna().mean()) * 100, 1)
                         for name, (a, b) in eras.items()}
    targets = {}
    for name, cert in TARGETS.items():
        rows = every[every["CERT"] == cert].sort_values("REPDTE")
        targets[name] = {"cert": cert, "quarters": len(rows),
                         "first": str(rows["REPDTE"].min()) if len(rows) else None,
                         "last": str(rows["REPDTE"].max()) if len(rows) else None,
                         "last_4": rows.tail(4).drop(columns=["YEAR"]).to_dict("records")}
    summary = {"fields": fields, "skipped_fields": skipped, "quarters": len(quarters), "rows": len(every),
               "banks": int(every["CERT"].nunique()), "banks_per_quarter": counts,
               "percent_filled_by_era": filled, "target_banks": targets}
    (RESULTS / "download_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"\nDone. {len(every):,} rows, {every['CERT'].nunique():,} different banks, {len(quarters)} quarters.")
    print("Summary saved to results/download_summary.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # keep the window readable and leave a note for Claude
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "download_error.txt").write_text(repr(error), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Run it again: quarters already saved are kept. If it keeps failing, tell Claude.")
        sys.exit(1)
