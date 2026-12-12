"""Stage 1 data check: what can we get from the FDIC, and what exactly is in it?

1. Downloads the FDIC's official field definitions (what each column means)
2. Downloads the full list of failed banks (every failure the FDIC has on record)
3. Finds Silicon Valley Bank, Signature Bank and First Republic Bank
4. Downloads SVB's last 8 quarters with every field, to see what a bank's quarterly numbers look like
5. Checks which warning-sign fields exist, and counts how many banks report each quarter

Everything goes to data/fdic/, and a summary to results/data_check.json for Claude to read.
Takes a few minutes. Run:  python check_data.py   (or double-click "Check data.bat")
"""
import json
import re
import sys

import pandas as pd

from zen import fdic
from zen.config import DATA, RESULTS

OUT = DATA / "fdic"
DEFINITIONS = {"failure_properties.yaml": "failures", "risview_properties.yaml": "financials",
               "institution_properties.yaml": "institutions"}
# Warning-sign fields we hope to use (to be confirmed against the definitions)
WANTED = {
    "ASSET": "total assets", "DEP": "total deposits", "EQ": "equity", "NETINC": "net income", "ROA": "return on assets",
    "NIMY": "net interest margin", "LNLSNET": "net loans", "NTLNLSR": "net charge-off rate", "NCLNLSR": "noncurrent loans rate",
    "P3ASSET": "loans 30-89 days late", "P9ASSET": "loans 90+ days late", "NAASSET": "nonaccrual loans",
    "RBC1AAJ": "leverage (tier 1) ratio", "RBCRWAJ": "total risk-based capital ratio", "BRO": "brokered deposits",
    "LNRE": "real estate loans", "LNRECONS": "construction loans", "LNREMULT": "multifamily loans", "LNCI": "business loans",
    "SC": "securities", "SCHA": "held-to-maturity securities", "SCAF": "available-for-sale securities",
    "DEPUNA": "estimated uninsured deposits", "ELNATR": "provision for loan losses", "CHBAL": "cash and balances due",
}
SEARCH_WORDS = ["uninsured", "unrealized", "brokered", "leverage", "held-to-maturity", "available-for-sale",
                "noncurrent", "charge-off", "fair value", "core deposits", "large time deposits"]
TARGETS = {"svb": "Silicon Valley Bank", "signature": "Signature Bank", "first_republic": "First Republic Bank"}


def definitions(path):
    """{field: title + description} from one of the FDIC's YAML definition files."""
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    properties = data.get("properties", data)
    if "data" in properties and isinstance(properties["data"], dict):
        properties = properties["data"].get("properties", properties)
    out = {}
    for field, spec in properties.items():
        if isinstance(spec, dict):
            out[field] = " | ".join(str(spec.get(k, "")) for k in ("title", "description") if spec.get(k))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    report = {}

    print("1. Field definitions")
    defs, report["definition_urls"] = {}, {}
    for name, label in DEFINITIONS.items():
        path, defs[label] = OUT / name, {}
        for url in (f"{fdic.BASE}/docs/{name}", f"{fdic.BASE}/{name}", f"https://banks.data.fdic.gov/docs/{name}"):
            try:  # the FDIC has moved these files before, so try the likely places
                size = fdic.download(url, path)
                defs[label] = definitions(path)
                report["definition_urls"][label] = url
                print(f"   {label}: {len(defs[label])} fields ({size / 1024:.0f} KB)")
                break
            except Exception:
                continue
        else:
            print(f"   {label}: definitions not found (carrying on: the data itself shows the field names)")
    for url in (f"{fdic.BASE}/docs/All%20Financial%20Reports.xlsx", f"{fdic.BASE}/All%20Financial%20Reports.xlsx"):
        try:
            fdic.download(url, OUT / "All Financial Reports.xlsx")
            report["definition_urls"]["spreadsheet"] = url
            break
        except Exception:
            continue
    report["definition_counts"] = {k: len(v) for k, v in defs.items()}
    financial_defs = defs["financials"]
    report["wanted_fields"] = {f: {"meaning": m, "defined": f in financial_defs if financial_defs else None,
                                   "fdic_title": financial_defs.get(f, "")[:160]}
                               for f, m in WANTED.items()}
    report["search_hits"] = {word: [f"{f}: {d[:140]}" for f, d in financial_defs.items() if word in d.lower()][:25]
                             for word in SEARCH_WORDS}

    print("2. Failed banks")
    failures = pd.DataFrame(fdic.rows("failures", sort_by="FAILDATE", sort_order="DESC"))
    failures.to_csv(OUT / "failures.csv", index=False)
    dates = pd.to_datetime(failures.get("FAILDATE"), errors="coerce")
    report["failures"] = {"rows": len(failures), "columns": list(failures.columns),
                          "since_2000": int((dates >= "2000-01-01").sum()), "first": str(dates.min()),
                          "latest": str(dates.max()),
                          "by_year_since_2000": {int(y): int(n) for y, n in dates[dates >= "2000-01-01"].dt.year.value_counts().sort_index().items()},
                          "example": failures.head(3).astype(str).to_dict("records")}
    print(f"   {len(failures)} failures on record, {report['failures']['since_2000']} since 2000, "
          f"latest {report['failures']['latest'][:10]}")

    print("3. SVB, Signature and First Republic")
    report["targets"] = {}
    for key, name in TARGETS.items():
        found = [r for r in fdic.rows("institutions", filters=f'NAME:"{name}"',
                                      fields="CERT,NAME,CITY,STNAME,ACTIVE,ASSET,DATEUPDT,ENDEFYMD")]
        found += [r for r in failures.astype(str).to_dict("records") if name.lower() in r.get("NAME", "").lower()]
        report["targets"][key] = found[:6]
        print(f"   {name}: {len(found)} matches")

    print("4. SVB's last 8 quarters, every field")
    svb_cert = next((str(r.get("CERT")) for r in report["targets"]["svb"] if str(r.get("CERT", "")).isdigit()), "24735")
    quarters = fdic.rows("financials", filters=f"CERT:{svb_cert}", sort_by="REPDTE", sort_order="DESC", limit=8)[:8]
    (OUT / "svb_sample.json").write_text(json.dumps(quarters, indent=1), encoding="utf-8")
    fields = sorted(set().union(*(q.keys() for q in quarters))) if quarters else []
    report["svb_sample"] = {"cert": svb_cert, "quarters": [q.get("REPDTE") for q in quarters], "field_count": len(fields),
                            "wanted_present": {f: (quarters[0].get(f) if quarters else None) for f in WANTED},
                            "fields_matching": [f for f in fields if re.search(r"UN|BRO|SC|RBC|DEP", f)][:120]}
    print(f"   CERT {svb_cert}: {len(quarters)} quarters, {len(fields)} fields each")

    print("5. How many banks report each quarter")
    report["banks_per_quarter"] = {}
    for date in ("20001231", "20101231", "20221231"):
        reply = fdic.get("financials", filters=f"REPDTE:{date}", fields="CERT", limit=1)
        report["banks_per_quarter"][date] = reply.get("meta", {}).get("total")
        print(f"   {date[:4]} Q4: {report['banks_per_quarter'][date]} banks")

    (RESULTS / "data_check.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print("\nDone. Tell Claude it has finished.")


if __name__ == "__main__":
    try:
        main()
    except Exception as problem:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "data_check_error.txt").write_text(f"{type(problem).__name__}: {problem}", encoding="utf-8")
        print(f"\nSomething went wrong: {type(problem).__name__}: {str(problem)[:400]}\nSend Claude a screenshot.")
        sys.exit(1)
