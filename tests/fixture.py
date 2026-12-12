"""Made-up banks for the tests: 80 ordinary banks, some that fail the 2008 way (bad loans, thin capital),
and three named ones that look like 2023's SVB, Signature and First Republic. Plus a few document passages."""
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

SVB, SIGNATURE, FIRST_REPUBLIC = 24735, 57053, 59017


def quarters(first=2006, last=date(2024, 9, 30)):
    out = []
    for y in range(first, last.year + 1):
        for m, d in ((3, 31), (6, 30), (9, 30), (12, 31)):
            if date(y, m, d) <= last:
                out.append(int(f"{y}{m:02d}{d:02d}"))
    return out


def bank_row(cert, name, q, rng, assets, troubled=False, runnable=False):
    a = assets * (1 + 0.01 * rng.normal())
    row = dict(CERT=cert, REPDTE=q, NAME=name, STNAME="California" if cert % 2 else "Texas", ASSET=a, DEP=a * 0.82,
               EQ=a * (0.04 if troubled else 0.10), NETINC=a * (-0.01 if troubled else 0.003), ROA=-1.5 if troubled else 1.0,
               ROE=8.0, NIMY=3.2, INTEXPY=1.0, EQV=4.0 if troubled else 10.0, ELNATR=a * 0.002, LNLSNET=a * 0.6,
               LNLSDEPR=75.0, NTLNLSR=2.5 if troubled else 0.2, NCLNLSR=7.0 if troubled else 0.8, P3ASSET=a * 0.01,
               P9ASSET=a * 0.004, NAASSET=a * (0.04 if troubled else 0.005), LNRE=a * 0.4, LNRECONS=a * (0.2 if troubled else 0.04),
               LNREMULT=a * 0.02, LNCI=a * 0.1, RBC1AAJ=5.0 if troubled else 10.0, RBCRWAJ=8.0 if troubled else 14.0,
               BRO=a * (0.2 if troubled else 0.02), COREDEP=a * 0.6, DEPUNINS=a * 0.82 * (0.88 if runnable else 0.25),
               DEPUNA=np.nan, CHBAL=a * 0.05, SC=a * (0.55 if runnable else 0.2),
               SCHA=a * (0.4 if runnable else 0.1), SCHF=a * (0.4 if runnable else 0.1) * (0.85 if runnable else 0.98),
               SCAA=a * 0.1, SCAF=a * 0.1 * (0.92 if runnable else 0.99))
    return row


def make_fixture(root):
    from zen.config import DATA, MODELS
    from zen.documents import DOCS
    from zen.features import FEATURES, add_labels, build, load_failures
    import build_app_data

    rng = np.random.default_rng(7)
    qs = quarters()
    failures = {}
    rows = []
    for n in range(80):
        cert = 1000 + n
        fails = n % 8 == 0  # ten banks fail the classic way
        fail_q = qs[12 + n % 40] if fails else None
        for q in qs:
            if fail_q and q >= fail_q:
                break
            troubled = bool(fail_q) and fail_q - q < 30000
            rows.append(bank_row(cert, f"Community Bank {n}", q, rng, 2e5 * (1 + n), troubled=troubled))
        if fail_q:
            failures[cert] = int((pd.Timestamp(str(fail_q)) + pd.Timedelta(days=15)).strftime("%Y%m%d"))
    for cert, name, fail in ((SVB, "Silicon Valley Bank", 20230310), (SIGNATURE, "Signature Bank", 20230312),
                             (FIRST_REPUBLIC, "First Republic Bank", 20230501)):
        for q in qs:
            if q >= fail:
                break
            rows.append(bank_row(cert, name, q, rng, 1.5e8, runnable=q >= 20220101))
        failures[cert] = fail
    raw = pd.DataFrame(rows)

    (DATA / "fdic").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"CERT": f"{c}.0", "FAILDATE": f"{int(str(d)[4:6])}/{int(str(d)[6:8])}/{str(d)[:4]}", "RESTYPE": "FAILURE",
                   "NAME": "x"} for c, d in failures.items()]).to_csv(DATA / "fdic" / "failures.csv", index=False)
    fail_dates = load_failures(DATA / "fdic" / "failures.csv")

    df = add_labels(build(raw), fail_dates)
    train = df[df["REPDTE"] <= 20121231]
    model = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(train[list(FEATURES)], train["FAILED_SOON"])
    MODELS.mkdir(parents=True, exist_ok=True)
    saved = {"model": model, "features": list(FEATURES)}
    joblib.dump(saved, MODELS / "stronger_model.joblib")
    build_app_data.make(raw, fail_dates, saved, DATA / "app")

    docs = DATA / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    by_id = {d["id"]: d for d in DOCS}
    passages = [
        ("fdic_signature_review", 3, "The root cause of Signature Bank's failure was poor management. The board and "
         "management pursued rapid, unrestrained growth without adequate risk management practices."),
        ("fdic_oig_signature", 3, "We reviewed the FDIC's supervision of Signature Bank and the report contains"),
        ("fdic_oig_signature", 3, "six recommendations to improve the FDIC's supervision of liquidity risk."),
        ("fed_oig_svb", 15, "On March 9, 2023, SVB customers withdrew $42 billion in deposits from the bank."),
        ("fed_svb_review", 2, "Over 94 percent of SVB's deposits were uninsured at the end of 2022."),
        ("svb_10k_2022", 9, "Liquidity risk could impair our ability to fund operations and jeopardize our financial "
         "condition. Our deposits are concentrated in technology and life science companies."),
        ("gao_2023_failures", 1, "Risky business strategies along with weak liquidity and risk management contributed."),
    ]
    with (docs / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for n, (doc, page, text) in enumerate(passages):
            d = by_id[doc]
            f.write(json.dumps({"id": f"{doc}:{page}:{n}", "doc_id": doc, "title": d["title"], "bank": d["bank"],
                                "page": page, "url": d.get("url", ""), "text": text}) + "\n")
