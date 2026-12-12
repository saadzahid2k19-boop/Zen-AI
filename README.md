# Zen AI

**An early-warning system for US banks, built after Silicon Valley Bank's collapse.** Zen AI scores every US bank
every quarter from its public reports to the FDIC, explains what drives each score, and answers questions about
why banks failed from the regulators' own reports, with page-level citations.

It gives every bank two scores, because the 2023 failures showed that one isn't enough:

- **Classic failure risk:** a machine-learning model trained on the 2000-2012 failures (bad loans, thin capital).
- **Bank-run risk:** a points check for what sank SVB, Signature and First Republic (uninsured deposits, hidden bond
  losses, too little cash, deposits leaving).

**Live demo:** [zen-ai-banking.streamlit.app](https://zen-ai-banking.streamlit.app/) (60 AI answers a day; bank scores, charts and the watch list always work. If it has been asleep, it takes a minute to wake up)

> Screening scores from public data, not predictions that any bank will fail, and not financial advice.

![Silicon Valley Bank in December 2022: classic risk not flagged, bank-run risk High](screenshots/bank.png)

## Results

| What was tested | Result |
|---|---|
| Classic model on **2015-2024**, years it never saw (trained on 2000-2012 only) | Put **26 of 33** failed banks in the riskiest 1% in their last report, **19 of 30** about a year ahead. ROC AUC 0.867 (rule of thumb 0.858, logistic regression 0.862) |
| Classic model on SVB, Signature, First Republic (December 2022) | **Missed all three**: riskier than only 36%, 43% and 47% of banks. It learned from failures caused by bad loans and thin capital, and they had neither |
| Bank-run check on the same three | SVB **High** from March 2022, a year before it failed; Signature **High** in December 2022; First Republic **Elevated** |
| Bank-run check, fair tests (it was designed after SVB) | Caught **Republic First** (failed April 2024, hidden losses 4x its equity). Banks rated High before 2023 failed **3x** as often as average (1.9% vs 0.66%) |
| Document answers (33 questions with known answers, checked by code) | **30 of 33**; all 5 questions outside the documents correctly answered "not covered", **0** made-up answers |
| Search: right passage in the top 6 / ranked 1st (28 questions) | keywords 19 / 12, meaning 18 / 9, hybrid 22 / 11, **hybrid + reranking 24 / 17** |
| Assistant (13 questions, checked by code: right tools, key facts, no predictions or advice) | **12 of 13** on the first run (the miss was the check itself, fixed), about 12 s per answer on Gemini 3.1 Flash Lite |

Data: **755,607** quarterly reports from **11,799** banks, March 2000 to September 2026 (FDIC BankFind API), and the
FDIC's list of **597** bank failures since 2000.

## What it does

**Look up any bank.** Both scores for any quarter since 2018, the warning signs that push the classic score up most
(each sign is reset to the typical bank's value and the model re-run: the bigger the drop, the more it matters),
every sign next to the typical bank's, a chart over time, and the past failures whose last report looked most alike.

**Watch list.** The riskiest banks right now by either score, by state or size.

**Assistant.** Ask in plain English ("How risky did SVB look at the end of 2022?", "Which banks in Texas look
riskiest?", "Why did Signature fail?"). Gemini answers by calling seven tools on the real data and documents, so
every number comes from the data and every quote from a report, and the app shows what it looked up.

**Ask the reports.** Answers only from nine official documents: the Federal Reserve's review of SVB, the FDIC's
reviews of Signature and First Republic, the inspectors general's reviews of all four 2023-2024 failures, GAO's
review, and SVB's last annual report (warning its own investors two weeks before it failed).

| | |
|---|---|
| ![Scores over time](screenshots/history.png) | ![Watch list](screenshots/watch.png) |
| ![Assistant answering from the FDIC's report](screenshots/assistant.png) | ![Monitoring](screenshots/monitoring.png) |

**Monitoring.** Every API request and Gemini call is logged: answer times (typical and slowest 5%), errors, which
models answered, tokens used, which tools the assistant picks.

## How it works

```
FDIC API (2000-2026) ──> 30 warning signs per bank-quarter ──> classic model (gradient boosted trees)
                                                          └──> bank-run points check
Regulators' PDFs + SVB 10-K ──> 1,440 passages ──> keyword (BM25) + meaning (bge-small) search ──> reranker
                                                                                                       │
Streamlit app ──HTTP──> FastAPI backend ──> assistant (Gemini + 7 tools) ───────────────────────────────┘
```

1. **Data** (`download_data.py`): every bank's quarterly numbers from the FDIC, one file per quarter, safe to stop
   and restart. The FDIC only sends 161 default columns, so the 37 needed are named explicitly.
2. **Warning signs** (`zen/features.py`): 30 ratios so big and small banks compare fairly: capital, profit, bad and
   late loans, real-estate and construction lending, brokered and uninsured deposits, hidden bond losses
   (held-to-maturity and available-for-sale bonds at cost minus market value, as a share of equity), growth.
3. **Classic model** (`train_model.py`): label = "failed within 2 years of this report". Trained on 2000-2012,
   tested on 2015-2024; 2013-2014 left out so no training answer reaches into the test years. Compared against a
   rule of thumb and logistic regression.
4. **Bank-run check** (`zen/bank_run.py`): four signs, 0-2 points each; High = 5+ of 8. A points system, not a
   model, because only a handful of banks have ever failed this way.
5. **RAG** (`zen/search.py`, `zen/rag.py`): passages of about 220 words (40-word overlap) that remember their
   document and page. Hybrid search merges BM25 and embeddings with reciprocal rank fusion, then a cross-encoder
   re-orders the top 30. Gemini gets the best 6 (each with the passage after it) and must cite them or say "not
   covered".
6. **Assistant** (`zen/assistant.py`): Gemini function calling over seven tools; strict rules (numbers only from
   tools, no predictions, no "move your money" advice).
7. **Serving**: FastAPI backend (`api.py`, interactive docs at `/docs`), Streamlit front end (`app.py`) that only
   talks to the API, one Docker image for both, GitHub Actions running the tests and building the image on every push.
   The online demo runs on Streamlit Community Cloud, where the API starts inside the app (`ZEN_START_API=1`).

## Honest limits

- **Hindsight.** The bank-run check was designed knowing what happened to SVB; flagging SVB proves little. The fair
  tests (Republic First, the pre-2023 failure rate) are the ones that count.
- **False alarms.** About 57 banks a quarter land in the classic model's riskiest 1%; around 4 of them fail. The
  bank-run check flags trust banks and other specialists that hold lots of uninsured deposits by design.
- **Rare events.** 33 failures in the test years is a small number; the results could move a lot with a few more.
- **Lag.** Reports come out about two months after each quarter ends, and a bank run can take two days.
- **Three document questions still fail** (each by saying "not covered", not by guessing); tuning further against
  the same questions would only fit the test.
- **Uninsured deposits** differ by source: the Fed's report says 94% for SVB, the bank's FDIC report gives 86%.

## Run it yourself

Windows, Python 3.12+, a free Gemini key from [aistudio.google.com](https://aistudio.google.com).

1. `setup.bat`, then put your key in `config.json`.
2. `Start Zen AI.bat` (the app data and search index are included, so this works straight away).

Rebuild everything from scratch: `Check data.bat` → `Download data.bat` → `Train model.bat` → `Bank run check.bat` →
`Prepare documents.bat` → `Test documents search.bat` → `Build app data.bat` → `Test assistant.bat`.

With Docker: `docker build -t zen-ai .` then `docker run -p 7860:7860 -e GEMINI_API_KEY=your-key zen-ai`.
Tests: `pip install -r requirements-test.txt` then `pytest` (small made-up data, no key needed).

## Built with

Python, pandas, scikit-learn, sentence-transformers (bge-small-en-v1.5, ms-marco MiniLM cross-encoder), Google
Gemini (free tier), FastAPI, Streamlit, Docker, GitHub Actions, Streamlit Community Cloud. Data: FDIC BankFind Suite API,
SEC EDGAR, Federal Reserve, FDIC, FDIC OIG, Fed OIG and GAO reports.

## License

MIT
