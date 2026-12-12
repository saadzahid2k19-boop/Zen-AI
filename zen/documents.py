"""The documents Zen AI's RAG searches: regulators' own reports on why the 2023-2024 bank failures happened,
plus SVB's last annual report (its own warnings to investors, filed two weeks before it failed).

Each document is downloaded once to data/docs/, turned into text page by page, and cut into short
overlapping passages that remember where they came from (document, page, link) so answers can quote them.
To add a document later: add a line to DOCS and run "Prepare documents.bat" again.
"""
import html
import json
import re
import time

import requests

from zen.config import DATA

DOCS_DIR = DATA / "docs"
CHUNKS_FILE = DOCS_DIR / "chunks.jsonl"
BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/131.0 Safari/537.36"}
SEC = {"User-Agent": "Zen AI student research project zen-ai-project@example.com"}

DOCS = [
    {"id": "fed_svb_review", "title": "Federal Reserve: Review of the Supervision and Regulation of Silicon Valley Bank (April 2023)",
     "bank": "Silicon Valley Bank", "url": "https://www.federalreserve.gov/publications/files/svb-review-20230428.pdf"},
    {"id": "fed_oig_svb", "title": "Federal Reserve OIG: Material Loss Review of Silicon Valley Bank (September 2023)",
     "bank": "Silicon Valley Bank", "url": "https://oig.federalreserve.gov/reports/board-material-loss-review-silicon-valley-bank-sep2023.pdf"},
    {"id": "fdic_signature_review", "title": "FDIC: Supervision of Signature Bank (April 2023)",
     "bank": "Signature Bank", "url": "https://www.fdic.gov/news/press-releases/2023/pr23033a.pdf",
     "also": ["https://archive.fdic.gov/view/fdic/14604/fdic_14604_DS1.pdf"]},
    {"id": "fdic_oig_signature", "title": "FDIC OIG: Material Loss Review of Signature Bank of New York (October 2023)",
     "bank": "Signature Bank", "url": "https://www.fdicoig.gov/sites/default/files/reports/2023-10/EVAL-24-02.pdf"},
    {"id": "fdic_first_republic_review", "title": "FDIC: Supervision of First Republic Bank (September 2023)",
     "bank": "First Republic Bank", "url": "https://www.fdic.gov/news/press-releases/2023/pr23073a.pdf",
     "also": ["https://archive.fdic.gov/view/fdic/14605/fdic_14605_DS1.pdf"]},
    {"id": "fdic_oig_first_republic", "title": "FDIC OIG: Material Loss Review of First Republic Bank (November 2023)",
     "bank": "First Republic Bank", "url": "https://www.fdicoig.gov/sites/default/files/reports/2023-12/EVAL-24-03.pdf",
     "also": ["https://live-fdic.oversight.gov/sites/default/files/reports/2023-12/EVAL-24-03.pdf"]},
    {"id": "fdic_oig_republic_first", "title": "FDIC OIG: Material Loss Review of Republic First Bank (March 2025)",
     "bank": "Republic First Bank",
     "url": "https://www.fdicoig.gov/sites/default/files/reports/2025-03/EVAL-2025-01%20Material%20Loss%20Review%20of%20Republic%20First%20Bank.pdf"},
    {"id": "gao_2023_failures", "title": "GAO: Preliminary Review of Agency Actions Related to March 2023 Bank Failures (April 2023)",
     "bank": "Silicon Valley Bank, Signature Bank", "url": "https://www.gao.gov/assets/820/819616.pdf",
     "also": ["https://www.gao.gov/assets/gao-23-106736.pdf"]},
    {"id": "svb_10k_2022", "title": "SVB Financial Group: 2022 Annual Report (Form 10-K), Risk Factors section (filed February 2023)",
     "bank": "Silicon Valley Bank", "sec_cik": "0000719739", "sec_form": "10-K", "sec_year": "2023"},
]

WORDS_PER_CHUNK = 220
OVERLAP = 40


def _get(url, headers, tries=3):
    for attempt in range(tries):
        try:
            reply = requests.get(url, headers=headers, timeout=90)
            if reply.status_code == 200:
                return reply
            last = f"{reply.status_code}"
        except requests.RequestException as error:
            last = repr(error)
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"couldn't download ({last})")


def sec_filing_url(doc):
    """Finds the main document of a company's annual report on SEC EDGAR."""
    subs = _get(f"https://data.sec.gov/submissions/CIK{doc['sec_cik']}.json", SEC).json()["filings"]["recent"]
    for form, filed, accession, primary in zip(subs["form"], subs["filingDate"], subs["accessionNumber"], subs["primaryDocument"]):
        if form == doc["sec_form"] and filed.startswith(doc["sec_year"]):
            cik = str(int(doc["sec_cik"]))
            return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{primary}"
    raise RuntimeError("annual report not found on EDGAR")


def download(doc):
    """Saves the document to data/docs/ (skipped if already there). Returns the file path."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    if "sec_cik" in doc:
        path = DOCS_DIR / f"{doc['id']}.htm"
        if not path.exists():
            doc["url"] = sec_filing_url(doc)
            path.write_bytes(_get(doc["url"], SEC).content)
        elif "url" not in doc:
            doc["url"] = sec_filing_url(doc)
        return path
    path = DOCS_DIR / f"{doc['id']}.pdf"
    if not path.exists():
        errors = []
        for url in [doc["url"]] + doc.get("also", []):
            try:
                content = _get(url, BROWSER, tries=2).content
            except RuntimeError as error:
                errors.append(str(error))
                continue
            if content[:4] == b"%PDF":  # some sites send a "please wait" web page instead of the PDF
                path.write_bytes(content)
                return path
            errors.append("got a web page, not the PDF")
        raise RuntimeError("; ".join(errors))
    return path


def _clean(text):
    text = text.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # words split across lines
    return re.sub(r"\s+", " ", text).strip()


def pdf_pages(path):
    from pypdf import PdfReader
    return [_clean(page.extract_text() or "") for page in PdfReader(str(path)).pages]


def risk_factors_pages(path):
    """The 10-K's 'Item 1A. Risk Factors' section as text, in ~600-word 'pages' (web pages have no page numbers)."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", raw)
    text = _clean(html.unescape(re.sub(r"<[^>]+>", " ", raw)))
    starts = [m.start() for m in re.finditer(r"(?i)item\s*1a\.?\s*risk\s*factors", text)]
    if starts:
        start = starts[1] if len(starts) > 1 else starts[0]  # the first match is usually the table of contents
        end = re.search(r"(?i)item\s*1b\.?\s*unresolved", text[start + 100:])
        text = text[start:start + 100 + end.start()] if end else text[start:]
    words = text.split()
    return [" ".join(words[i:i + 600]) for i in range(0, len(words), 600)]


def chunk_pages(doc, pages):
    """Cuts each page into overlapping passages of about WORDS_PER_CHUNK words."""
    chunks = []
    for page_no, text in enumerate(pages, 1):
        words = text.split()
        if len(words) < 25:  # blank or near-blank pages (covers, dividers)
            continue
        step = WORDS_PER_CHUNK - OVERLAP
        for i in range(0, max(len(words) - OVERLAP, 1), step):
            piece = words[i:i + WORDS_PER_CHUNK]
            if len(piece) < 25 and i > 0:
                continue
            chunks.append({"id": f"{doc['id']}:{page_no}:{i // step}", "doc_id": doc["id"], "title": doc["title"],
                           "bank": doc["bank"], "page": page_no, "url": doc.get("url", ""), "text": " ".join(piece)})
    return chunks


def load_chunks():
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
