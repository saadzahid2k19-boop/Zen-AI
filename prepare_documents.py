"""Stage 3, step 1: download the documents and cut them into passages.

Downloads each document in zen/documents.py to data/docs/, turns it into text, cuts it into passages and
saves them all to data/docs/chunks.jsonl. A summary (pages, passages, a sample from each document)
goes to results/documents_summary.json for Claude to read.

If a website refuses the download, open the link in your browser, save the PDF into data\\docs\\ with the
name the window shows (for example fed_svb_review.pdf), and run this again.
Run:  python prepare_documents.py   (or double-click "Prepare documents.bat")
"""
import json
import sys

from zen.config import RESULTS
from zen.documents import CHUNKS_FILE, DOCS, DOCS_DIR, chunk_pages, download, pdf_pages, risk_factors_pages


def main():
    RESULTS.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    every, summary, problems = [], {}, {}
    for doc in DOCS:
        print(f"- {doc['title'][:90]}")
        try:
            path = download(doc)
            pages = risk_factors_pages(path) if path.suffix == ".htm" else pdf_pages(path)
        except Exception as error:
            problems[doc["id"]] = {"error": str(error), "link": doc.get("url", "SEC EDGAR"),
                                   "save_as": f"data\\docs\\{doc['id']}{'.htm' if 'sec_cik' in doc else '.pdf'}"}
            print(f"    couldn't get it: {error}")
            continue
        chunks = chunk_pages(doc, pages)
        every += chunks
        words = sum(len(p.split()) for p in pages)
        summary[doc["id"]] = {"title": doc["title"], "url": doc.get("url"), "pages": len(pages), "words": words,
                              "passages": len(chunks), "empty_pages": sum(1 for p in pages if len(p.split()) < 25),
                              "sample": chunks[len(chunks) // 3]["text"][:600] if chunks else None}
        print(f"    {len(pages)} pages, {words:,} words, {len(chunks)} passages")

    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for chunk in every:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    report = {"documents": summary, "problems": problems, "total_passages": len(every)}
    (RESULTS / "documents_summary.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\n{len(summary)} of {len(DOCS)} documents ready, {len(every):,} passages saved to data/docs/chunks.jsonl")
    if problems:
        print("\nThese didn't download. Open each link in your browser and save the file with the name shown:")
        for p in problems.values():
            print(f"  {p['link']}\n     save as: {p['save_as']}")
    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "documents_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/documents_error.txt")
        sys.exit(1)
