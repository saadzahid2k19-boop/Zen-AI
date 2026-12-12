"""Answering questions from the documents, with sources (RAG: retrieval-augmented generation).

1. Search finds the 6 most relevant passages (zen/search.py), each with the passage that follows it
2. Gemini gets the question plus those passages, numbered [1]-[6], and must answer from them only,
   putting the passage number after each fact, or say "Not covered" if they don't hold the answer
3. The answer comes back with the passages it actually cited, so every claim can be checked
"""
import re
import time

from zen import gemini

SYSTEM = """You answer questions about US bank failures using ONLY the numbered passages you are given.
They come from regulators' reports (Federal Reserve, FDIC, their inspectors general, GAO) and SVB's 2022
annual report.

Rules:
- Use only facts stated in the passages. Never add facts from your own knowledge, even well-known ones.
- After every sentence that states a fact, put the number of the passage it came from, like [2] or [1][4].
- If the passages don't contain the answer, reply with exactly: "Not covered: the documents don't answer this."
  followed by one sentence on what they do cover that comes closest, if anything.
- If the passages only partly answer, answer that part and say what is missing.
- Be concise: 2-6 sentences. Plain English. Keep numbers exactly as written in the passages.
- If sources disagree or measure something differently (e.g. % of deposits vs % of assets), say so."""


def build_prompt(question, passages):
    blocks = [f"[{n}] {p['title']}, page {p['page']}:\n{p['text']}" for n, p in enumerate(passages, 1)]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer(question, search, k=6, method="rerank", bank=None):
    started = time.time()
    passages = [search.with_next(p) for p in search.find(question, k=k, method=method, bank=bank)]
    found = time.time()
    reply = gemini.generate([{"role": "user", "parts": [{"text": build_prompt(question, passages)}]}],
                            system=SYSTEM, temperature=0.1)
    text = gemini.text_of(reply).strip()
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(passages)})
    return {
        "question": question,
        "answer": text,
        "not_covered": text.lower().startswith("not covered"),
        "sources": [{"n": n, "title": passages[n - 1]["title"], "page": passages[n - 1]["page"],
                     "url": passages[n - 1]["url"], "doc_id": passages[n - 1]["doc_id"]} for n in cited],
        "passages": passages,
        "seconds_search": round(found - started, 2),
        "seconds_total": round(time.time() - started, 2),
        "model": gemini.model_name(),
        "gemini_calls": list(gemini.last_calls),
    }
