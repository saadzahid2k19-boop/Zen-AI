"""Stage 3, step 2: testing the document search and the answers.

The questions are in evals/rag_questions.json. Each answerable one says which documents hold the answer and
a phrase the right passage contains, so it can be checked automatically. Five questions are deliberately
NOT in the documents (Bitcoin's price, JPMorgan's CEO...): the right answer is "Not covered".

Part 1, search (no Gemini, free and instant): for keywords only, meaning only, hybrid and hybrid + rerank, is the right
passage 1st? in the top 3? in the top 6 (what Gemini gets to see)?
Part 2, answers (Gemini): does the answer contain the key fact, cite a passage from the right document,
and say "Not covered" when it should (and only then)?

Results go to results/rag_eval.json.
Run:  python run_rag_evals.py            (everything)
      python run_rag_evals.py --search   (part 1 only, no Gemini)
      python run_rag_evals.py --failed   (redo only the answers that failed or didn't run last time)
"""
import json
import re
import sys
import time

from zen import gemini
from zen.config import RESULTS, ROOT, gemini_key
from zen.rag import answer
from zen.search import Search

QUESTIONS = ROOT / "evals" / "rag_questions.json"
OUT = RESULTS / "rag_eval.json"
METHODS = ["keywords", "meaning", "hybrid", "rerank"]


def right_passage(chunk, q):
    return chunk["doc_id"] in q["docs"] and re.search(q["find"], chunk["text"], re.I) is not None


def search_tests(search, questions):
    out = {}
    answerable = [q for q in questions if not q.get("not_covered")]
    for method in METHODS:
        ranks = {}
        for q in answerable:
            found = search.find(q["question"], k=10, method=method)
            ranks[q["id"]] = next((n for n, c in enumerate(found, 1) if right_passage(c, q)), None)
        n = len(answerable)
        out[method] = {
            "first": sum(r == 1 for r in ranks.values()),
            "top_3": sum(r is not None and r <= 3 for r in ranks.values()),
            "top_6": sum(r is not None and r <= 6 for r in ranks.values()),
            "questions": n,
            "mrr": round(sum(1 / r for r in ranks.values() if r) / n, 3),
            "ranks": ranks,
        }
        print(f"   {method:9} right passage 1st: {out[method]['first']}/{n}, top 3: {out[method]['top_3']}/{n}, "
              f"top 6: {out[method]['top_6']}/{n}")
    return out


def judge(q, result):
    """Pass/fail, with the reasons, checked by code (no AI judging the AI)."""
    problems = []
    if q.get("not_covered"):
        if not result["not_covered"]:
            problems.append("should have said Not covered")
    else:
        if result["not_covered"]:
            problems.append("said Not covered but the answer is in the documents")
        for pattern in q["mention"]:
            if not re.search(pattern, result["answer"], re.I):
                problems.append(f"answer is missing '{pattern}'")
        if not any(s["doc_id"] in q["docs"] for s in result["sources"]):
            problems.append("didn't cite the right document")
    return problems


def ask_with_patience(q, search):
    """Gemini's free limit is per minute as well as per day: wait and retry when it's hit."""
    for attempt in range(3):
        try:
            return answer(q["question"], search)
        except gemini.GeminiError as error:
            if "free limit" in str(error) and attempt < 2:
                print("      free limit reached, waiting 65 seconds...")
                time.sleep(65)
                continue
            raise


def answer_tests(search, questions, previous=None):
    results = dict(previous or {})
    limit_failures = 0
    for i, q in enumerate(questions, 1):
        if previous is not None and results.get(q["id"], {}).get("passed"):
            continue  # --failed: keep the ones that already passed
        try:
            r = ask_with_patience(q, search)
        except gemini.GeminiError as error:
            results[q["id"]] = {"question": q["question"], "passed": False, "error": str(error),
                                "gemini_attempts": list(gemini.last_calls)}
            print(f"   {i:2}. {q['id']:24} ERROR: {str(error)[:80]}")
            limit_failures = limit_failures + 1 if "free limit" in str(error) else 0
            if limit_failures >= 2:
                print("   Gemini's free limit is used up for now. Stopping; run with --failed later to finish.")
                break
            continue
        limit_failures = 0
        problems = judge(q, r)
        results[q["id"]] = {"question": q["question"], "passed": not problems, "problems": problems,
                            "answer": r["answer"], "sources": r["sources"], "seconds": r["seconds_total"],
                            "model": r["model"], "expected_not_covered": bool(q.get("not_covered"))}
        print(f"   {i:2}. {q['id']:24} {'pass' if not problems else 'FAIL: ' + '; '.join(problems)}  ({r['seconds_total']}s)")
        time.sleep(4)  # stay under the per-minute limit
    return results


def main():
    RESULTS.mkdir(exist_ok=True)
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    only_search, failed_only = "--search" in sys.argv, "--failed" in sys.argv
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    print("Loading the search (first time: downloads a small AI model, about 130 MB)...")
    search = Search()

    report = dict(old)
    if not failed_only:
        print("\nPart 1: search")
        report["search"] = search_tests(search, questions)
    if not only_search and not gemini_key():
        print("\nPart 2 skipped: no Gemini key yet. Paste your key between the quotes after \"gemini_api_key\" "
              "in config.json (in the Zen-Ai folder), save, and run this again.")
        only_search = True
    if not only_search:
        print("\nPart 2: answers (Gemini)")
        previous = old.get("answers", {}).get("details") if failed_only else None
        if not failed_only and "answers" in old:  # keep the last run's score to compare against
            report["previous_answers"] = {k: v for k, v in old["answers"].items() if k != "details"}
        details = answer_tests(search, questions, previous)
        ran = [d for d in details.values() if "error" not in d]
        answerable = [d for d in ran if not d["expected_not_covered"]]
        out_of_scope = [d for d in ran if d["expected_not_covered"]]
        report["answers"] = {
            "passed": sum(d["passed"] for d in details.values()), "questions": len(questions),
            "answerable_passed": f"{sum(d['passed'] for d in answerable)}/{len(answerable)}",
            "not_covered_passed": f"{sum(d['passed'] for d in out_of_scope)}/{len(out_of_scope)}",
            "errors": sum("error" in d for d in details.values()),
            "search_method": "rerank (hybrid top 30, re-ordered by a cross-encoder), each passage + the next one",
            "average_seconds": round(sum(d["seconds"] for d in ran) / len(ran), 1) if ran else None,
            "details": details,
        }
        a = report["answers"]
        print(f"\n   Passed {a['passed']}/{a['questions']} (answerable {a['answerable_passed']}, "
              f"not covered {a['not_covered_passed']}, errors {a['errors']})")
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone. Results saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "rag_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/rag_error.txt")
        sys.exit(1)
