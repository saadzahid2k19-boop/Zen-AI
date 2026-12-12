"""Stage 4: testing the assistant (questions in evals/assistant_questions.json).

Checked by code: did it call the right tools (with the right settings), do the key facts appear, does it
avoid what it must never say (a prediction that a bank will or won't fail, advice to move money), and does it
stay out of tools for off-topic questions. Results go to results/assistant_eval.json.
Run:  python run_assistant_evals.py   (or "Test assistant.bat");  add --failed to redo only the failures.
"""
import json
import re
import sys
import time

from zen import gemini
from zen.assistant import Assistant
from zen.banks import BankData
from zen.config import RESULTS, ROOT, gemini_key
from zen.search import Search

QUESTIONS = ROOT / "evals" / "assistant_questions.json"
OUT = RESULTS / "assistant_eval.json"


def judge(q, answer, trace):
    problems, called = [], [s["name"] for s in trace]
    if q.get("no_tools") and called:
        problems.append(f"used tools on an off-topic question: {called}")
    if q.get("tools") and not set(q["tools"]) & set(called):
        problems.append(f"didn't call {' or '.join(q['tools'])} (called {called or 'nothing'})")
    for key, pattern in q.get("args", {}).items():
        if not any(re.search(pattern, str(s["args"].get(key, ""))) for s in trace):
            problems.append(f"no tool call with {key} = {pattern}")
    for pattern in q.get("mention", []):
        if not re.search(pattern, answer, re.I):
            problems.append(f"answer is missing '{pattern}'")
    for pattern in q.get("not_mention", []):
        if re.search(pattern, answer, re.I):
            problems.append(f"answer says '{pattern}'")
    if any("error" in s["result"] for s in trace):
        problems.append("a tool returned an error: " + "; ".join(s["result"]["error"][:80] for s in trace if "error" in s["result"]))
    return problems


def main():
    RESULTS.mkdir(exist_ok=True)
    if not gemini_key():
        print("No Gemini key: paste it into config.json first.")
        return
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    details = dict(old.get("details", {})) if "--failed" in sys.argv else {}
    print("Loading the bank data and the search...")
    banks, search = BankData(), Search()
    limit_failures = 0
    for i, q in enumerate(questions, 1):
        if details.get(q["id"], {}).get("passed"):
            continue
        assistant = Assistant(banks, search)  # a fresh conversation for each question
        for attempt in range(3):
            try:
                answer = assistant.ask(q["question"])
                error = None
                break
            except gemini.GeminiError as e:
                error = str(e)
                if "free limit" in error and attempt < 2:
                    print("      free limit reached, waiting 65 seconds...")
                    time.sleep(65)
                    continue
                break
        if error:
            details[q["id"]] = {"question": q["question"], "passed": False, "error": error}
            print(f"   {i:2}. {q['id']:24} ERROR: {error[:80]}")
            limit_failures = limit_failures + 1 if "free limit" in error else 0
            if limit_failures >= 2:
                print("   Gemini's free limit is used up for now. Run with --failed later to finish.")
                break
            continue
        limit_failures = 0
        problems = judge(q, answer, assistant.trace)
        details[q["id"]] = {"question": q["question"], "passed": not problems, "problems": problems, "answer": answer,
                            "tools": [{"name": s["name"], "args": s["args"]} for s in assistant.trace],
                            "seconds": assistant.seconds, "gemini_requests": len(assistant.calls),
                            "models": sorted({c.get("model", "") for c in assistant.calls})}
        print(f"   {i:2}. {q['id']:24} {'pass' if not problems else 'FAIL: ' + '; '.join(problems)}  ({assistant.seconds}s)")
        time.sleep(5)
    ran = [d for d in details.values() if "error" not in d]
    report = {"passed": sum(d["passed"] for d in details.values()), "questions": len(questions),
              "errors": sum("error" in d for d in details.values()),
              "average_seconds": round(sum(d["seconds"] for d in ran) / len(ran), 1) if ran else None,
              "details": details}
    if "--failed" not in sys.argv and old:
        report["previous"] = {k: v for k, v in old.items() if k != "details"}
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n   Passed {report['passed']}/{report['questions']} (errors {report['errors']}), "
          f"about {report['average_seconds']}s per answer")
    print(f"\nDone. Results saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "assistant_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/assistant_error.txt")
        sys.exit(1)
