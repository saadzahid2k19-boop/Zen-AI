"""Chat with Zen AI's assistant in this window. Press Enter on an empty line to quit.
Run:  python ask_assistant.py   (or double-click "Ask assistant.bat")
"""
import textwrap

from zen import gemini
from zen.assistant import TOOL_LABELS, Assistant


def main():
    print("Loading the bank data and the search...")
    assistant = Assistant()
    print("\nAsk about any US bank's risk, the watch list, or why SVB, Signature, First Republic and Republic First failed.")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            break
        try:
            answer = assistant.ask(question, on_tool=lambda name, args: print(f"   ({TOOL_LABELS.get(name, name)}...)"))
        except gemini.GeminiError as error:
            print(f"\n{error}")
            continue
        plain = answer.replace("**", "").replace("### ", "")  # the app shows bold and headings; this window can't
        print("\nZen AI: " + "\n".join(textwrap.fill(line, 100) for line in plain.splitlines()))
        for s in assistant.sources():
            print(f"   source: {s['title']}, page {s['page']}")
        print(f"   ({assistant.seconds}s)")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        from zen.config import RESULTS
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "chat_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("\nSomething went wrong:", error)
        print("Tell Claude: the details are in results/chat_error.txt")
