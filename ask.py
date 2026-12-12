"""Ask the documents a question yourself, in this window. Answers come with their sources.
Run:  python ask.py   (or double-click "Ask documents.bat"). Press Enter on an empty line to quit.
"""
import textwrap

from zen import gemini
from zen.rag import answer
from zen.search import Search


def main():
    print("Loading the search...")
    search = Search()
    print("\nAsk anything about the SVB, Signature, First Republic or Republic First failures.")
    while True:
        question = input("\nYour question: ").strip()
        if not question:
            break
        try:
            r = answer(question, search)
        except gemini.GeminiError as error:
            print(f"\n{error}")
            continue
        print("\n" + textwrap.fill(r["answer"], 100))
        if r["sources"]:
            print("\nSources:")
            for s in r["sources"]:
                print(f"  [{s['n']}] {s['title']}, page {s['page']}")
        print(f"\n({r['seconds_total']}s, {r['model']})")


if __name__ == "__main__":
    main()
