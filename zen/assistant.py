"""Zen AI's assistant: Gemini answers questions by calling tools on the real data and documents.

The model never makes up a number or a quote. It picks a tool (find_bank, bank_risk, search_documents...),
this code runs it, sends the result back, and Gemini writes the answer from that result. Every tool call is
kept in `trace`, so the app can show what was looked up and the tests can check it.
"""
import json
import time

from zen import gemini
from zen.banks import BankData
from zen.documents import DOCS
from zen.gemini import generate, text_of
from zen.search import Search

MAX_TOOL_ROUNDS = 6
CHAT_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash"]
CHAT_THINKING = {"thinkingLevel": "minimal"}
CHAT_TIMEOUT = 30
KEEP_TURNS = 6
DOC_IDS = [d["id"] for d in DOCS]

SYSTEM = """You are Zen AI, an early-warning assistant for US banks. You explain how risky a bank looks from its
public quarterly reports to the FDIC, and why US banks failed, from regulators' official reports.
The latest bank data is for {latest}.

You have two scores for every bank:
- Classic failure risk: a model trained on the 2000-2012 failures (mostly bad loans, thin capital), shown as
  "riskier than X% of banks". It caught most classic failures in testing but missed SVB, Signature and First Republic.
- Bank-run risk: a points system (0-8) for SVB-style failures: uninsured deposits, hidden bond losses, cash cover,
  deposits leaving. High = 5+, Elevated = 3-4. It was designed after 2023, so say so if asked how reliable it is.

Rules:
- Every number about a bank comes from the tools. Never guess or use memory for a bank's figures or scores.
- To look at a bank, call find_bank first to get its FDIC number (cert), unless you already have it. If several
  banks match and it's unclear which one, ask (list them with state and size).
- For "why", "how" or "what happened" questions about bank failures, supervision or what regulators found, call
  search_documents and answer only from the passages it returns. Cite them as (title, page). If the passages don't
  answer, say the documents don't cover it. To search just one report, pass its document id: {docs}.
  For what SVB itself told investors, use document "svb_10k_2022".
- Explain the scores in plain English, using main_reasons and the bank-run signs. Compare with the typical bank.
- These are screening scores, not predictions. Never say a bank will fail or is safe, and never give investment
  or deposit advice ("should I move my money"): explain what the numbers show and that FDIC insurance covers up to
  $250,000 per depositor, per bank, per ownership category.
- Only help with US banks, bank risk and bank failures. Politely decline anything else.
- Keep answers short and clear (simple Markdown, short lists). Money as $1.2 billion."""


def _declare(name, description, properties=None, required=()):
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties or {}, "required": list(required)}}


CERT = {"type": "integer", "description": "The bank's FDIC certificate number, from find_bank"}
QUARTER = {"type": "string", "description": "Quarter end, e.g. 2022-12-31 or 'December 2022'. Leave empty for the latest"}
TOOLS = [
    _declare("overview", "Latest quarter: how many banks, how many rated High/Elevated for bank-run risk, how many in "
             "the riskiest 1% for classic risk, recent failures, what the models are."),
    _declare("find_bank", "Find a bank by name (and optionally state). Returns FDIC numbers (cert), state, size, "
             "and whether it failed.",
             {"name": {"type": "string"}, "state": {"type": "string", "description": "US state name, optional"}}, ["name"]),
    _declare("bank_risk", "One bank in one quarter: both scores, the main reasons for the classic score, the bank-run "
             "signs and points, and its warning signs next to the typical bank's.", {"cert": CERT, "quarter": QUARTER}, ["cert"]),
    _declare("bank_history", "One bank's scores and key signs quarter by quarter (default the last 12 quarters).",
             {"cert": CERT, "quarters": {"type": "integer"}}, ["cert"]),
    _declare("similar_failures", "Past failed banks (since 2000) whose last report before failing looked most like this "
             "bank's numbers.", {"cert": CERT, "quarter": QUARTER, "n": {"type": "integer"}}, ["cert"]),
    _declare("watch_list", "The banks with the highest scores in the latest quarter (failed banks left out).",
             {"by": {"type": "string", "enum": ["classic", "bank_run"]},
              "state": {"type": "string"}, "limit": {"type": "integer"},
              "min_assets_billion": {"type": "number", "description": "Only banks at least this big"}}),
    _declare("search_documents", "Search regulators' reports on the 2023-2024 failures (SVB, Signature, First Republic, "
             "Republic First), GAO's review, and SVB's 2022 annual report. Returns passages with title and page.",
             {"query": {"type": "string", "description": "What to look for, in plain words"},
              "document": {"type": "string", "enum": DOC_IDS, "description": "Only search this document (optional)"}},
             ["query"]),
]
TOOL_LABELS = {"overview": "Looking at the latest quarter", "find_bank": "Finding the bank",
               "bank_risk": "Checking the bank's scores", "bank_history": "Looking at the bank's history",
               "similar_failures": "Comparing with past failures", "watch_list": "Building the watch list",
               "search_documents": "Searching the regulators' reports"}


class Assistant:
    """One conversation. Share one BankData and one Search between conversations (they take a while to load)."""

    def __init__(self, banks=None, search=None):
        self.banks = banks or BankData()
        self.search = search or Search()
        self.turns, self.last_turn = [], []
        self.trace, self.calls = [], []

    def search_documents(self, query, document=""):
        if document and document not in DOC_IDS:
            raise ValueError(f"Unknown document {document}. Choose from: {', '.join(DOC_IDS)}")
        found = self.search.in_document(query, document) if document else self.search.find(query, k=5)
        passages = [self.search.with_next(c) for c in found]
        return {"passages": [{"title": p["title"], "page": p["page"], "doc_id": p["doc_id"], "url": p["url"],
                              "text": " ".join(p["text"].split()[:330])} for p in passages]}

    def run_tool(self, name, args):
        try:
            if name not in TOOL_LABELS:
                raise ValueError(f"Unknown tool {name}")
            target = self if name == "search_documents" else self.banks
            return json.loads(json.dumps(getattr(target, name)(**args), default=str))
        except (ValueError, KeyError, TypeError) as problem:
            return {"error": str(problem)}

    def ask(self, question, on_tool=None):
        started = time.time()
        system = SYSTEM.format(latest=self.banks.overview()["latest_quarter"], docs=", ".join(DOC_IDS))
        self.trace, self.calls = [], []
        current = [{"role": "user", "parts": [{"text": question}]}]
        answer = self._answer(system, on_tool, current)
        if self.last_turn:
            self.turns.append(self.last_turn)
        self.last_turn = current
        self.seconds = round(time.time() - started, 2)
        return answer

    def sources(self):
        """Documents the last answer could draw on (from its search_documents calls)."""
        seen, out = set(), []
        for step in self.trace:
            for p in step["result"].get("passages", []) if step["name"] == "search_documents" else []:
                key = (p["title"], p["page"])
                if key not in seen:
                    seen.add(key)
                    out.append({"title": p["title"], "page": p["page"], "url": p["url"]})
        return out

    def _context(self):
        context = []
        for turn in self.turns[-(KEEP_TURNS - 1):]:
            context.append(turn[0])
            context.append({"role": "model", "parts": [{"text": text_of(turn[-1])}]})
        return context + self.last_turn

    def _answer(self, system, on_tool, current):
        for _ in range(MAX_TOOL_ROUNDS):
            try:
                reply = generate(self._context() + current, system, TOOLS, models=CHAT_MODELS,
                                 thinking=CHAT_THINKING, timeout=CHAT_TIMEOUT)
            finally:
                self.calls += gemini.last_calls
            current.append(reply)
            calls = [p["functionCall"] for p in reply["parts"] if "functionCall" in p]
            if not calls:
                return text_of(reply).strip() or "Done."
            responses = []
            for call in calls:
                if on_tool:
                    on_tool(call["name"], call.get("args", {}))
                result = self.run_tool(call["name"], call.get("args", {}))
                self.trace.append({"name": call["name"], "args": call.get("args", {}), "result": result})
                response = {"name": call["name"], "response": result}
                if call.get("id"):
                    response["id"] = call["id"]
                responses.append({"functionResponse": response})
            current.append({"role": "user", "parts": responses})
        current.append({"role": "model", "parts": [{"text": "Sorry, that took too many steps."}]})
        return "Sorry, that took too many steps. Could you ask in a simpler way?"
