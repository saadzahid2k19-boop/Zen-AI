"""Zen AI's backend: a FastAPI web API in front of the bank data, the document search and the assistant.

The Streamlit app (app.py) only talks to this API, the way a real product's website talks to its server,
so anything else (another app, a script, a test) can use the same endpoints. Interactive docs for every
endpoint are at http://127.0.0.1:8000/docs while it runs.

Settings (environment variables, all optional):
  ZEN_DAILY_LIMIT  most Gemini answers (chat + documents) per day; 0 = no limit. The online demo sets one so
                   strangers can't use up the free Gemini quota.
  ZEN_LIGHT=1      keyword search only, no AI search models (the automatic tests use this; much faster)

Run:  python -m uvicorn api:app --port 8000   (or "Start Zen AI.bat", which also opens the app)
"""
import os
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from zen import gemini, monitor, rag
from zen.assistant import Assistant
from zen.banks import BankData
from zen.documents import DOCS
from zen.search import Search

STATE = {}
MAX_CHATS = 200  # conversations kept in memory; the oldest are dropped


def daily_limit():
    return int(os.environ.get("ZEN_DAILY_LIMIT", "0") or 0)


@asynccontextmanager
async def lifespan(app):
    started = time.time()
    light = os.environ.get("ZEN_LIGHT") == "1"
    STATE["banks"] = BankData()
    STATE["search"] = Search(meaning=not light)
    if not light:
        STATE["search"].reranker()  # load now, so the first question isn't slow
    STATE["chats"] = OrderedDict()
    STATE["usage"] = {"day": str(date.today()), "answers": 0}
    STATE["load_seconds"] = round(time.time() - started, 1)
    yield


app = FastAPI(title="Zen AI", version="1.0",
              description="Early-warning scores for US banks from FDIC data, and answers from regulators' reports "
                          "on the 2023-2024 bank failures. Screening scores, not predictions.",
              lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    started = time.time()
    try:
        response = await call_next(request)
    except Exception as problem:
        monitor.record("request", path=request.url.path, status=500, seconds=round(time.time() - started, 3),
                       error=repr(problem)[:300])
        raise
    seconds = time.time() - started
    response.headers["X-Seconds"] = f"{seconds:.3f}"
    if request.url.path not in ("/health", "/monitoring", "/docs", "/openapi.json"):
        monitor.record("request", path=_route(request), status=response.status_code, seconds=round(seconds, 3))
    return response


def _route(request):
    """/banks/24735/risk -> /banks/{cert}/risk, so the monitoring groups them together."""
    parts = request.url.path.strip("/").split("/")
    return "/" + "/".join("{cert}" if p.isdigit() else p for p in parts)


def _run(function, *args, **kwargs):
    """Turns the tools' plain errors into proper HTTP answers."""
    try:
        return function(*args, **kwargs)
    except ValueError as problem:
        raise HTTPException(status_code=404, detail=str(problem))
    except gemini.GeminiError as problem:
        raise HTTPException(status_code=503, detail=str(problem))


def _count_answer():
    """The demo's daily limit on Gemini answers (does nothing locally unless ZEN_DAILY_LIMIT is set)."""
    usage = STATE["usage"]
    if usage["day"] != str(date.today()):
        usage.update(day=str(date.today()), answers=0)
    if daily_limit() and usage["answers"] >= daily_limit():
        raise HTTPException(status_code=429, detail="The online demo has used its Gemini answers for today. "
                            "Everything else (bank scores, watch list) still works; try the assistant tomorrow, or "
                            "run Zen AI on your own computer with your own free key.")
    usage["answers"] += 1


def _log_answer(endpoint, calls, seconds, ok, tools=(), error=None):
    for c in calls:
        monitor.record("gemini", endpoint=endpoint, **{k: v for k, v in c.items() if k != "detail"},
                       **({"error": c["detail"][:200]} if c.get("detail") else {}))
    monitor.record("answer", endpoint=endpoint, seconds=round(seconds, 2), ok=ok, tools=list(tools),
                   gemini_requests=len(calls), **({"error": error[:300]} if error else {}))


# ----- banks -----
@app.get("/health")
def health():
    banks = STATE.get("banks")
    return {"status": "ok" if banks else "starting", "latest_quarter": banks.info["latest_quarter"] if banks else None,
            "load_seconds": STATE.get("load_seconds"), "documents": len(DOCS),
            "search": "keywords only" if STATE.get("search") and STATE["search"].meaning is None else "hybrid + rerank",
            "daily_limit": daily_limit() or None, "answers_today": STATE.get("usage", {}).get("answers")}


@app.get("/overview")
def overview():
    return STATE["banks"].overview()


@app.get("/banks")
def find_bank(name: str = Query(..., min_length=2), state: str = ""):
    return STATE["banks"].find_bank(name, state)


@app.get("/banks/{cert}/risk")
def bank_risk(cert: int, quarter: str = ""):
    return _run(STATE["banks"].bank_risk, cert, quarter)


@app.get("/banks/{cert}/history")
def bank_history(cert: int, quarters: int = Query(20, ge=1, le=40)):
    return _run(STATE["banks"].bank_history, cert, quarters)


@app.get("/banks/{cert}/similar-failures")
def similar_failures(cert: int, quarter: str = "", n: int = Query(5, ge=1, le=20)):
    return _run(STATE["banks"].similar_failures, cert, quarter, n)


@app.get("/watch-list")
def watch_list(by: Literal["classic", "bank_run"] = "classic", state: str = "",
               limit: int = Query(20, ge=1, le=100), min_assets_billion: float = 0):
    return STATE["banks"].watch_list(by, state, limit, min_assets_billion)


# ----- documents -----
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    document: Optional[str] = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


@app.get("/documents")
def documents():
    return [{"id": d["id"], "title": d["title"], "bank": d["bank"], "url": d.get("url")} for d in DOCS]


@app.post("/documents/search")
def search_documents(request: SearchRequest):
    helper = Assistant(STATE["banks"], STATE["search"])
    result = helper.run_tool("search_documents", {"query": request.query, "document": request.document or ""})
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@app.post("/documents/ask")
def ask_documents(request: AskRequest):
    _count_answer()
    started = time.time()
    try:
        result = rag.answer(request.question, STATE["search"])
    except gemini.GeminiError as problem:
        _log_answer("documents", list(gemini.last_calls), time.time() - started, False, error=str(problem))
        raise HTTPException(status_code=503, detail=str(problem))
    _log_answer("documents", result["gemini_calls"], result["seconds_total"], True, tools=["search_documents"])
    return {k: result[k] for k in ("question", "answer", "not_covered", "sources", "seconds_search", "seconds_total", "model")}


# ----- the assistant -----
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None


@app.post("/chat")
def chat(request: ChatRequest):
    _count_answer()
    chats = STATE["chats"]
    session = request.session_id if request.session_id in chats else str(uuid.uuid4())
    assistant = chats.pop(session, None) or Assistant(STATE["banks"], STATE["search"])
    chats[session] = assistant  # most recent last
    while len(chats) > MAX_CHATS:
        chats.popitem(last=False)
    started = time.time()
    try:
        answer = assistant.ask(request.message)
    except gemini.GeminiError as problem:
        _log_answer("chat", assistant.calls, time.time() - started, False,
                    [s["name"] for s in assistant.trace], str(problem))
        raise HTTPException(status_code=503, detail=str(problem))
    _log_answer("chat", assistant.calls, assistant.seconds, True, [s["name"] for s in assistant.trace])
    return {"session_id": session, "answer": answer,
            "tools": [{"name": s["name"], "args": s["args"]} for s in assistant.trace],
            "sources": assistant.sources(), "seconds": assistant.seconds,
            "gemini_requests": len(assistant.calls)}


# ----- monitoring -----
@app.get("/monitoring")
def monitoring(hours: float = Query(24, gt=0, le=24 * 90)):
    return monitor.summary(hours)
