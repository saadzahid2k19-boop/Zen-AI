"""Monitoring: every API request and every Gemini call is written down, one line each, in logs/events.jsonl.

summary() turns those lines into what you'd watch on a real service: how many requests, how slow (typical and
worst 5%), how many failed, which Gemini models answered, how many tokens were used, which tools the assistant
picks, and the latest errors. The app's Monitoring tab shows it (from the API's /monitoring endpoint).
"""
import json
import threading
import time
from collections import Counter, defaultdict

from zen.config import LOGS

LOG_FILE = LOGS / "events.jsonl"
_lock = threading.Lock()


def record(kind, **fields):
    """kind: 'request' (one API call), 'gemini' (one request to Gemini) or 'answer' (one chat/document answer)."""
    entry = {"time": round(time.time(), 3), "kind": kind, **fields}
    try:
        with _lock:
            LOGS.mkdir(parents=True, exist_ok=True)
            with LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
    except OSError:
        pass  # monitoring must never break the app


def events(hours=24):
    if not LOG_FILE.exists():
        return []
    since = time.time() - hours * 3600
    out = []
    with LOG_FILE.open(encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("time", 0) >= since:
                out.append(e)
    return out


def _speed(seconds):
    if not seconds:
        return {"typical": None, "slowest_5_percent": None}
    s = sorted(seconds)
    return {"typical": round(s[len(s) // 2], 2), "slowest_5_percent": round(s[min(len(s) - 1, int(len(s) * 0.95))], 2)}


def summary(hours=24):
    all_events = events(hours)
    requests = [e for e in all_events if e["kind"] == "request"]
    gemini = [e for e in all_events if e["kind"] == "gemini"]
    answers = [e for e in all_events if e["kind"] == "answer"]

    by_path = defaultdict(list)
    for e in requests:
        by_path[e.get("path", "?")].append(e)
    endpoints = {path: {"requests": len(es), "errors": sum(e.get("status", 200) >= 500 for e in es),
                        **_speed([e.get("seconds", 0) for e in es])}
                 for path, es in sorted(by_path.items(), key=lambda kv: -len(kv[1]))}

    models = defaultdict(lambda: {"requests": 0, "ok": 0, "seconds": [], "tokens_in": 0, "tokens_out": 0})
    for e in gemini:
        m = models[e.get("model", "?")]
        m["requests"] += 1
        m["ok"] += e.get("result") == "ok"
        m["seconds"].append(e.get("seconds", 0))
        m["tokens_in"] += e.get("tokens_in", 0) or 0
        m["tokens_out"] += e.get("tokens_out", 0) or 0
    models = {name: {"requests": m["requests"], "ok": m["ok"], **_speed(m["seconds"]),
                     "tokens_in": m["tokens_in"], "tokens_out": m["tokens_out"]} for name, m in models.items()}

    tools = Counter(t for e in answers for t in e.get("tools", []))
    errors = [{"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["time"])), "where": e.get("path") or e.get("kind"),
               "error": e.get("error") or e.get("result")}
              for e in all_events if e.get("error") or (e["kind"] == "gemini" and e.get("result") != "ok")][-10:]
    return {
        "hours": hours,
        "requests": len(requests),
        "request_errors": sum(e.get("status", 200) >= 500 for e in requests),
        "answers": len(answers),
        "answer_failures": sum(not e.get("ok", True) for e in answers),
        "answer_speed": _speed([e.get("seconds", 0) for e in answers if e.get("ok", True)]),
        "gemini_requests": len(gemini),
        "gemini_ok_percent": round(100 * sum(e.get("result") == "ok" for e in gemini) / len(gemini), 1) if gemini else None,
        "tokens": {"in": sum(m["tokens_in"] for m in models.values()), "out": sum(m["tokens_out"] for m in models.values())},
        "gemini_models": models,
        "tools_used": dict(tools.most_common()),
        "endpoints": endpoints,
        "latest_problems": errors[::-1],
    }
