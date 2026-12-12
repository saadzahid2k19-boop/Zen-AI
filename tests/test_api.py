import pytest
from fastapi.testclient import TestClient

import api
from tests.fixture import SVB
from zen import assistant as assistant_module


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def fake_gemini(script):
    """Stands in for Gemini: returns the scripted replies in order (tool calls, then text)."""
    replies = iter(script)

    def generate(*args, **kwargs):
        from zen import gemini
        gemini.last_calls[:] = [{"model": "fake", "result": "ok", "seconds": 0.01, "tokens_in": 100, "tokens_out": 20}]
        step = next(replies)
        if isinstance(step, str):
            return {"role": "model", "parts": [{"text": step}]}
        return {"role": "model", "parts": [{"functionCall": {"name": n, "args": a}} for n, a in step]}
    return generate


def test_health_and_overview(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/overview").json()["banks"] > 0


def test_bank_endpoints(client):
    cert = client.get("/banks", params={"name": "Silicon Valley"}).json()["matches"][0]["cert"]
    assert cert == SVB
    risk = client.get(f"/banks/{cert}/risk", params={"quarter": "December 2022"})
    assert risk.status_code == 200 and risk.json()["bank_run_risk"]["level"] == "High"
    assert client.get(f"/banks/{cert}/history").status_code == 200
    assert client.get(f"/banks/{cert}/similar-failures").status_code == 200
    assert client.get("/banks/999999/risk").status_code == 404
    assert client.get("/watch-list", params={"by": "bank_run"}).status_code == 200
    assert client.get("/watch-list", params={"by": "nonsense"}).status_code == 422


def test_documents(client):
    assert len(client.get("/documents").json()) == 9
    found = client.post("/documents/search", json={"query": "liquidity risk", "document": "svb_10k_2022"}).json()
    assert found["passages"][0]["doc_id"] == "svb_10k_2022"
    assert client.post("/documents/search", json={"query": "x y", "document": "nope"}).status_code == 404


def test_chat_runs_tools_and_is_monitored(client, monkeypatch):
    monkeypatch.setattr(assistant_module, "generate", fake_gemini([
        [("find_bank", {"name": "Silicon Valley Bank"})],
        [("bank_risk", {"cert": SVB, "quarter": "December 2022"})],
        "SVB's bank-run risk was High.",
    ]))
    reply = client.post("/chat", json={"message": "How risky was SVB at the end of 2022?"}).json()
    assert [t["name"] for t in reply["tools"]] == ["find_bank", "bank_risk"]
    assert "High" in reply["answer"] and reply["session_id"]
    m = client.get("/monitoring").json()
    assert m["answers"] >= 1 and m["tools_used"]["bank_risk"] >= 1 and m["tokens"]["in"] >= 100


def test_daily_limit_protects_the_free_quota(client, monkeypatch):
    monkeypatch.setenv("ZEN_DAILY_LIMIT", "1")
    api.STATE["usage"]["answers"] = 1
    reply = client.post("/chat", json={"message": "hello"})
    assert reply.status_code == 429
    api.STATE["usage"]["answers"] = 0
