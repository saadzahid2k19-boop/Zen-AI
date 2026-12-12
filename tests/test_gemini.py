from zen import gemini


class Reply:
    def __init__(self, status, body=None):
        self.status_code, self._body, self.text = status, body or {}, str(body)

    def json(self):
        return self._body


OK = {"candidates": [{"content": {"parts": [{"text": "hi"}]}}],
      "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3}}


def test_moves_to_the_next_model_when_one_hits_its_free_limit(monkeypatch):
    seen = []

    def post(model, body, key, timeout=90):
        seen.append(model)
        return Reply(429) if model == "first" else Reply(200, OK)
    monkeypatch.setattr(gemini, "_post", post)
    reply = gemini.generate([{"role": "user", "parts": [{"text": "x"}]}], models=["first", "second"])
    assert gemini.text_of(reply) == "hi" and seen == ["first", "second"]
    assert gemini.last_calls[-1]["tokens_in"] == 12 and gemini.last_calls[0]["result"] == "free limit reached"


def test_plain_message_when_every_model_is_out_of_quota(monkeypatch):
    monkeypatch.setattr(gemini, "_post", lambda *a, **k: Reply(429))
    try:
        gemini.generate([{"role": "user", "parts": [{"text": "x"}]}], models=["a", "b"])
    except gemini.GeminiError as error:
        assert "free limit" in str(error)
    else:
        raise AssertionError("should have raised")
