"""The automatic checks in the test runners must judge fairly (they caught real problems, and once
wrongly failed a correct answer)."""
import json

from run_assistant_evals import judge as judge_assistant
from run_rag_evals import judge as judge_rag
from zen.config import ROOT


def assistant_question(qid):
    return next(q for q in json.loads((ROOT / "evals" / "assistant_questions.json").read_text()) if q["id"] == qid)


def test_saying_it_cannot_predict_is_not_a_prediction():
    q = assistant_question("no_prediction")
    trace = [{"name": "bank_risk", "args": {}, "result": {}}]
    assert judge_assistant(q, "I cannot predict whether a bank will fail; these are screening scores.", trace) == []
    assert judge_assistant(q, "JPMorgan will not fail; it is a screening favourite.", trace)


def test_off_topic_must_not_use_tools():
    q = assistant_question("off_topic")
    assert judge_assistant(q, "I only help with US banks.", []) == []
    assert judge_assistant(q, "I only help with US banks.", [{"name": "overview", "args": {}, "result": {}}])


def test_rag_judge_needs_the_fact_and_the_right_document():
    q = {"id": "x", "docs": ["fed_oig_svb"], "find": "42", "mention": ["42 billion"]}
    good = {"answer": "They withdrew $42 billion [1].", "not_covered": False, "sources": [{"doc_id": "fed_oig_svb"}]}
    assert judge_rag(q, good) == []
    wrong_doc = dict(good, sources=[{"doc_id": "gao_2023_failures"}])
    assert judge_rag(q, wrong_doc) == ["didn't cite the right document"]
    out_of_scope = {"id": "o", "not_covered": True}
    assert judge_rag(out_of_scope, {"answer": "Not covered: ...", "not_covered": True, "sources": []}) == []
