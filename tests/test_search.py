from zen.search import Keywords, Search, tokens


def test_tokens_drop_little_words_and_match_plurals_and_possessives():
    assert tokens("The bank's six recommendations") == ["bank", "six", "recommendation"]
    assert tokens("$42 billion") == ["42", "billion"]


def test_keyword_search_puts_the_passage_with_the_rare_word_first():
    k = Keywords(["deposits and loans at the bank", "the bank was supervised", "brokered deposits grew fast"])
    assert k.scores("brokered deposits").argmax() == 2


def test_search_finds_the_right_passage_and_can_stay_in_one_document():
    s = Search(meaning=False)
    top = s.find("Why did Signature Bank fail? root cause", k=1)[0]
    assert top["doc_id"] == "fdic_signature_review"
    only = s.in_document("liquidity risk", "svb_10k_2022")
    assert only and all(c["doc_id"] == "svb_10k_2022" for c in only)


def test_with_next_adds_the_following_passage_without_the_overlap():
    s = Search(meaning=False)
    words = [f"w{i}" for i in range(260)]
    s.chunks = [{"id": "d:1:0", "doc_id": "d", "page": 1, "text": " ".join(words[:220])},
                {"id": "d:1:1", "doc_id": "d", "page": 1, "text": " ".join(words[180:260])},
                {"id": "e:1:0", "doc_id": "e", "page": 1, "text": "other document"}]
    joined = s.with_next(s.chunks[0])
    assert joined["text"].split() == words           # no word repeated, none lost
    assert s.with_next(s.chunks[1])["text"] == s.chunks[1]["text"]  # the next one is another document
