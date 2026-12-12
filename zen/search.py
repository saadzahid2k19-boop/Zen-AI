"""Finding the right passages for a question, two ways at once.

By keywords (BM25): scores passages that share the question's rarer words. Great for names, numbers and
terms ("EGRRCPA", "$42 billion", "held-to-maturity"), blind to different words with the same meaning.

By meaning (embeddings): a small AI model (BAAI/bge-small-en-v1.5, runs on the laptop, no key or limit)
turns every passage and the question into a list of 384 numbers that sit close together when they mean
similar things. Catches "why did the bank collapse" -> "the root cause of the failure was...", but can
miss exact names and numbers.

Hybrid: both lists are merged with reciprocal rank fusion: a passage gets 1/(60 + its rank) from each
list, so one ranked high in either list (or fairly high in both) comes out on top.

Rerank: the hybrid search's top 30 are re-read by a second small model (a "cross-encoder") that looks at
the question and each passage together, word by word, and scores how well the passage answers it. Slower
than the first search (which compares pre-made lists of numbers), so it only re-orders a shortlist, but
much better at spotting the passage that actually holds the answer.
"""
import json
import math
import re
from collections import Counter

import numpy as np

from zen.documents import CHUNKS_FILE, DOCS_DIR, OVERLAP, load_chunks

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # about 90 MB, runs on the laptop
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # this model wants it on questions
EMBED_FILE = DOCS_DIR / "embeddings.npy"
EMBED_INFO = DOCS_DIR / "embeddings.json"
STOP = set("""a an the and or of to in on for with by at from as is are was were be been being it its this that
these those which who whom what when where why how did do does done has have had not no can could would should
will may might than then there their they them he she his her we our you your i about into over after before
during between while also such any all more most other some very""".split())


def _stem(word):
    """A very light stemmer so 'recommendations' matches 'recommendation' and 'banks' matches 'bank'."""
    if word.endswith("'s"):
        word = word[:-2]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokens(text):
    words = re.findall(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*", text.lower().replace("\u2019", "'"))
    return [_stem(w) for w in words if w not in STOP and len(w) > 1]


def _load(kind, name):
    """Loads a model from the laptop's copy without asking Hugging Face first (that check is what hit their
    429 'too many requests' limit and added half a minute). Downloads it only if there's no copy yet."""
    try:
        return kind(name, local_files_only=True)
    except Exception:
        return kind(name)


class Keywords:
    """BM25, the classic search-engine score (k1 and b are its usual settings)."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.lengths.mean()
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, question):
        out = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avg)
        for w in set(tokens(question)):
            if w not in self.idf:
                continue
            tf = np.array([d.get(w, 0) for d in self.docs], dtype=float)
            out += self.idf[w] * tf * (self.k1 + 1) / (tf + norm)
        return out


class Meaning:
    """Embeddings from a small local model. Passage embeddings are made once and saved to data/docs/."""

    def __init__(self, chunks):
        from sentence_transformers import SentenceTransformer
        self.model = _load(SentenceTransformer, EMBED_MODEL)
        ids = [c["id"] for c in chunks]
        if EMBED_FILE.exists() and EMBED_INFO.exists():
            info = json.loads(EMBED_INFO.read_text(encoding="utf-8"))
            if info.get("ids") == ids and info.get("model") == EMBED_MODEL:
                self.vectors = np.load(EMBED_FILE)
                return
        print(f"   Making embeddings for {len(chunks):,} passages (once; a minute or two)...")
        self.vectors = self.model.encode([c["text"] for c in chunks], batch_size=32, normalize_embeddings=True,
                                         show_progress_bar=True)
        np.save(EMBED_FILE, self.vectors)
        EMBED_INFO.write_text(json.dumps({"model": EMBED_MODEL, "ids": ids}), encoding="utf-8")

    def scores(self, question):
        q = self.model.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
        return self.vectors @ q


class Search:
    def __init__(self, meaning=True):
        if not CHUNKS_FILE.exists():
            raise FileNotFoundError("No passages yet: run \"Prepare documents.bat\" first.")
        self.chunks = load_chunks()
        self.keywords = Keywords([c["title"] + " " + c["text"] for c in self.chunks])
        self.meaning = Meaning(self.chunks) if meaning else None
        self._reranker = None

    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = _load(CrossEncoder, RERANK_MODEL)
        return self._reranker

    def ranked(self, question, method="rerank", pool=40):
        """Passage positions, best first. method: 'keywords', 'meaning', 'hybrid' or 'rerank'."""
        if self.meaning is None and method in ("hybrid", "rerank"):
            method = "keywords"
        if method == "keywords":
            return list(np.argsort(-self.keywords.scores(question))[:pool])
        if method == "meaning":
            return list(np.argsort(-self.meaning.scores(question))[:pool])
        if method == "rerank":
            shortlist = self.ranked(question, "hybrid", 30)
            pairs = [(question, self.chunks[i]["title"] + ". " + self.chunks[i]["text"]) for i in shortlist]
            scores = self.reranker().predict(pairs)
            return [shortlist[j] for j in np.argsort(-np.asarray(scores))][:pool]
        fused = Counter()
        for order in (self.ranked(question, "keywords", pool), self.ranked(question, "meaning", pool)):
            for rank, i in enumerate(order):
                fused[i] += 1 / (60 + rank + 1)
        return [i for i, _ in fused.most_common(pool)]

    def in_document(self, question, document, k=5):
        """The k best passages from one document: hybrid search within it, then reranked."""
        allowed = {i for i, c in enumerate(self.chunks) if c["doc_id"] == document}
        shortlist = [i for i in self.ranked(question, "hybrid", pool=len(self.chunks)) if i in allowed][:30]
        if self.meaning is not None and shortlist:
            pairs = [(question, self.chunks[i]["title"] + ". " + self.chunks[i]["text"]) for i in shortlist]
            shortlist = [shortlist[j] for j in np.argsort(-np.asarray(self.reranker().predict(pairs)))]
        return [self.chunks[i] for i in shortlist[:k]]

    def find(self, question, k=6, method="rerank", bank=None):
        """The k best passages. bank: only passages about this bank (matched against each document's bank names)."""
        out = []
        for i in self.ranked(question, method, pool=80):
            c = self.chunks[i]
            if bank and bank.lower() not in c["bank"].lower():
                continue
            out.append(c)
            if len(out) == k:
                break
        return out

    def with_next(self, chunk):
        """The passage plus the rest of the passage that follows it, so an answer cut off at the end of a
        passage (\"...contains\" | \"six recommendations\") isn't lost. Gemini gets these longer versions."""
        if not hasattr(self, "_position"):
            self._position = {c["id"]: n for n, c in enumerate(self.chunks)}
        n = self._position[chunk["id"]]
        if n + 1 >= len(self.chunks) or self.chunks[n + 1]["doc_id"] != chunk["doc_id"]:
            return dict(chunk)
        nxt = self.chunks[n + 1]
        same_page = nxt["page"] == chunk["page"]
        extra = nxt["text"].split()[OVERLAP:] if same_page else nxt["text"].split()
        pages = chunk["page"] if same_page else f"{chunk['page']}-{nxt['page']}"
        return {**chunk, "text": chunk["text"] + " " + " ".join(extra), "page": pages}
