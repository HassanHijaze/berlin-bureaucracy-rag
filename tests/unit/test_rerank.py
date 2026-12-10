import json
import re
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from berlin_rag.config import (
    PINECONE_API_VERSION,
    PINECONE_RERANK_URL,
    RERANK_REVISION,
)
from berlin_rag.retrieval import rerank
from berlin_rag.retrieval.expansion import QueryExpansion
from berlin_rag.retrieval.rerank import (
    CrossEncoderScorer,
    PineconeScorer,
    RerankingRetriever,
    build_scorer,
)


@pytest.fixture(autouse=True)
def fake_expansion(monkeypatch):
    monkeypatch.setattr(
        rerank, "expand_query", lambda text: QueryExpansion(f"EN {text}", "DE")
    )


@pytest.fixture
def candidates():
    return [
        ({"text": "a0", "source": "a.md", "index": 0}, 0.9, 0.8, 0.7),
        ({"text": "a1", "source": "a.md", "index": 1}, 0.8, 0.7, 0.6),
        ({"text": "a2", "source": "a.md", "index": 2}, 0.7, 0.6, 0.5),
        ({"text": "b0", "source": "b.md", "index": 0}, 0.6, 0.5, 0.4),
    ]


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.searches = []
        self.chunks = [chunk for chunk, *_ in hits]

    def search(self, question, k, max_per_source, expansion):
        self.searches.append((question, k, max_per_source, expansion))
        return self.hits


class FakeScorer:
    def __init__(self, scores):
        self.scores = scores

    def score(self, question, texts):
        return [self.scores[text] for text in texts]


@pytest.mark.parametrize(
    "k, max_per_source, expected_result",
    [
        (4, 2, [("b.md", 0), ("a.md", 2), ("a.md", 1)]),
        (2, 2, [("b.md", 0), ("a.md", 2)]),
        (4, 3, [("b.md", 0), ("a.md", 2), ("a.md", 1), ("a.md", 0)]),
    ],
)
def test_search_reranks_and_caps(candidates, k, max_per_source, expected_result):
    scorer = FakeScorer({"a0": 0.1, "a1": 0.5, "a2": 0.6, "b0": 0.9})
    retriever = RerankingRetriever(FakeRetriever(candidates), scorer, candidates=40)

    hits = retriever.search("Q?", k=k, max_per_source=max_per_source)

    assert [(c["source"], c["index"]) for c, *_ in hits] == expected_result
    assert [final for _, final, _, _ in hits] == sorted(
        [final for _, final, _, _ in hits], reverse=True
    )


def test_search_keeps_hybrid_scores(candidates):
    scorer = FakeScorer({"a0": 0.1, "a1": 0.5, "a2": 0.6, "b0": 0.9})
    retriever = RerankingRetriever(FakeRetriever(candidates), scorer)

    chunk, final, semantic, bm25 = retriever.search("Q?", k=1)[0]

    assert (chunk["text"], final, semantic, bm25) == ("b0", 0.9, 0.5, 0.4)


def test_search_requests_uncapped_candidates(candidates):
    base = FakeRetriever(candidates)
    retriever = RerankingRetriever(
        base, FakeScorer(dict.fromkeys("a0 a1 a2 b0".split(), 0.0)), candidates=80
    )

    retriever.search("Q?", k=6)

    assert base.searches == [("Q?", 80, 80, QueryExpansion("EN Q?", "DE"))]


def test_search_scores_the_english_version(candidates):
    questions = []

    class RecordingScorer:
        def score(self, question, texts):
            questions.append(question)
            return [0.0] * len(texts)

    RerankingRetriever(FakeRetriever(candidates), RecordingScorer()).search("F?")

    assert questions == ["EN F?"]


def test_search_scores_the_search_text(candidates):
    seen = []

    class RecordingScorer:
        def score(self, question, texts):
            seen.extend(texts)
            return [0.0] * len(texts)

    candidates[0][0]["search_text"] = "Description\na0"
    RerankingRetriever(FakeRetriever(candidates), RecordingScorer()).search("Q?")

    assert seen == ["Description\na0", "a1", "a2", "b0"]


def test_search_without_candidates():
    retriever = RerankingRetriever(FakeRetriever([]), FakeScorer({}))
    assert retriever.search("Q?") == []


def test_chunks_come_from_the_hybrid_retriever(candidates):
    base = FakeRetriever(candidates)
    assert RerankingRetriever(base, FakeScorer({})).chunks == base.chunks


def test_scorer_loads_the_model_once(monkeypatch):
    loaded = []

    class FakeCrossEncoder:
        def __init__(self, name, max_length, revision):
            loaded.append((name, max_length, revision))

        def predict(self, pairs):
            return [len(text) for _, text in pairs]

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=FakeCrossEncoder),
    )
    scorer = CrossEncoderScorer("fake-model", max_length=128)

    assert loaded == []
    assert scorer.score("Q?", ["ab", "abcd"]) == [2.0, 4.0]
    assert scorer.score("Q?", ["a"]) == [1.0]
    assert loaded == [("fake-model", 128, None)]


def test_concurrent_first_questions_load_the_model_once(monkeypatch):
    loaded = []

    class SlowCrossEncoder:
        def __init__(self, name, max_length, revision):
            time.sleep(0.05)  # a slow load, so all threads arrive meanwhile
            loaded.append(name)

        def predict(self, pairs):
            return [1.0 for _ in pairs]

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=SlowCrossEncoder),
    )
    scorer = CrossEncoderScorer("fake-model")
    threads = 16
    start = threading.Barrier(threads)

    def first_question():
        start.wait()
        scorer.score("Q?", ["a"])

    workers = [threading.Thread(target=first_question) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert loaded == ["fake-model"]


def test_pinecone_reranker_never_creates_a_local_model(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("local model loaded")

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=fail)
    )

    scorer = build_scorer("pinecone", "key")

    assert isinstance(scorer, PineconeScorer)
    assert isinstance(build_scorer("local"), CrossEncoderScorer)


def test_live_reranker_is_pinned_to_a_full_commit_hash():
    assert re.fullmatch(r"[0-9a-f]{40}", RERANK_REVISION)
    assert CrossEncoderScorer().revision == RERANK_REVISION


def test_other_rerankers_load_the_latest_version_unless_given_a_revision():
    assert CrossEncoderScorer("other/model").revision is None
    assert CrossEncoderScorer("other/model", revision="abc").revision == "abc"


def test_search_logs_the_reranker_time(candidates, caplog):
    caplog.set_level("INFO")
    scorer = FakeScorer({"a0": 0.1, "a1": 0.5, "a2": 0.6, "b0": 0.9})
    retriever = RerankingRetriever(FakeRetriever(candidates), scorer)

    retriever.search("Q?")

    assert "Timing reranker:" in caplog.text


# ---------------------------------------------------------------- Pinecone


def pinecone_scorer(handler, api_key="pc-test"):
    """A PineconeScorer whose HTTP calls go to ``handler`` (no network)."""
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return PineconeScorer(api_key, client=client)


def scores_response(scores):
    """A Pinecone rerank response, best first, as the API sorts it."""
    ranked = sorted(enumerate(scores), key=lambda pair: -pair[1])
    data = [{"index": index, "score": score} for index, score in ranked]
    return httpx.Response(200, json={"model": "bge-reranker-v2-m3", "data": data})


def test_pinecone_request_matches_the_local_input():
    requests = []

    def handler(request):
        requests.append(request)
        return scores_response([0.1, 0.9])

    scorer = pinecone_scorer(handler)

    assert scorer.score("EN Q?", ["Description\na0", "a1"]) == [0.1, 0.9]
    request = requests[0]
    assert str(request.url) == PINECONE_RERANK_URL
    assert request.headers["Api-Key"] == "pc-test"
    assert request.headers["X-Pinecone-Api-Version"] == PINECONE_API_VERSION
    assert json.loads(request.content) == {
        "model": "bge-reranker-v2-m3",
        "query": "EN Q?",
        "documents": [{"text": "Description\na0"}, {"text": "a1"}],
        "top_n": 2,
        "return_documents": False,
        "parameters": {"truncate": "END"},
    }


def test_pinecone_scores_come_back_in_the_order_of_the_texts():
    scorer = pinecone_scorer(lambda request: scores_response([0.3, 0.7, 0.5]))
    assert scorer.score("Q?", ["x", "y", "z"]) == [0.3, 0.7, 0.5]


def test_pinecone_reranker_orders_the_hits(candidates):
    scorer = pinecone_scorer(lambda request: scores_response([0.1, 0.5, 0.6, 0.9]))
    retriever = RerankingRetriever(FakeRetriever(candidates), scorer)

    hits, used = retriever.search_with_status("Q?", k=3)

    assert used == "pinecone"
    assert [c["text"] for c, *_ in hits] == ["b0", "a2", "a1"]
    # The semantic score (for the off-topic check) is the hybrid one.
    assert [semantic for _, _, semantic, _ in hits] == [0.5, 0.6, 0.7]


def timeout(request):
    raise httpx.ReadTimeout("timed out", request=request)


def connection_error(request):
    raise httpx.ConnectError("no route", request=request)


@pytest.mark.parametrize(
    "handler, reason",
    [
        (timeout, "request failed (ReadTimeout)"),
        (connection_error, "request failed (ConnectError)"),
        (lambda r: httpx.Response(429, json={}), "HTTP 429"),
        (lambda r: httpx.Response(500, text="boom"), "HTTP 500"),
        (lambda r: httpx.Response(200, text="not json"), "malformed response"),
        (lambda r: httpx.Response(200, json={"data": []}), "lacks scores"),
    ],
)
def test_pinecone_failure_falls_back_to_the_fused_order(
    candidates, caplog, handler, reason
):
    retriever = RerankingRetriever(FakeRetriever(candidates), pinecone_scorer(handler))

    hits, used = retriever.search_with_status("Q?", k=3)

    assert used == "fallback"
    # Fused order (a0, a1, a2, b0) with at most 2 per file.
    assert [c["text"] for c, *_ in hits] == ["a0", "a1", "b0"]
    assert [final for _, final, _, _ in hits] == [0.9, 0.8, 0.6]
    assert "Reranker failed" in caplog.text and reason in caplog.text


def test_pinecone_without_key_falls_back_without_a_request(candidates, caplog):
    requests = []

    def handler(request):
        requests.append(request)
        return scores_response([0.0] * 4)

    scorer = pinecone_scorer(handler, api_key=None)
    hits, used = RerankingRetriever(
        FakeRetriever(candidates), scorer
    ).search_with_status("Q?")

    assert (used, requests) == ("fallback", [])
    assert "no PINECONE_API_KEY" in caplog.text


def test_local_scorer_errors_are_not_swallowed(candidates):
    class BrokenScorer:
        def score(self, question, texts):
            raise OSError("model files missing")

    with pytest.raises(OSError):
        RerankingRetriever(FakeRetriever(candidates), BrokenScorer()).search("Q?")


def test_search_reports_the_local_reranker(candidates):
    scorer = FakeScorer({"a0": 0.1, "a1": 0.5, "a2": 0.6, "b0": 0.9})
    retriever = RerankingRetriever(FakeRetriever(candidates), scorer)
    assert retriever.search_with_status("Q?")[1] == "local"


def test_build_scorer_pinecone_never_loads_the_local_model(monkeypatch):
    class NoLocalModel:
        def __getattr__(self, name):
            raise AssertionError("the local model must not be loaded")

    monkeypatch.setitem(sys.modules, "sentence_transformers", NoLocalModel())
    scorer = build_scorer("pinecone", "pc-test")

    assert isinstance(scorer, PineconeScorer)


def test_build_scorer_local_and_unknown():
    assert isinstance(build_scorer("local"), CrossEncoderScorer)
    with pytest.raises(ValueError):
        build_scorer("cohere")


def test_build_scorer_warns_when_the_pinecone_key_is_missing(caplog):
    build_scorer("pinecone", None)
    assert "no PINECONE_API_KEY is set" in caplog.text
