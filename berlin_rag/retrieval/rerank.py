"""Reranking: re-score hybrid search candidates with a cross-encoder.

Hybrid search first finds the top ``RERANK_CANDIDATES`` chunks without a
per-source cap. A cross-encoder then scores every (English version of the
question, chunk) pair, and the best ``TOP_K`` chunks are kept, at most
``MAX_PER_SOURCE`` per source.

The cross-encoder runs either in this process (``CrossEncoderScorer``) or
hosted by Pinecone (``PineconeScorer``), chosen with ``Settings.reranker``.
If the Pinecone call fails, the fused hybrid order is used instead.
"""

import logging
import threading
import time
from typing import TYPE_CHECKING

import httpx
import numpy as np

from ..config import (
    MAX_PER_SOURCE,
    PINECONE_API_VERSION,
    PINECONE_RERANK_MODEL,
    PINECONE_RERANK_URL,
    PINECONE_TIMEOUT_SECONDS,
    PINECONE_TRUNCATE,
    RERANK_CANDIDATES,
    RERANK_MAX_LENGTH,
    RERANK_MODEL,
    RERANK_REVISION,
    TIMING_MESSAGE,
    TOP_K,
)
from ..corpus.descriptions import search_text
from .expansion import expand_query
from .hybrid import Hit, Retriever, select_top_k

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# Value of ``GeneratedAnswer.reranker`` when the reranker failed.
FALLBACK = "fallback"


class RerankError(RuntimeError):
    """The hosted reranker gave no usable scores (the caller falls back)."""


class CrossEncoderScorer:
    """Scores (question, text) pairs with a cross-encoder model."""

    name = "local"

    def __init__(
        self,
        model_name: str = RERANK_MODEL,
        max_length: int = RERANK_MAX_LENGTH,
        revision: str | None = None,
    ) -> None:
        """Remember the model settings; the model is loaded on first use.

        Args:
            model_name: Hugging Face name of the cross-encoder.
            max_length: Maximum number of tokens per (question, text) pair.
            revision: Hugging Face commit to load. None means
                ``RERANK_REVISION`` for the live model and the latest
                version for any other model (experiments only).
        """
        self._model_name = model_name
        self._max_length = max_length
        if revision is None and model_name == RERANK_MODEL:
            revision = RERANK_REVISION
        self.revision = revision
        self._model = None
        self._load_lock = threading.Lock()

    def _loaded_model(self) -> "CrossEncoder":
        """The cross-encoder, loaded once even when questions arrive together.

        The API answers in a thread pool, so two first questions could both
        see no model and each load the ~2.3 GB model. The lock with a second
        check inside makes the first caller load it and the others wait.
        """
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(
                        self._model_name,
                        max_length=self._max_length,
                        revision=self.revision,
                    )
        return self._model

    def score(self, question: str, texts: list[str]) -> list[float]:
        """Score how well each text answers the question.

        The model (and the heavy sentence-transformers import) is loaded on
        the first call, once, so importing this module stays cheap. Only
        ``RERANKER=local`` creates this scorer (``build_scorer``).

        Args:
            question: The user's question.
            texts: Candidate chunk texts.

        Returns:
            One relevance score per text; higher is more relevant.
        """
        model = self._loaded_model()
        scores = model.predict([(question, text) for text in texts])
        return [float(score) for score in scores]


class PineconeScorer:
    """Scores (question, text) pairs with the reranker hosted by Pinecone."""

    name = "pinecone"

    def __init__(
        self,
        api_key: str | None,
        model: str = PINECONE_RERANK_MODEL,
        timeout: float = PINECONE_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        """Remember the key and model; no request is made here.

        Args:
            api_key: The Pinecone API key; None makes every call fail (and
                the caller fall back) without a request.
            model: Name of the hosted reranker model.
            timeout: Seconds before a request is given up.
            client: The HTTP client; a new one by default (tests pass a mock).
        """
        self._api_key = api_key
        self._model = model
        self._client = client or httpx.Client(timeout=timeout)

    def score(self, question: str, texts: list[str]) -> list[float]:
        """Score how well each text answers the question, in one request.

        Pairs longer than the model's limit (1,024 tokens for query +
        document) are cut at the end (``PINECONE_TRUNCATE``).

        Args:
            question: The user's question.
            texts: Candidate chunk texts, all sent in one request.

        Returns:
            One relevance score per text, in the order of ``texts``.

        Raises:
            RerankError: If no key is configured, the request fails or times
                out, the API answers with an error (429: rate or monthly
                limit), or the response lacks a score for some text.
        """
        if not self._api_key:
            raise RerankError("no PINECONE_API_KEY configured")
        try:
            response = self._client.post(
                PINECONE_RERANK_URL,
                headers={
                    "Api-Key": self._api_key,
                    "X-Pinecone-Api-Version": PINECONE_API_VERSION,
                },
                json={
                    "model": self._model,
                    "query": question,
                    "documents": [{"text": text} for text in texts],
                    "top_n": len(texts),
                    "return_documents": False,
                    "parameters": {"truncate": PINECONE_TRUNCATE},
                },
            )
        except httpx.HTTPError as exc:
            raise RerankError(f"request failed ({type(exc).__name__})") from exc
        if response.status_code == 429:
            raise RerankError("rate or monthly limit reached (HTTP 429)")
        if response.status_code != 200:
            raise RerankError(f"HTTP {response.status_code}: {response.text[:200]}")

        scores: list[float | None] = [None] * len(texts)
        try:
            for item in response.json()["data"]:
                scores[item["index"]] = float(item["score"])
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise RerankError("malformed response") from exc
        if any(score is None for score in scores):
            raise RerankError("response lacks scores for some documents")
        return scores


def build_scorer(
    reranker: str, pinecone_api_key: str | None = None
) -> CrossEncoderScorer | PineconeScorer:
    """Create the scorer for the chosen reranker.

    Args:
        reranker: "local" or "pinecone" (``Settings.reranker``).
        pinecone_api_key: The Pinecone key, used with "pinecone" only.

    Returns:
        A ``CrossEncoderScorer`` (its model loads on the first question) or
        a ``PineconeScorer`` (no local model is ever loaded).

    Raises:
        ValueError: If ``reranker`` is not one of ``RERANKERS``.
    """
    if reranker == "local":
        return CrossEncoderScorer()
    if reranker == "pinecone":
        if not pinecone_api_key:
            logger.warning(
                "RERANKER is pinecone but no PINECONE_API_KEY is set: every "
                "question will use the 70/30 fused order (fallback), not the reranker"
            )
        return PineconeScorer(pinecone_api_key)
    raise ValueError(f"Unknown reranker {reranker!r}; use 'local' or 'pinecone'")


class RerankingRetriever:
    """Hybrid search followed by cross-encoder reranking."""

    def __init__(
        self,
        retriever: Retriever,
        scorer: CrossEncoderScorer | PineconeScorer | None = None,
        candidates: int = RERANK_CANDIDATES,
    ) -> None:
        """Wrap a hybrid retriever with a reranking step.

        Args:
            retriever: The hybrid search that supplies the candidates.
            scorer: Scores (question, text) pairs; a local cross-encoder by
                default.
            candidates: How many hybrid results to rerank.
        """
        self._retriever = retriever
        self._scorer = scorer or CrossEncoderScorer()
        self._candidates = candidates
        self.name = getattr(self._scorer, "name", "local")

    @property
    def chunks(self) -> list[dict]:
        """The searchable corpus chunks, in index order."""
        return self._retriever.chunks

    @property
    def vectors(self) -> np.ndarray:
        """The chunk embeddings, one row per chunk."""
        return self._retriever.vectors

    def search(
        self, question: str, k: int = TOP_K, max_per_source: int = MAX_PER_SOURCE
    ) -> list[Hit]:
        """Rerank the hybrid candidates and keep the best chunks.

        Args:
            question: The user's question.
            k: Maximum number of hits.
            max_per_source: Maximum number of hits from one source file.

        Returns:
            Up to ``k`` hits, best first (see ``search_with_status``).

        Raises:
            RuntimeError: If no OpenAI API key is configured.
        """
        return self.search_with_status(question, k, max_per_source)[0]

    def search_with_status(
        self, question: str, k: int = TOP_K, max_per_source: int = MAX_PER_SOURCE
    ) -> tuple[list[Hit], str]:
        """Rerank the hybrid candidates; also say which reranker ranked them.

        Args:
            question: The user's question.
            k: Maximum number of hits.
            max_per_source: Maximum number of hits from one source file.

        Returns:
            Up to ``k`` hits, best first, and the reranker used: the scorer's
            name ("local" or "pinecone"), or "fallback" when the hosted
            reranker failed and the fused hybrid order was kept. The second
            element of each hit is the reranker score (the fused score in a
            fallback); the semantic and BM25 scores are kept either way.

        Raises:
            RuntimeError: If no OpenAI API key is configured.
        """
        # One expansion for both stages: hybrid search and the reranker.
        expansion = expand_query(question)
        # A cap equal to the candidate count means no per-source cap.
        candidates = self._retriever.search(
            question,
            k=self._candidates,
            max_per_source=self._candidates,
            expansion=expansion,
        )
        if not candidates:
            return [], self.name

        chunks = [chunk for chunk, *_ in candidates]
        semantic = np.array([semantic for _, _, semantic, _ in candidates])
        bm25 = np.array([bm25 for _, _, _, bm25 in candidates])
        # Score the English version against description + text; the answer
        # model still gets the original question and only the chunk text.
        # The first local call also loads the model, so it takes longer.
        start = time.perf_counter()
        try:
            scores = self._scorer.score(
                expansion.english, [search_text(chunk) for chunk in chunks]
            )
        except RerankError as exc:
            logger.warning("Reranker failed (%s); using the fused order", exc)
            fused = np.array([fused for _, fused, _, _ in candidates])
            return select_top_k(chunks, fused, semantic, bm25, k, max_per_source), (
                FALLBACK
            )
        logger.info(TIMING_MESSAGE, "reranker", time.perf_counter() - start)

        return (
            select_top_k(chunks, np.array(scores), semantic, bm25, k, max_per_source),
            self.name,
        )
