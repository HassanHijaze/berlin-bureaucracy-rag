"""Ranking building blocks: fusion, RRF, cap per file, language-twin dedupe."""

import re
import time
from collections.abc import Callable, Sequence

import numpy as np

from berlin_rag.config import BM25_EXPANDED_WEIGHT, BM25_ORIGINAL_WEIGHT
from berlin_rag.retrieval.bm25 import BM25Index
from berlin_rag.retrieval.hybrid import cosine_similarities, minmax_normalize

TWIN = re.compile(r"_(?:de|en)_")


def twin_key(source: str) -> str:
    """The section a statute file belongs to, independent of language.

    Args:
        source: A file name, e.g. ``bmg_de_17.txt``.

    Returns:
        ``bmg_xx_17.txt`` for statute twins; other files unchanged.
    """
    return TWIN.sub("_xx_", source)


def weighted_fusion(dense: np.ndarray, bm25: np.ndarray, weight: float) -> np.ndarray:
    """Weighted fusion as in the live app: min-max both, then mix.

    Args:
        dense: Dense (cosine) score per chunk.
        bm25: Combined BM25 score per chunk.
        weight: Share of the dense score, e.g. 0.7.

    Returns:
        The fused score per chunk.
    """
    return weight * minmax_normalize(dense) + (1 - weight) * minmax_normalize(bm25)


def rrf_fusion(scores: Sequence[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion: sum of 1 / (k + rank) over the rankings.

    Ranks start at 1; ties keep index order (stable sort).

    Args:
        scores: One score array per ranking (higher is better).
        k: The RRF constant.

    Returns:
        The fused score per chunk.
    """
    fused = np.zeros(len(scores[0]))
    for array in scores:
        order = np.argsort(-np.asarray(array), kind="stable")
        ranks = np.empty(len(order))
        ranks[order] = np.arange(1, len(order) + 1)
        fused += 1.0 / (k + ranks)
    return fused


def fuse(dense: np.ndarray, bm25: np.ndarray, fusion: str) -> np.ndarray:
    """Fuse dense and BM25 scores by name.

    Args:
        dense: Dense score per chunk.
        bm25: Combined BM25 score per chunk.
        fusion: ``"w70"`` / ``"w50"`` (weighted, dense share in percent) or
            ``"rrf60"`` (RRF with k = 60).

    Returns:
        The fused score per chunk.
    """
    if fusion.startswith("rrf"):
        return rrf_fusion([dense, bm25], k=int(fusion[3:]))
    if fusion.startswith("w"):
        return weighted_fusion(dense, bm25, int(fusion[1:]) / 100)
    raise ValueError(f"Unknown fusion {fusion!r}")


def select(
    order: Sequence[int],
    sources: Sequence[str],
    k: int,
    cap: int,
    twins: str = "keep",
) -> list[int]:
    """Pick the top k chunks in order, with a cap per file and twin dedupe.

    Args:
        order: Chunk positions, best first.
        sources: Source file per chunk position.
        k: Number of chunks to keep.
        cap: Maximum chunks per source file.
        twins: ``"keep"`` keeps both language versions of a statute section;
            ``"one"`` keeps only the language picked first per section.

    Returns:
        Up to k chunk positions, best first.
    """
    picked: list[int] = []
    per_file: dict[str, int] = {}
    language: dict[str, str] = {}
    for position in order:
        source = sources[position]
        if per_file.get(source, 0) >= cap:
            continue
        if twins == "one":
            section = twin_key(source)
            if language.setdefault(section, source) != source:
                continue
        per_file[source] = per_file.get(source, 0) + 1
        picked.append(position)
        if len(picked) >= k:
            break
    return picked


def dense_scores(
    vectors: np.ndarray, query_vector: np.ndarray
) -> tuple[np.ndarray, float]:
    """Cosine similarity of every chunk with the query, timed.

    Args:
        vectors: Chunk embeddings, one row per chunk.
        query_vector: The query embedding.

    Returns:
        The scores and the seconds it took.
    """
    start = time.perf_counter()
    scores = cosine_similarities(vectors, query_vector)
    return scores, time.perf_counter() - start


def bm25_scores(
    index: BM25Index, question: str, english: str, keywords: str
) -> tuple[np.ndarray, float]:
    """The live app's combined BM25 score, timed.

    60% BM25 of the question (plus its English version if different) and
    40% BM25 of the German keywords, each min-max normalised.

    Args:
        index: BM25 index of the chunk texts.
        question: The original question.
        english: Its English version ('' or the question if none).
        keywords: German keywords ('' if none).

    Returns:
        The combined scores and the seconds it took.
    """
    start = time.perf_counter()
    text = (
        question
        if not english or english.strip() == question.strip()
        else (f"{question} {english}")
    )
    original = index.score(text)
    expanded = index.score(keywords) if keywords else np.zeros(len(original))
    combined = BM25_ORIGINAL_WEIGHT * minmax_normalize(
        original
    ) + BM25_EXPANDED_WEIGHT * minmax_normalize(expanded)
    return combined, time.perf_counter() - start


def rerank_pool(
    fused: np.ndarray,
    pool: int,
    pool_scores: Callable[[list[int]], tuple[list[float], float | None]],
) -> tuple[list[int], float | None]:
    """Rerank the top ``pool`` fused chunks with a cross-encoder.

    Args:
        fused: Fused score per chunk (pool order: best first, no cap).
        pool: Pool size, e.g. 20, 40 or 80.
        pool_scores: Returns reranker scores for chunk positions (from the
            cache when possible) and the seconds the reranker took.

    Returns:
        The pool positions ordered by reranker score, and the seconds.
    """
    candidates = [int(i) for i in np.argsort(-fused, kind="stable")[:pool]]
    scores, seconds = pool_scores(candidates)
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [candidates[i] for i in order], seconds


def within_budget(
    order: Sequence[int], tokens: Callable[[int], float], budget: float
) -> list[int]:
    """Take chunks in order until the next one would exceed a token budget.

    Args:
        order: Chunk positions, best first (cap and twins already applied).
        tokens: Tokens of the chunk at a position.
        budget: Maximum total tokens.

    Returns:
        The chunk positions that fit, best first.
    """
    picked: list[int] = []
    used = 0.0
    for position in order:
        used += tokens(position)
        if used > budget:
            break
        picked.append(position)
    return picked
