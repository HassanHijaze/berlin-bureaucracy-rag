"""Retrieval metrics: evidence matching, Hit/Coverage/MRR@k, latency, tie rule."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from .common import normalise

API_STAGES = ("expansion", "query_embedding")
LOCAL_STAGES = ("dense_search", "bm25", "reranker")
CHARS_PER_TOKEN = 4.0
# Selection rule: higher is better for QUALITY (in order); ties go to lower COST.
QUALITY = ("hit", "mrr")
COST = ("context_tokens",)


def fact_chunks(chunk_texts: Sequence[str], facts: list[list[str]]) -> list[set[int]]:
    """For each required fact, the chunks that contain one of its phrases.

    A chunk is a hit for a phrase if it contains it, case-insensitive and
    with whitespace normalised.

    Args:
        chunk_texts: The chunk texts of an index, in index order.
        facts: Alternative phrases per fact.

    Returns:
        One set of chunk positions per fact.
    """
    normalised = [normalise(text) for text in chunk_texts]
    output = []
    for phrases in facts:
        wanted = [normalise(phrase) for phrase in phrases]
        output.append(
            {i for i, text in enumerate(normalised) if any(p in text for p in wanted)}
        )
    return output


def score_question(
    ranking: Sequence[int], facts: list[set[int]], k: int
) -> tuple[bool, bool, float]:
    """Hit, coverage and reciprocal rank of one question's top k.

    Args:
        ranking: Chunk positions, best first.
        facts: Per fact, the chunk positions that satisfy it.
        k: Cut-off.

    Returns:
        (hit: at least one fact found, covered: every fact found,
        reciprocal rank of the first chunk satisfying any fact, 0 if none).
    """
    top = list(ranking[:k])
    found = [bool(chunks & set(top)) for chunks in facts]
    evidence = set().union(*facts) if facts else set()
    reciprocal = next(
        (1 / rank for rank, chunk in enumerate(top, 1) if chunk in evidence), 0.0
    )
    return any(found), bool(found) and all(found), reciprocal


def aggregate(
    rankings: dict[str, Sequence[int]], facts: dict[str, list[set[int]]], k: int
) -> dict[str, float]:
    """Hit@k, Coverage@k and MRR@k over the labelled questions.

    Args:
        rankings: Question id -> chunk positions, best first.
        facts: Question id -> per-fact chunk sets (labelled questions only).
        k: Cut-off.

    Returns:
        ``hit``, ``coverage`` and ``mrr`` (shares between 0 and 1) and ``n``.
    """
    scored = [score_question(rankings[q], facts[q], k) for q in facts if q in rankings]
    if not scored:
        return {"hit": 0.0, "coverage": 0.0, "mrr": 0.0, "n": 0}
    hits, covers, reciprocals = zip(*scored, strict=True)
    return {
        "hit": float(np.mean(hits)),
        "coverage": float(np.mean(covers)),
        "mrr": float(np.mean(reciprocals)),
        "n": len(scored),
    }


def survival(chunk_texts: Sequence[str], labels: dict[str, list[list[str]]]) -> dict:
    """Evidence-phrase survival: do the labelled phrases exist intact in a chunk?

    A phrase cut by a chunk boundary can never be retrieved whole, so this
    is an upper bound for Coverage@k under a chunking.

    Args:
        chunk_texts: The chunk texts of an index.
        labels: Question id -> alternative phrases per fact.

    Returns:
        Shares of phrases, facts (any phrase intact) and questions (every
        fact intact) that survive, and the ids of questions that do not.
    """
    joined = "\n\0\n".join(normalise(text) for text in chunk_texts)
    phrases = facts = questions = 0
    phrase_ok = fact_ok = question_ok = 0
    broken = []
    for qid, question_facts in labels.items():
        questions += 1
        all_facts = True
        for alternatives in question_facts:
            facts += 1
            intact = [normalise(p) in joined for p in alternatives]
            phrases += len(intact)
            phrase_ok += sum(intact)
            fact_ok += any(intact)
            all_facts &= any(intact)
        question_ok += all_facts
        if not all_facts:
            broken.append(qid)
    return {
        "phrases": phrase_ok / phrases if phrases else 0.0,
        "facts": fact_ok / facts if facts else 0.0,
        "questions": question_ok / questions if questions else 0.0,
        "broken_questions": broken,
    }


def percentile_pair(values: Sequence[float]) -> tuple[float | None, float | None]:
    """P50 and P95 of a list, or (None, None) if it is empty.

    Args:
        values: Seconds.

    Returns:
        The rounded P50 and P95.
    """
    if not values:
        return None, None
    array = np.array(values, dtype=float)
    return (
        round(float(np.percentile(array, 50)), 3),
        round(float(np.percentile(array, 95)), 3),
    )


def latency_summary(per_question: Sequence[dict[str, float | None]]) -> dict:
    """P50/P95 of retrieval latency from measured stage times.

    API stages (expansion, query embedding) are reported apart from the
    local stages (dense search, BM25, reranker). A stage that was not
    measured for a question (None or missing) counts as 0 in the total but
    is left out of that stage's own statistics.

    Args:
        per_question: One dict per question, stage name -> seconds.

    Returns:
        ``total``, ``api`` and ``local`` as [P50, P95], plus per-stage P50s.
    """
    totals, api, local = [], [], []
    stages: dict[str, list[float]] = {}
    for times in per_question:
        for stage, seconds in times.items():
            if seconds is not None:
                stages.setdefault(stage, []).append(seconds)
        api_time = sum(times.get(s) or 0.0 for s in API_STAGES)
        local_time = sum(times.get(s) or 0.0 for s in LOCAL_STAGES)
        api.append(api_time)
        local.append(local_time)
        totals.append(api_time + local_time)
    return {
        "total": list(percentile_pair(totals)),
        "api": list(percentile_pair(api)),
        "local": list(percentile_pair(local)),
        "stage_p50": {s: percentile_pair(v)[0] for s, v in sorted(stages.items())},
    }


def context_tokens(texts: Sequence[str]) -> float:
    """Estimated tokens of the chunks sent to the answer model.

    Uses tiktoken (o200k_base) when installed, otherwise characters / 4.

    Args:
        texts: The chunk texts of one question's top k.

    Returns:
        The token count.
    """
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("o200k_base")
        return float(sum(len(encoding.encode(text)) for text in texts))
    except ImportError:
        return sum(len(text) for text in texts) / CHARS_PER_TOKEN


def leading_group(
    rows: list[dict[str, Any]],
    quality: Sequence[str] = QUALITY,
    tie: float = 0.02,
) -> list[dict[str, Any]]:
    """The rows tied for best quality (differences under ``tie``).

    For each quality metric in turn, rows more than ``tie`` below the best
    remaining value are dropped.

    Args:
        rows: Result rows with the quality fields.
        quality: Quality metrics, most important first (higher is better).
        tie: Differences smaller than this count as a tie.

    Returns:
        The leading rows, in their input order.
    """
    group = list(rows)
    for metric in quality:
        best = max(row[metric] for row in group)
        group = [row for row in group if row[metric] >= best - tie + 1e-12]
    return group


def pick_best(
    rows: list[dict[str, Any]],
    quality: Sequence[str] = QUALITY,
    cost: Sequence[str] = COST,
    tie: float = 0.02,
) -> list[dict[str, Any]]:
    """Order rows best first, treating differences under ``tie`` as a tie.

    For each quality metric in turn, rows more than ``tie`` (2 points)
    below the best remaining value are dropped from the leading group;
    within the group left, the row with fewer context tokens wins. Rows
    outside the group follow, ordered the same way recursively.

    Args:
        rows: Result rows with the quality and cost fields (missing cost
            values sort last).
        quality: Quality metrics, most important first (higher is better).
        cost: Cost fields used to break ties (lower is better).
        tie: Differences smaller than this count as a tie.

    Returns:
        The rows, best first.
    """
    if not rows:
        return []
    group = leading_group(rows, quality, tie)

    def cost_key(row: dict[str, Any]) -> tuple:
        return tuple((row.get(c) is None, row.get(c) or 0.0) for c in cost) + tuple(
            -row[m] for m in quality
        )

    leaders = sorted(group, key=cost_key)
    leader_ids = {id(row) for row in leaders}
    rest = [row for row in rows if id(row) not in leader_ids]
    return leaders + pick_best(rest, quality, cost, tie)
