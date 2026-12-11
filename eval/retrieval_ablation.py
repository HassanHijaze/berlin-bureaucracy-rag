# Part of the v1 rollback (RETRIEVAL_SETUP = "v1"); not used by the live v2 setup.
"""Retrieval ablation on 118 questions: BM25, semantic, hybrid, hybrid + reranker.

For each question, one expansion call and one query embedding are made (the
only paid calls); both are saved, so a rerun with --reuse makes no paid calls.
All four configurations then rank the same corpus offline and keep the top 6
with at most 2 chunks per file, as in production:

- bm25: the BM25 part of the hybrid score (question + English version 60%,
  German keywords 40%)
- semantic: cosine similarity of the embedded English version
- hybrid: 70% semantic + 30% BM25
- hybrid_rerank: hybrid pool of 80 (no cap) -> bge reranker on the English
  version and search text -> top 6, cap 2

HitRate@6: share of questions with at least one expected source file in the
top 6 (questions without source files are left out). Also reports, for
hybrid + reranker, which complete answers of the v2 run (eval_results/
archive/v2_all_answers.jsonl, verdicts in eval_results/v2_verdicts) lose
a cited file.
Stage timings are logged in the pipeline's "Timing <stage>" format.

usage: retrieval_ablation.py OUT_JSON QUERY_NPY LOG [--reuse]
"""

import json
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, ".")
OUT, VECTORS, LOG = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
REUSE = "--reuse" in sys.argv
logging.basicConfig(
    level=logging.INFO,
    filename=LOG,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

from berlin_rag.config import (  # noqa: E402
    BM25_WEIGHT,
    MAX_PER_SOURCE,
    RERANK_CANDIDATES,
    SEMANTIC_WEIGHT,
    TIMING_MESSAGE,
    TOP_K,
)
from berlin_rag.corpus.descriptions import search_text  # noqa: E402
from berlin_rag.evaluation import parse_question  # noqa: E402
from berlin_rag.generation.answer import load_answer_generator  # noqa: E402
from berlin_rag.provenance import run_info  # noqa: E402
from berlin_rag.retrieval.embeddings import (  # noqa: E402
    corpus_fingerprint,
    embed_query,
)
from berlin_rag.retrieval.expansion import QueryExpansion, expand_query  # noqa: E402
from berlin_rag.retrieval.hybrid import (  # noqa: E402
    cosine_similarities,
    minmax_normalize,
    select_top_k,
)

logger = logging.getLogger("ablation")

INCOMPLETE = [
    "q08", "q10", "q12", "q18", "q26", "q27", "q41", "q42", "q49", "q64", "q68",
    "q69", "q70", "q77", "q83", "q84", "q88", "q89", "q90", "q91", "q92", "q93",
    "q94",
]  # fmt: skip
CONFIGS = ["bm25", "semantic", "hybrid", "hybrid_rerank"]


def name(chunk: dict) -> str:
    """Chunk id as "source#index"."""
    return f"{chunk['source']}#{chunk['index']}"


def top6(chunks: list[dict], scores: np.ndarray) -> list[str]:
    """Top 6 by score, at most 2 per file."""
    zeros = np.zeros(len(chunks))
    hits = select_top_k(chunks, scores, zeros, zeros, TOP_K, MAX_PER_SOURCE)
    return [name(chunk) for chunk, *_ in hits]


def timed(stage: str, function: Callable, *args: Any) -> Any:  # noqa: ANN401
    """Call a function and log its duration in the pipeline's timing format."""
    start = time.perf_counter()
    result = function(*args)
    logger.info(TIMING_MESSAGE, stage, time.perf_counter() - start)
    return result


reranking = load_answer_generator().retriever
retriever = reranking._retriever
chunks = retriever.chunks
fingerprint = corpus_fingerprint(chunks)

cases = []
for file in ("100.json", "golden_extra.json", "golden_bias.json"):
    questions = json.loads(Path("data/eval", file).read_text(encoding="utf-8"))
    for number, case in enumerate(questions["questions"], 1):
        cases.append(parse_question(case, number))
assert len(cases) == 118

saved = json.loads(OUT.read_text(encoding="utf-8")) if REUSE else None
if REUSE:
    assert saved["meta"]["fingerprint"] == fingerprint, "corpus changed"
    query_vectors = np.load(VECTORS)
expansions, vectors, results = {}, [], {}
for position, case in enumerate(cases):
    qid, question = case["id"], case["text"]
    if REUSE:
        expansion = QueryExpansion(**saved["questions"][qid]["expansion"])
        query_vector = query_vectors[position]
    else:
        expansion = expand_query(question)  # logs "Timing expansion"
        query_vector = timed("embedding", embed_query, expansion.english)
    vectors.append(query_vector)

    start = time.perf_counter()
    semantic = cosine_similarities(retriever.vectors, query_vector)
    bm25 = retriever._bm25_scores(question, expansion)
    hybrid = SEMANTIC_WEIGHT * minmax_normalize(semantic) + BM25_WEIGHT * bm25
    pool = select_top_k(
        chunks, hybrid, semantic, bm25, RERANK_CANDIDATES, RERANK_CANDIDATES
    )
    logger.info(TIMING_MESSAGE, "first-stage search", time.perf_counter() - start)
    pool_chunks = [chunk for chunk, *_ in pool]
    rerank_scores = np.array(
        timed(
            "reranker",
            reranking._scorer.score,
            expansion.english,
            [search_text(chunk) for chunk in pool_chunks],
        )
    )

    tops = {
        "bm25": top6(chunks, bm25),
        "semantic": top6(chunks, semantic),
        "hybrid": top6(chunks, hybrid),
        "hybrid_rerank": top6(pool_chunks, rerank_scores),
    }
    expected = set(case["sources"])
    results[qid] = {
        "question": question,
        "sources": case["sources"],
        "expansion": {"english": expansion.english, "keywords": expansion.keywords},
        "top6": tops,
        "hit": (
            {c: bool(expected & {n.split("#")[0] for n in tops[c]}) for c in CONFIGS}
            if expected
            else None
        ),
    }
    print(qid, results[qid]["hit"], flush=True)

if not REUSE:
    np.save(VECTORS, np.array(vectors))


def hit_rate(ids: list[str]) -> dict:
    """HitRate@6 per configuration over the questions that have source files."""
    scored = [q for q in ids if results[q]["hit"] is not None]
    return {
        "n": len(scored),
        **{
            c: round(sum(results[q]["hit"][c] for q in scored) / len(scored), 3)
            for c in CONFIGS
        },
    }


# Cited files of complete answers (v2 run and its verdicts), for hybrid + reranker.
answers, verdicts = {}, {}
for line in (
    Path("eval_results/archive/v2_all_answers.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
):
    record = json.loads(line)
    answers[record["id"]] = record
VERDICTS = Path("eval_results/v2_verdicts")
for item in json.loads((VERDICTS / "verdicts_all100.json").read_text("utf-8")):
    verdicts[item["id"]] = item["verdict"]
golden = json.loads((VERDICTS / "verdicts_golden.json").read_text("utf-8"))
for item in golden["cases"]:
    verdicts[item["id"]] = item["grade"]
lost = {}
for qid, verdict in verdicts.items():
    if verdict not in ("complete", "pass", "correctly_declined"):
        continue
    files = {n.split("#")[0] for n in results[qid]["top6"]["hybrid_rerank"]}
    missing = sorted(set(answers[qid]["citations"]) - files)
    if missing:
        lost[qid] = {"verdict": verdict, "lost_cited_files": missing}

report = {
    "meta": {
        "fingerprint": fingerprint,
        "top_k": TOP_K,
        "max_per_source": MAX_PER_SOURCE,
        "pool": RERANK_CANDIDATES,
        "weights": {"semantic": SEMANTIC_WEIGHT, "bm25": BM25_WEIGHT},
        "query_vectors": str(VECTORS),
        "verdicts": "eval_results/v2_verdicts (review of v2_all_answers.jsonl)",
        **run_info(),
    },
    "hit_rate_at_6": {
        "all": hit_rate(list(results)),
        "incomplete23": hit_rate(INCOMPLETE),
    },
    "complete_answers_losing_a_cited_file": lost,
    "questions": results,
}
OUT.write_text(
    json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
)
print(json.dumps(report["hit_rate_at_6"]))
print("lost:", lost)
