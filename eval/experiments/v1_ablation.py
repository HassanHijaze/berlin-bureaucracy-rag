"""Re-score the saved v1 retrieval ablation at the evidence level.

eval_results/archive/ablation_all118.json saved, for each dev question, the top 6 of
four rankings made with the v1 setup (section-first 750 characters with 150
overlap, chunk descriptions, text-embedding-3-small, top 6, at most 2 per
file): BM25 only, semantic only, hybrid 70/30, and hybrid + reranker (pool 80,
the v1 pipeline). It reported only file-level hit rates.

This script scores those saved top 6 lists the way every v2 number is scored:
a chunk is evidence if it contains a labelled phrase (evidence_labels.json),
on the 106 in-scope dev questions, with Hit@6 and MRR@6. It reads
saved files only: no retrieval, no embeddings, no API calls.

usage: python -m eval.experiments.v1_ablation
"""

from typing import Any

from berlin_rag.config import RETRIEVAL_SETUPS
from berlin_rag.provenance import run_info

from . import stages, validate
from .cache import save_json

OUT_NAME = "v1_ablation.json"
# Saved ranking -> row label, in table order.
METHODS = {
    "bm25": "BM25 only",
    "semantic": "Semantic only",
    "hybrid": "Hybrid 70/30",
    "hybrid_rerank": "+ reranker, pool 80 (the v1 pipeline)",
}


def score_v1_ablation(env: stages.Env) -> dict[str, dict[str, Any]]:
    """Evidence-level scores of the four saved v1 rankings.

    Args:
        env: The environment (dev labels and documents).

    Returns:
        Method -> ``hit``, ``mrr`` and ``n`` (and the saved run's other
        scores).
    """
    chunks = validate.v1_corpus(env)
    return {
        method: validate.v1_dev_scores(env, chunks, validate.TOP_K, method)
        for method in METHODS
    }


def ablation_table(scores: dict[str, dict[str, Any]]) -> str:
    """The scores as a Markdown table, one row per method."""
    lines = [
        "| Step (v1 setup) | n | Hit@6 | MRR@6 |",
        "|---|---:|---:|---:|",
    ]
    for method, label in METHODS.items():
        row = scores[method]
        lines.append(f"| {label} | {row['n']} | {row['hit']:.1%} | {row['mrr']:.3f} |")
    return "\n".join(lines)


def main() -> None:
    """Score the saved rankings, save the result and print the table."""
    env = stages.make_env(offline=True)
    scores = score_v1_ablation(env)
    result = {
        "meta": {
            "source": str(validate.DEV_V1_RUN.relative_to(validate.PROJECT_ROOT)),
            "questions": "the in-scope dev questions with evidence labels",
            "scoring": "evidence level, as validate.v1_dev_scores",
            "setup": {"top_k": validate.TOP_K, **RETRIEVAL_SETUPS["v1"]},
            **run_info(),
        },
        **scores,
    }
    save_json(env.results_dir / OUT_NAME, result)
    print(ablation_table(scores))
    print(f"Saved {env.results_dir / OUT_NAME}")


if __name__ == "__main__":
    main()
