# Part of the v1 rollback (RETRIEVAL_SETUP = "v1"); not used by the live v2 setup.
"""Off-topic threshold: best semantic score of the retrieved chunks, in vs out of scope.

The off-topic guardrail blocks a question when the best semantic (cosine)
score among its 6 retrieved chunks is below a threshold. This script measures
that score for:

- the 118 questions of the ablation run (100.json, golden_extra.json,
  golden_bias.json): the saved English version is embedded and scored against
  the saved hybrid + reranker top 6 (eval_results/archive/ablation_all118.json);
- the 40 held-out questions: one new expansion call, then the same score
  against the chunks of the saved answer run (eval_results/
  archive/heldout_answers.jsonl). The new expansion may word the English version
  slightly differently than in the answer run.

Out of scope: coverage "none" (q-questions and g07, g08). The threshold is
picked on the 118 questions only; the held-out set is only reported, never
used to pick it. Query vectors are saved, so --reuse makes no paid calls.

usage: offtopic_threshold.py OUT_JSON QUERY_NPY [--reuse]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from berlin_rag.corpus.loading import build_corpus  # noqa: E402
from berlin_rag.provenance import run_info  # noqa: E402
from berlin_rag.retrieval.embeddings import (  # noqa: E402
    cached_vectors,
    corpus_fingerprint,
    embed_query,
)
from berlin_rag.retrieval.expansion import expand_query  # noqa: E402
from berlin_rag.retrieval.hybrid import cosine_similarities  # noqa: E402

OUT, VECTORS = Path(sys.argv[1]), Path(sys.argv[2])
REUSE = "--reuse" in sys.argv
ABLATION = Path("eval_results/archive/ablation_all118.json")
HELDOUT_ANSWERS = Path("eval_results/archive/heldout_answers.jsonl")
EVAL_FILES = ("100.json", "golden_extra.json", "golden_bias.json", "heldout.json")

_, chunks = build_corpus()
fingerprint = corpus_fingerprint(chunks)
chunk_vectors = cached_vectors(chunks)
position = {f"{c['source']}#{c['index']}": i for i, c in enumerate(chunks)}

coverage = {}
for file in EVAL_FILES:
    for case in json.loads(Path("data/eval", file).read_text("utf-8"))["questions"]:
        coverage[case["id"]] = case["coverage"]

ablation = json.loads(ABLATION.read_text(encoding="utf-8"))
assert ablation["meta"]["fingerprint"] == fingerprint, "corpus changed"
heldout = [json.loads(line) for line in HELDOUT_ANSWERS.read_text("utf-8").splitlines()]
saved = json.loads(OUT.read_text(encoding="utf-8")) if REUSE else None
query_vectors = np.load(VECTORS) if REUSE else []

cases = []
for qid, item in ablation["questions"].items():
    top6 = item["top6"]["hybrid_rerank"]
    cases.append((qid, item["expansion"]["english"], top6, "eval"))
for record in heldout:
    top6 = [key.rsplit("#", 1)[0] for key in record["chunks"]]
    english = saved["questions"][record["id"]]["english"] if REUSE else None
    cases.append((record["id"], english or record["question"], top6, "heldout"))

results, vectors = {}, []
for number, (qid, english, top6, group) in enumerate(cases):
    if REUSE:
        query_vector = query_vectors[number]
    else:
        if group == "heldout":
            english = expand_query(english).english
        query_vector = embed_query(english)
    vectors.append(query_vector)
    scores = cosine_similarities(chunk_vectors, query_vector)
    results[qid] = {
        "group": group,
        "coverage": coverage[qid],
        "in_scope": coverage[qid] != "none",
        "english": english,
        "best_top6": round(float(max(scores[position[key]] for key in top6)), 4),
        "best_corpus": round(float(scores.max()), 4),
    }
if not REUSE:
    np.save(VECTORS, np.array(vectors))


def blocked(threshold: float, group: str) -> dict:
    """Questions of a group whose best top-6 score is below the threshold."""
    items = {q: r for q, r in results.items() if r["group"] == group}
    return {
        "in_scope_blocked": sorted(
            (
                q
                for q, r in items.items()
                if r["in_scope"] and r["best_top6"] < threshold
            ),
            key=lambda q: items[q]["best_top6"],
        ),
        "out_of_scope_passed": sorted(
            q
            for q, r in items.items()
            if not r["in_scope"] and r["best_top6"] >= threshold
        ),
    }


def ranked(group: str, in_scope: bool) -> list[tuple[str, float]]:
    """Best top-6 scores of a group, lowest first."""
    return sorted(
        (
            (q, r["best_top6"])
            for q, r in results.items()
            if r["group"] == group and r["in_scope"] == in_scope
        ),
        key=lambda pair: pair[1],
    )


candidates = [round(t, 2) for t in np.arange(0.20, 0.46, 0.01)]
summary = {
    "meta": {
        "fingerprint": fingerprint,
        "score": "max cosine (text-embedding-3-small) between the English version "
        "and the search text of the 6 retrieved chunks",
        "picked_on": "118 eval questions (100.json, golden_extra, golden_bias); "
        "held-out is reported only",
        "query_vectors": str(VECTORS),
        **run_info(),
    },
    "eval_out_of_scope": ranked("eval", False),
    "eval_in_scope_lowest": ranked("eval", True)[:15],
    "heldout_out_of_scope": ranked("heldout", False),
    "heldout_in_scope_lowest": ranked("heldout", True)[:10],
    "thresholds": {
        str(t): {"eval": blocked(t, "eval"), "heldout": blocked(t, "heldout")}
        for t in candidates
    },
    "questions": results,
}
OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf-8")

for key in (
    "eval_out_of_scope",
    "eval_in_scope_lowest",
    "heldout_out_of_scope",
    "heldout_in_scope_lowest",
):
    print(key, summary[key])
for t in candidates:
    e, h = blocked(t, "eval"), blocked(t, "heldout")
    print(
        t,
        "eval in-scope blocked",
        len(e["in_scope_blocked"]),
        "oos passed",
        len(e["out_of_scope_passed"]),
        "| heldout in-scope blocked",
        len(h["in_scope_blocked"]),
        "oos passed",
        len(h["out_of_scope_passed"]),
    )
