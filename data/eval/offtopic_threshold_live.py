"""Off-topic threshold for the active retrieval setup (``RETRIEVAL_SETUP``).

Same measure as data/eval/offtopic_threshold.py (which calibrated setup
v1): the best semantic (cosine) score among a question's 6 retrieved
chunks, the value the off-topic guardrail compares with
``OFFTOPIC_THRESHOLD``. Here the 6 chunks come from the live retriever
itself (hybrid search, reranker, top 6, cap 2) with the live corpus and
vector cache, so the scores match what the app will see.

Questions: dev (100.json, golden_extra.json, golden_bias.json) and held-out
(heldout.json). Questions the injection guardrail blocks never reach
retrieval and are skipped. Out of scope = coverage "none". The script
reports, for every candidate threshold, the in-scope questions it would
block (false blocks) and the out-of-scope questions it would let through,
and the highest threshold with 0 false blocks on dev and held-out.

Nothing is paid for dev: its expansions and query vectors come from the
experiment cache. Held-out needs one expansion (gpt-4.1-mini) and one query
embedding per question the first time; they are saved, so later runs are
free. Without --yes the script prints that cost and stops.

usage: python data/eval/offtopic_threshold_live.py [--yes]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from berlin_rag.config import (  # noqa: E402
    EMBED_MODEL,
    OFFTOPIC_THRESHOLD,
    RETRIEVAL_SETUP,
)
from berlin_rag.corpus.loading import build_corpus  # noqa: E402
from berlin_rag.guardrails import detect_injection  # noqa: E402
from berlin_rag.provenance import run_info  # noqa: E402
from berlin_rag.retrieval import hybrid, rerank  # noqa: E402
from berlin_rag.retrieval.embeddings import (  # noqa: E402
    cached_vectors,
    corpus_fingerprint,
)
from berlin_rag.retrieval.expansion import QueryExpansion  # noqa: E402
from data.eval.experiments.cache import (  # noqa: E402
    CacheMiss,
    Embedder,
    Store,
    load_json,
    save_json,
)
from data.eval.experiments.common import CACHE_DIR as EXPERIMENT_CACHE  # noqa: E402

YES = "--yes" in sys.argv
EVAL_DIR = Path("data/eval")
DEV_FILES = ("100.json", "golden_extra.json", "golden_bias.json")
HELDOUT_FILE = "heldout.json"
DEV_EXPANSIONS = EXPERIMENT_CACHE / "expansions.json"
HELDOUT_EXPANSIONS = Path("eval_results/heldout_expansions.json")
HELDOUT_STORE = Path("eval_results/offtopic_cache.sqlite")
OUT = Path(f"eval_results/offtopic_scores_{RETRIEVAL_SETUP}.json")
CANDIDATES = [round(t, 2) for t in np.arange(0.10, 0.61, 0.01)]
# Rough cost of one held-out question: expansion + query embedding (USD).
COST_PER_QUESTION = 0.0002


def load_questions(files: tuple[str, ...], group: str) -> list[dict]:
    """Questions that reach retrieval, with their group and scope."""
    output = []
    for file in files:
        for case in json.loads((EVAL_DIR / file).read_text("utf-8"))["questions"]:
            if detect_injection(case["question"]):
                continue
            output.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "group": group,
                    "in_scope": case["coverage"] != "none",
                }
            )
    return output


dev = load_questions(DEV_FILES, "dev")
heldout = load_questions((HELDOUT_FILE,), "heldout")
dev_expansions = load_json(DEV_EXPANSIONS, {})
heldout_expansions = load_json(HELDOUT_EXPANSIONS, {})
dev_embedder = Embedder(EMBED_MODEL, Store(EXPERIMENT_CACHE / "cache.sqlite"), True)
heldout_embedder = Embedder(EMBED_MODEL, Store(HELDOUT_STORE), offline=not YES)

# What is not cached yet (held-out only; dev must be complete).
missing_dev = [q["id"] for q in dev if q["id"] not in dev_expansions]
if missing_dev:
    sys.exit(f"Dev expansions missing in {DEV_EXPANSIONS}: {missing_dev}")
todo = [q for q in heldout if q["id"] not in heldout_expansions]
todo_vectors = [
    q
    for q in heldout
    if q["id"] in heldout_expansions
    and heldout_embedder.missing([heldout_expansions[q["id"]]["english"]])
]
paid = len(todo) + len(todo_vectors)
print(
    f"setup {RETRIEVAL_SETUP} ({EMBED_MODEL}); dev {len(dev)} questions, "
    f"held-out {len(heldout)}; held-out still to expand and embed: {paid} "
    f"(~${paid * COST_PER_QUESTION:.4f})"
)
if paid and not YES:
    sys.exit("Paid API calls needed for held-out: rerun with --yes.")

# Held-out expansions: one call each, saved at once.
for question in todo:
    expansion = rerank.expand_query(question["question"])
    heldout_expansions[question["id"]] = {
        "question": question["question"],
        "english": expansion.english,
        "keywords": expansion.keywords,
    }
    save_json(HELDOUT_EXPANSIONS, heldout_expansions)

# The live retriever, fed the saved expansions and cached query vectors.
_, chunks = build_corpus()
retriever = rerank.RerankingRetriever(hybrid.Retriever(chunks, cached_vectors(chunks)))
current: dict = {}
rerank.expand_query = lambda text: current["expansion"]
hybrid.embed_query = lambda text: current["vector"]

results = {}
for question in dev + heldout:
    saved = (dev_expansions if question["group"] == "dev" else heldout_expansions)[
        question["id"]
    ]
    embedder = dev_embedder if question["group"] == "dev" else heldout_embedder
    try:
        vector, _ = embedder.query(saved["english"])
    except CacheMiss as error:
        sys.exit(f"{question['id']}: {error}")
    current["expansion"] = QueryExpansion(saved["english"], saved["keywords"])
    current["vector"] = vector
    hits = retriever.search(question["question"])
    best = max((semantic for _, _, semantic, _ in hits), default=0.0)
    results[question["id"]] = {
        "group": question["group"],
        "in_scope": question["in_scope"],
        "best_top6": round(float(best), 4),
    }


def blocked(threshold: float, group: str) -> dict:
    """In-scope questions a threshold blocks, out-of-scope ones it passes."""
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


safe = [
    t
    for t in CANDIDATES
    if not blocked(t, "dev")["in_scope_blocked"]
    and not blocked(t, "heldout")["in_scope_blocked"]
]
highest_safe = max(safe) if safe else None
summary = {
    "meta": {
        "setup": RETRIEVAL_SETUP,
        "embed_model": EMBED_MODEL,
        "fingerprint": corpus_fingerprint(chunks),
        "current_threshold": OFFTOPIC_THRESHOLD,
        "score": "max cosine between the English version and the 6 chunks the "
        "live retriever returns (the value the off-topic guardrail checks)",
        "highest_threshold_with_0_false_blocks": highest_safe,
        **run_info(),
    },
    "dev_out_of_scope": ranked("dev", False),
    "dev_in_scope_lowest": ranked("dev", True)[:15],
    "heldout_out_of_scope": ranked("heldout", False),
    "heldout_in_scope_lowest": ranked("heldout", True)[:10],
    "thresholds": {
        str(t): {"dev": blocked(t, "dev"), "heldout": blocked(t, "heldout")}
        for t in CANDIDATES
    },
    "questions": results,
}
OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf-8")

for key in (
    "dev_out_of_scope",
    "dev_in_scope_lowest",
    "heldout_out_of_scope",
    "heldout_in_scope_lowest",
):
    print(key, summary[key])
print("threshold | false blocks dev / held-out | out-of-scope blocked dev / held-out")
for t in CANDIDATES:
    d, h = blocked(t, "dev"), blocked(t, "heldout")
    dev_oos = sum(
        1 for _, r in results.items() if r["group"] == "dev" and not r["in_scope"]
    )
    held_oos = sum(
        1 for _, r in results.items() if r["group"] == "heldout" and not r["in_scope"]
    )
    print(
        f"{t:.2f} | {len(d['in_scope_blocked'])} / {len(h['in_scope_blocked'])} | "
        f"{dev_oos - len(d['out_of_scope_passed'])} / "
        f"{held_oos - len(h['out_of_scope_passed'])}"
    )
print(f"\nhighest threshold with 0 false blocks on dev and held-out: {highest_safe}")
print(f"saved to {OUT}")
