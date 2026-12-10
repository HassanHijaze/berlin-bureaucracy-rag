"""Parity check: the local reranker vs the one hosted by Pinecone, on 40 dev questions.

Both rerank the same 20 hybrid candidates of each question with the same
text per chunk (English version of the question; description + chunk text),
as the app does; the top 6 (cap 2 per file) of each is compared: the same
chunk IDs, the same order, overlap, top-1, the rank correlation of all 20
scores, pairs longer than the local model's 512-token limit (Pinecone cuts at
1,024), and the best semantic score of the top 6 (the off-topic check, 0.20).

No OpenAI calls: the query expansions and query vectors come from the
experiment cache (eval_results/experiments/cache/); the script stops if one
is missing. Pinecone: one rerank request per question (40 of the free
Starter plan's 500 per month), at most one per second (limit: 60 per
minute). Responses are saved, so a rerun makes no requests. The local model
(~2.3 GB) is loaded. Without --yes, the script prints the plan and stops.

40 in-scope dev questions (100.json), evenly spaced and fixed below; never
held-out. Results: eval_results/reranker_parity.json.

usage: python data/eval/reranker_parity.py [--yes]
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from berlin_rag.config import (  # noqa: E402
    CACHE_DIR,
    EMBED_MODEL,
    MAX_PER_SOURCE,
    OFFTOPIC_THRESHOLD,
    PINECONE_RERANK_MODEL,
    RERANK_CANDIDATES,
    RERANK_MAX_LENGTH,
    RERANK_MODEL,
    RERANK_REVISION,
    TOP_K,
    get_settings,
)
from berlin_rag.corpus.descriptions import chunk_key, search_text  # noqa: E402
from berlin_rag.corpus.loading import build_corpus  # noqa: E402
from berlin_rag.provenance import run_info  # noqa: E402
from berlin_rag.retrieval import hybrid  # noqa: E402
from berlin_rag.retrieval.embeddings import (  # noqa: E402
    cached_vectors,
    corpus_fingerprint,
)
from berlin_rag.retrieval.expansion import QueryExpansion  # noqa: E402
from berlin_rag.retrieval.hybrid import Retriever, select_top_k  # noqa: E402
from berlin_rag.retrieval.rerank import (  # noqa: E402
    CrossEncoderScorer,
    PineconeScorer,
    RerankError,
)
from data.eval.experiments.cache import (  # noqa: E402
    CacheMiss,
    Embedder,
    Store,
    load_json,
    save_json,
)
from data.eval.experiments.common import CACHE_DIR as EXPERIMENT_CACHE  # noqa: E402

# Every 92/40th of the 92 in-scope 100.json questions (coverage not "none").
QUESTION_IDS = (
    "q01 q03 q06 q08 q10 q13 q15 q17 q20 q22 q25 q28 q30 q32 q35 q37 q39 q42 "
    "q44 q46 q49 q51 q53 q56 q58 q61 q64 q69 q71 q74 q77 q79 q82 q84 q86 q89 "
    "q91 q93 q96 q98"
).split()
DEV_FILE = Path("data/eval/100.json")
EXPANSIONS = EXPERIMENT_CACHE / "expansions.json"
PINECONE_CACHE = Path("eval_results/reranker_parity_pinecone.json")
OUT = Path("eval_results/reranker_parity.json")
# Free Starter plan: 60 rerank requests per minute.
SECONDS_BETWEEN_CALLS = 1.1


def request_hash(query: str, texts: list[str]) -> str:
    """Fingerprint of one rerank request (query and documents, in order)."""
    payload = json.dumps([query, texts], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compare(local_ids: list[str], pinecone_ids: list[str]) -> dict:
    """How far two top-k lists of chunk IDs agree.

    Args:
        local_ids: The local reranker's top k, best first.
        pinecone_ids: Pinecone's top k, best first.

    Returns:
        ``same_set`` (same IDs), ``same_order`` (same IDs in the same
        order), ``overlap`` (shared IDs / list length) and ``top1``.
    """
    size = max(len(local_ids), len(pinecone_ids)) or 1
    return {
        "same_set": set(local_ids) == set(pinecone_ids),
        "same_order": list(local_ids) == list(pinecone_ids),
        "overlap": len(set(local_ids) & set(pinecone_ids)) / size,
        "top1": bool(local_ids and pinecone_ids and local_ids[0] == pinecone_ids[0]),
    }


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation of two score lists (1.0 = same ranking)."""
    ranks_a = np.argsort(np.argsort(a))
    ranks_b = np.argsort(np.argsort(b))
    if len(a) < 2 or ranks_a.std() == 0 or ranks_b.std() == 0:
        return 1.0
    return float(np.corrcoef(ranks_a, ranks_b)[0, 1])


def top_k(candidates: list, scores: list[float]) -> list:
    """The app's top 6 (cap 2 per file) for one set of reranker scores."""
    return select_top_k(
        [chunk for chunk, *_ in candidates],
        np.array(scores),
        np.array([semantic for _, _, semantic, _ in candidates]),
        np.array([bm25 for _, _, _, bm25 in candidates]),
        TOP_K,
        MAX_PER_SOURCE,
    )


def summarise(rows: dict) -> dict:
    """Totals over all questions (see ``main`` for the row fields)."""
    values = list(rows.values())
    return {
        "questions": len(values),
        "same_top6_ids": sum(r["same_set"] for r in values),
        "same_top6_order": sum(r["same_order"] for r in values),
        "mean_overlap": round(float(np.mean([r["overlap"] for r in values])), 3),
        "same_top1": sum(r["top1"] for r in values),
        "mean_spearman_20": round(float(np.mean([r["spearman"] for r in values])), 3),
        "min_spearman_20": round(min(r["spearman"] for r in values), 3),
        "pairs_over_512_tokens": sum(r["pairs_over_512_tokens"] for r in values),
        "max_best_semantic_diff": round(
            max(
                abs(r["best_semantic_local"] - r["best_semantic_pinecone"])
                for r in values
            ),
            4,
        ),
        "offtopic_decision_differs": [
            q
            for q, r in rows.items()
            if (r["best_semantic_local"] < OFFTOPIC_THRESHOLD)
            != (r["best_semantic_pinecone"] < OFFTOPIC_THRESHOLD)
        ],
        "different_top6": [q for q, r in rows.items() if not r["same_set"]],
        "different_order_only": [
            q for q, r in rows.items() if r["same_set"] and not r["same_order"]
        ],
    }


def main(argv: list[str]) -> int:
    """Run the parity check (see the module docstring)."""
    yes = "--yes" in argv
    questions = {
        q["id"]: q
        for q in json.loads(DEV_FILE.read_text("utf-8"))["questions"]
        if q["id"] in QUESTION_IDS
    }
    missing = [q for q in QUESTION_IDS if q not in questions]
    if missing:
        sys.exit(f"Not in {DEV_FILE}: {missing}")

    # Everything OpenAI would compute must already be cached.
    expansions = load_json(EXPANSIONS, {})
    embedder = Embedder(EMBED_MODEL, Store(EXPERIMENT_CACHE / "cache.sqlite"), True)
    for q in QUESTION_IDS:
        if q not in expansions:
            sys.exit(f"{q}: expansion not cached in {EXPANSIONS}")
        try:
            embedder.query(expansions[q]["english"])
        except CacheMiss as error:
            sys.exit(f"{q}: {error}")
    _, chunks = build_corpus()
    vector_file = CACHE_DIR / f"vectors_{corpus_fingerprint(chunks)}.npy"
    if not vector_file.exists():
        sys.exit(
            f"Vector cache {vector_file} missing; the corpus would be re-embedded."
        )

    key = get_settings().pinecone_api_key
    saved = load_json(PINECONE_CACHE, {})
    to_request = [q for q in QUESTION_IDS if q not in saved]
    print(
        f"{len(QUESTION_IDS)} dev questions, {RERANK_CANDIDATES} candidates each; "
        f"Pinecone {PINECONE_RERANK_MODEL}: {len(to_request)} requests "
        f"({len(QUESTION_IDS) - len(to_request)} saved); no OpenAI calls; "
        f"the local model {RERANK_MODEL} is loaded."
    )
    if to_request and key is None:
        sys.exit("PINECONE_API_KEY is not set (API.env or environment).")
    if not yes:
        print("Dry run: rerun with --yes to rerank.")
        return 0

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL, revision=RERANK_REVISION)
    # The vector file exists (checked above), so this only loads it.
    retriever = Retriever(chunks, cached_vectors(chunks))
    local = CrossEncoderScorer()
    pinecone = PineconeScorer(key.get_secret_value() if key else None)
    current: dict = {}
    hybrid.embed_query = lambda text: current["vector"]

    rows = {}
    for q in QUESTION_IDS:
        english, keywords = expansions[q]["english"], expansions[q]["keywords"]
        current["vector"], _ = embedder.query(english)
        candidates = retriever.search(
            questions[q]["question"],
            k=RERANK_CANDIDATES,
            max_per_source=RERANK_CANDIDATES,
            expansion=QueryExpansion(english, keywords),
        )
        texts = [search_text(chunk) for chunk, *_ in candidates]
        fingerprint = request_hash(english, texts)

        local_scores = local.score(english, texts)
        if saved.get(q, {}).get("request") == fingerprint:
            pinecone_scores = saved[q]["scores"]
        else:
            try:
                pinecone_scores = pinecone.score(english, texts)
            except RerankError as error:
                save_json(PINECONE_CACHE, saved)
                sys.exit(f"{q}: Pinecone failed ({error}); saved answers are kept.")
            saved[q] = {"request": fingerprint, "scores": pinecone_scores}
            save_json(PINECONE_CACHE, saved)
            time.sleep(SECONDS_BETWEEN_CALLS)

        local_top = top_k(candidates, local_scores)
        pinecone_top = top_k(candidates, pinecone_scores)
        local_ids = [chunk_key(chunk) for chunk, *_ in local_top]
        pinecone_ids = [chunk_key(chunk) for chunk, *_ in pinecone_top]
        lengths = [len(tokenizer(english, text)["input_ids"]) for text in texts]
        rows[q] = {
            **compare(local_ids, pinecone_ids),
            "spearman": round(spearman(local_scores, pinecone_scores), 4),
            "pairs_over_512_tokens": sum(n > RERANK_MAX_LENGTH for n in lengths),
            "best_semantic_local": round(max(s for _, _, s, _ in local_top), 4),
            "best_semantic_pinecone": round(max(s for _, _, s, _ in pinecone_top), 4),
            "local_top6": local_ids,
            "pinecone_top6": pinecone_ids,
        }
        print(q, json.dumps({k: rows[q][k] for k in ("same_set", "same_order")}))

    report = {
        "meta": {
            "questions": QUESTION_IDS,
            "candidates": RERANK_CANDIDATES,
            "top_k": TOP_K,
            "cap": MAX_PER_SOURCE,
            "local": f"{RERANK_MODEL} (max {RERANK_MAX_LENGTH} tokens per pair)",
            "local_revision": RERANK_REVISION,
            "pinecone": f"{PINECONE_RERANK_MODEL} (truncate END at 1,024 tokens; "
            "hosted, no revision to pin)",
            "offtopic_threshold": OFFTOPIC_THRESHOLD,
            **run_info(),
        },
        "summary": summarise(rows),
        "questions": rows,
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
