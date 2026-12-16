"""Quality, latency and cost per pipeline component, on dev and held-out.

Two parts, both written to eval_results/component_cost.json (a part that is
not run keeps its saved result):

- retrieval (default, offline): Hit@6, MRR@6, coverage@6 (share of the
  labelled facts in the top 6, ``metrics.aggregate``) and retrieval latency
  of eight variants, on the in-scope dev questions with evidence labels (106)
  and on the in-scope held-out questions with evidence labels (as
  validate.py: without h04 and the misuse tests). Keep/drop verdicts are
  decided on dev; held-out only confirms them. Variants a-d and g use the
  v2 chunks without descriptions, e, f and h the live chunks with
  descriptions: a) semantic only, b) BM25 only, c) hybrid 70/30, d) c +
  reranker on the top 20, e) d + chunk descriptions (the live setup), f) e
  without query expansion (the original question for semantic search, BM25
  and reranker), g) semantic only + reranker on the top 20 (d without BM25),
  h) g + chunk descriptions (e without BM25).
  Chunk vectors, query vectors, expansions and reranker scores come from the
  experiment caches; latency is rebuilt from the call times stored with
  them, as in validate.py. A query vector that is not cached stops the
  script, unless --yes allows embedding it (text-embedding-3-large, well
  under a cent for all questions). The local reranker scores uncached pairs
  for free; a reranker time already stored for a query is kept, so new pairs
  do not change the latency of variants scored before. The per-question top
  20 of every variant (with the file cap) and the chunks holding each
  labelled fact are saved to eval_results/component_rankings.json.
- --answers (paid, needs --yes): one answer run with the live v2 setup,
  logging tokens and cost per step (expansion, injection_check, embedding,
  answer) per question: --set dev (default; the 106 in-scope dev questions,
  used for the verdicts) or --set heldout (the 76 scored held-out questions,
  confirmation only). final_dev.log has no cost lines (usage logging came
  later), so the dev cost needs this run. --dry-run prints the expected cost
  from the costs logged in eval_results/final_heldout.log (h41-h80) and
  stops. Over MAX_COST_USD it refuses.

- --timings (free, reads saved files only): P50/P95 per step (expansion,
  embedding, reranker, answer) from the call times in
  eval_results/final_dev.log; the P50/P95 full-answer time and the mean
  tokens per step of each saved answer run; and the tokens of the full live
  corpus (all chunk texts) with the answer model's tiktoken encoding. The
  query expansion runs before retrieval, so its time is the latency it adds;
  the retrieval part does not include it.

- --fixes (free, reads component_rankings.json only): dev questions where a
  chunk holding a labelled fact is outside the top 6 of c) and inside the
  top 6 of d), i.e. what the reranker fixes.

Run one part at a time: each loads the results file and saves it back.

usage: python eval/component_cost.py [--answers [--set dev|heldout] | --timings
                                     | --fixes] [--dry-run] [--yes]
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval_results" / "component_cost.json"
RANKINGS = ROOT / "eval_results" / "component_rankings.json"
SUMMARY = ROOT / "eval_results" / "heldout_summary.json"
FINAL_LOG = ROOT / "eval_results" / "final_heldout.log"
DEV_LOG = ROOT / "eval_results" / "final_dev.log"
HELDOUT = ROOT / "data" / "eval" / "heldout.json"
# The final runs (final_*) are read only: the answer run logs to the
# terminal and saves only to OUT.
FINAL_RUN_PREFIX = "final_"
STEPS = ("expansion", "injection_check", "embedding", "answer")
MAX_COST_USD = 3.0
USAGE_LINE = re.compile(r"Usage (\w+) \([^)]*\): .*cost \$([0-9.]+)")
TIMING_LINE = re.compile(r"Timing ([a-z -]+): ([0-9.]+) s")
# Length of the saved per-question ranking (the reranker pool).
RANKED = 20
ROW_KEYS = ("hit", "mrr", "coverage", "n", "latency_p50", "latency_p95", "stage_p50")
# (label, index kind, fusion, rerank pool, with expansion)
VARIANTS = (
    ("a) semantic only", "plain", "w100", 0, True),
    ("b) BM25 only", "plain", "w0", 0, True),
    ("c) hybrid 70/30", "plain", "w70", 0, True),
    ("d) + reranker, top 20", "plain", "w70", 20, True),
    ("e) + chunk descriptions (live)", "described", "w70", 20, True),
    ("f) live without query expansion", "described", "w70", 20, False),
    ("g) semantic only + reranker, top 20", "plain", "w100", 20, True),
    ("h) g + chunk descriptions", "described", "w100", 20, True),
)
FIX_BEFORE = "c) hybrid 70/30"
FIX_AFTER = "d) + reranker, top 20"


class KeepFirstTime:
    """A cache store that never replaces a stored reranker time.

    ``Store.put_time`` replaces the time of a query. When a new variant
    scores only a few new pairs for a query that is already timed, that would
    swap the stored time (and the latency of variants scored before) for the
    time of a small batch. Everything else goes to the wrapped store.
    """

    def __init__(self, store: object) -> None:
        """Wrap a store.

        Args:
            store: The cache store (``eval.experiments.cache.Store``).
        """
        self._store = store

    def __getattr__(self, name: str) -> object:
        """Every other attribute comes from the wrapped store."""
        return getattr(self._store, name)

    def put_time(
        self, model: str, query: str, scope: str, seconds: float, pairs: int
    ) -> None:
        """Store a reranker time only if none is stored for this query yet."""
        if self._store.get_time(model, query, scope) is None:
            self._store.put_time(model, query, scope, seconds, pairs)


def chunk_id(chunk: dict) -> str:
    """A chunk's readable id: ``file#index`` (index within its file)."""
    return f"{chunk['source']}#{chunk['index']}"


def ranked_ids(
    rankings: dict[str, list[int]], chunks: list[dict]
) -> dict[str, list[list]]:
    """Per-question rankings as [rank, chunk id] pairs, best first.

    Args:
        rankings: Question id -> chunk positions, best first.
        chunks: The index's chunks, by position.

    Returns:
        Question id -> ``[[1, "file#i"], [2, ...], ...]``.
    """
    return {
        qid: [[rank, chunk_id(chunks[p])] for rank, p in enumerate(order, start=1)]
        for qid, order in rankings.items()
    }


def evidence_ids(
    facts: dict[str, list[set[int]]], chunks: list[dict]
) -> dict[str, list[list[str]]]:
    """The chunks holding each labelled fact, as chunk ids.

    Args:
        facts: Question id -> one set of chunk positions per fact.
        chunks: The index's chunks, by position.

    Returns:
        Question id -> one sorted list of chunk ids per fact.
    """
    return {
        qid: [sorted(chunk_id(chunks[p]) for p in fact) for fact in per_fact]
        for qid, per_fact in facts.items()
    }


def rank_of(ranking: list[list], chunk: str) -> int | None:
    """The rank of a chunk id in a saved ranking, or None if not in it."""
    return next((rank for rank, cid in ranking if cid == chunk), None)


def reranker_fixes(
    before: dict[str, list[list]],
    after: dict[str, list[list]],
    evidence: dict[str, list[list[str]]],
    k: int = 6,
) -> list[dict]:
    """Questions where a chunk holding a fact moves into the top k.

    A fact counts only if none of its chunks is in the top k before and one
    is in the top k after (the fact itself was missing, not just a copy).

    Args:
        before: Saved rankings without the reranker (``ranked_ids``).
        after: Saved rankings with the reranker.
        evidence: Chunk ids per fact (``evidence_ids``).
        k: The cut, 6 in the live setup.

    Returns:
        One row per fixed fact: ``id``, ``chunk``, ``before`` (rank, or None
        if outside the saved ranking) and ``after``.
    """
    fixes = []
    for qid, per_fact in evidence.items():
        if qid not in before or qid not in after:
            continue
        for fact in per_fact:
            ranks_before = [rank_of(before[qid], c) for c in fact]
            if any(r is not None and r <= k for r in ranks_before):
                continue
            moved = [
                (rank_of(after[qid], c), c, r)
                for c, r in zip(fact, ranks_before, strict=True)
            ]
            moved = [m for m in moved if m[0] is not None and m[0] <= k]
            if moved:
                rank, chunk, old = min(moved)
                fixes.append({"id": qid, "chunk": chunk, "before": old, "after": rank})
    return fixes


def parse_usage_log(lines: list[str]) -> dict[str, dict]:
    """Calls and dollars per step from the ``Usage ...`` lines of a run log.

    Args:
        lines: Log lines, e.g. of eval_results/final_heldout.log.

    Returns:
        Step -> ``calls`` and ``cost_usd`` (rounded to 6 digits).
    """
    steps: dict[str, dict] = {}
    for line in lines:
        match = USAGE_LINE.search(line)
        if not match:
            continue
        step = steps.setdefault(match[1], {"calls": 0, "cost_usd": 0.0})
        step["calls"] += 1
        step["cost_usd"] = round(step["cost_usd"] + float(match[2]), 6)
    return steps


def parse_timing_log(lines: list[str]) -> dict[str, dict]:
    """Calls, P50 and P95 seconds per step from the ``Timing ...`` lines.

    Args:
        lines: Log lines, e.g. of eval_results/final_dev.log.

    Returns:
        Step -> ``n``, ``p50`` and ``p95`` (seconds, 3 digits).
    """
    from eval.experiments.metrics import percentile_pair

    seconds: dict[str, list[float]] = {}
    for line in lines:
        match = TIMING_LINE.search(line)
        if match:
            seconds.setdefault(match[1], []).append(float(match[2]))
    summary = {}
    for step, values in seconds.items():
        p50, p95 = percentile_pair(values)
        summary[step] = {"n": len(values), "p50": p50, "p95": p95}
    return summary


def answer_seconds(per_question: list[dict]) -> dict:
    """P50 and P95 of the full-answer time of an answer run.

    Args:
        per_question: Rows with ``seconds`` (one ``generate`` call each).

    Returns:
        ``n``, ``p50`` and ``p95`` (seconds, 3 digits; None if empty).
    """
    from eval.experiments.metrics import percentile_pair

    p50, p95 = percentile_pair([row["seconds"] for row in per_question])
    return {"n": len(per_question), "p50": p50, "p95": p95}


def mean_tokens(per_question: list[dict]) -> dict[str, dict]:
    """Mean input and output tokens per question for each step and in total.

    A question without a call for a step counts as 0 tokens for it.

    Args:
        per_question: ``usage_delta`` results, one per question.

    Returns:
        Step -> ``input`` and ``output`` (means, 1 digit), plus ``total``.
    """
    count = len(per_question) or 1
    means = {}
    for step in STEPS:
        calls = [usage["steps"].get(step) or {} for usage in per_question]
        means[step] = {
            kind: round(sum(c.get(f"{kind}_tokens", 0) for c in calls) / count, 1)
            for kind in ("input", "output")
        }
    means["total"] = {
        kind: round(sum(means[step][kind] for step in STEPS), 1)
        for kind in ("input", "output")
    }
    return means


def corpus_tokens(texts: list[str], encode: object) -> int:
    """Tokens of all chunk texts together, as the answer model would see them.

    Args:
        texts: The chunk texts.
        encode: A tokenizer function, text -> token list.

    Returns:
        The total token count.
    """
    return sum(len(encode(text)) for text in texts)


def corpus_token_summary() -> dict:
    """Token count of the full live corpus with the answer model's encoding."""
    import tiktoken

    from berlin_rag.config import CHAT_MODEL
    from berlin_rag.corpus.loading import build_corpus

    try:
        encoding = tiktoken.encoding_for_model(CHAT_MODEL)
        chosen = f"tiktoken encoding_for_model({CHAT_MODEL!r})"
    except KeyError:
        # Not in this tiktoken version's model table: the encoding of the
        # current OpenAI chat models.
        encoding = tiktoken.get_encoding("o200k_base")
        chosen = f"o200k_base ({CHAT_MODEL} not in tiktoken's model table)"
    _, chunks = build_corpus()
    return {
        "chunks": len(chunks),
        "tokens": corpus_tokens([c["text"] for c in chunks], encoding.encode),
        "encoding": encoding.name,
        "how": chosen,
        "model": CHAT_MODEL,
        "text": "chunk text as the answer model sees it (without descriptions)",
    }


def expected_cost(steps: dict[str, dict], questions: int) -> float:
    """Dollars for a number of questions at the logged cost per question.

    A question is counted by its injection check, which runs once for every
    question not blocked by a strong pattern.

    Args:
        steps: Output of ``parse_usage_log``.
        questions: Questions to price.

    Returns:
        The expected cost in dollars (0 if the log has no injection checks).
    """
    logged = steps.get("injection_check", {}).get("calls", 0)
    if not logged:
        return 0.0
    total = sum(step["cost_usd"] for step in steps.values())
    return round(total / logged * questions, 4)


def mean_cents(per_question: list[dict]) -> dict[str, float]:
    """Mean cents per question for each step and in total.

    A question without a call for a step (e.g. blocked before the answer)
    counts as 0 cents for it.

    Args:
        per_question: ``usage_delta`` results, one per question.

    Returns:
        Step -> mean cents (4 digits), plus ``total``.
    """
    if not per_question:
        return {step: 0.0 for step in (*STEPS, "total")}
    means = {}
    for step in STEPS:
        dollars = [
            (usage["steps"].get(step) or {}).get("cost_usd") or 0.0
            for usage in per_question
        ]
        means[step] = round(100 * sum(dollars) / len(per_question), 4)
    means["total"] = round(sum(means[step] for step in STEPS), 4)
    return means


def scored_ids(summary: dict) -> list[str]:
    """The ids of the scored held-out questions (all v2 verdict lists)."""
    verdicts = summary["v2"]["answers"]["verdicts"]
    return sorted(qid for ids in verdicts.values() for qid in ids)


def load_saved() -> dict:
    """The saved results, or an empty dict."""
    return json.loads(OUT.read_text("utf-8")) if OUT.exists() else {}


def save(results: dict, path: Path = OUT, indent: int | None = 2) -> None:
    """Write the results file; never a final run file.

    Args:
        results: The results to write.
        path: The output file (component_cost.json).
        indent: JSON indent; None writes one line (the rankings file).

    Raises:
        SystemExit: If the path is a final run file (``final_*``), e.g.
            final_dev_answers.jsonl or final_dev.log.
    """
    if path.name.startswith(FINAL_RUN_PREFIX):
        raise SystemExit(f"{path} is a final run file; it is never written.")
    path.write_text(json.dumps(results, indent=indent, ensure_ascii=False), "utf-8")


def score_variants(
    questions: list[dict],
    env: object,
    expansions: dict,
    query_embedder: object,
    reranker: object,
) -> tuple[list[dict], dict]:
    """Score every retrieval variant on one question set.

    Args:
        questions: In-scope questions with evidence labels in ``env.labels``.
        env: The experiment environment, with the labels of this set.
        expansions: Saved expansions of this set.
        query_embedder: Cached query embeddings of this set.
        reranker: Cached reranker scores of this set.

    Returns:
        One row per variant (settings, Hit@6, MRR@6, coverage@6, n and
        retrieval latency), and the saved rankings: ``rankings`` (variant ->
        question -> top 20 as [rank, chunk id], with the file cap) and
        ``evidence`` (index kind -> question -> chunk ids per fact).
    """
    from eval.experiments import stages
    from eval.experiments.cache import CacheMiss, Embedder
    from eval.experiments.validate import plain_settings, setup_settings

    live = setup_settings("v2")
    indexes = {"plain": plain_settings()["index"], "described": live["index"]}
    chunk_embedder = Embedder(live["model"], env.store, offline=True)
    ids = {q["id"] for q in questions}
    rows = []
    saved: dict = {"rankings": {}, "evidence": {}}
    for kind, index in indexes.items():
        chunks = stages.index_chunks(index, env)
        try:
            prepared = stages.prepare(index, chunks, chunk_embedder, env)
        except CacheMiss as error:
            raise SystemExit(f"Chunk vectors not cached: {error}") from error
        saved["evidence"][kind] = evidence_ids(
            {q: f for q, f in prepared.facts.items() if q in ids}, chunks
        )
        for label, variant_kind, fusion, pool, expanded in VARIANTS:
            if variant_kind != kind:
                continue
            config = (fusion, pool, live["top_k"], live["cap"], live["twins"])
            # Same ranking cut at 20: select() is greedy, so its first
            # top_k chunks are the scored top_k.
            longer = (fusion, pool, RANKED, live["cap"], live["twins"])
            try:
                both = stages.evaluate(
                    prepared,
                    questions,
                    [config, longer],
                    query_embedder,
                    env,
                    live["query_form"],
                    expansions if expanded else None,
                    reranker,
                )
            except CacheMiss as error:
                raise SystemExit(
                    f"{label}: not cached ({error}); --yes embeds the missing "
                    "query vectors (well under a cent)."
                ) from error
            scored = both[config]
            saved["rankings"][label] = ranked_ids(both[longer]["rankings"], chunks)
            rows.append(
                {
                    "variant": label,
                    "index": index,
                    "fusion": fusion,
                    "rerank": pool,
                    "expansion": expanded,
                    **{key: scored[key] for key in ROW_KEYS},
                }
            )
            print(
                f"  {label}: Hit@6 {scored['hit']:.1%}, MRR@6 {scored['mrr']:.3f}, "
                f"coverage@6 {scored['coverage']:.3f}, P50 {scored['latency_p50']} s"
            )
    return rows, saved


def retrieval_part(yes: bool) -> tuple[dict, dict]:
    """Score the retrieval variants on dev and held-out (offline unless --yes).

    Returns:
        The results for component_cost.json and the rankings for
        component_rankings.json.
    """
    import dataclasses

    from berlin_rag.provenance import run_info
    from eval.experiments import stages
    from eval.experiments.cache import Embedder, Reranker, Store, load_json
    from eval.experiments.common import load_labels
    from eval.experiments.validate import (
        HELDOUT_EXPANSIONS,
        HELDOUT_LABELS,
        HELDOUT_STORE,
        TUNED_ON,
        load_heldout,
        setup_settings,
    )

    env = stages.make_env(offline=True)
    live = setup_settings("v2")

    print(f"dev ({len(env.in_scope)} questions)")
    reranker_model = env.grid["models"]["reranker"]
    dev, dev_saved = score_variants(
        env.in_scope,
        env,
        stages.load_expansions(),
        Embedder(live["model"], env.store, offline=not yes),
        Reranker(reranker_model, KeepFirstTime(env.store)),
    )

    questions = [q for q in load_heldout() if q["id"] not in TUNED_ON]
    held_env = dataclasses.replace(
        env, labels=load_labels(HELDOUT_LABELS), in_scope=questions
    )
    store = Store(HELDOUT_STORE)
    print(f"held-out ({len(questions)} questions)")
    heldout, heldout_saved = score_variants(
        questions,
        held_env,
        load_json(HELDOUT_EXPANSIONS, {}),
        Embedder(live["model"], store, offline=not yes),
        Reranker(reranker_model, KeepFirstTime(store)),
    )
    rankings = {
        "meta": {
            "ranking": f"top {RANKED} per question with the file cap "
            f"({live['cap']}), as [rank, chunk id]; the first {live['top_k']} "
            "are the scored top 6",
            "chunk_id": "file#index (index of the chunk within its file)",
            "evidence": "per question, per labelled fact, the chunks whose "
            "text holds it; per index kind (plain: a-d, g; described: e, f, h)",
        },
        "dev": dev_saved,
        "heldout": heldout_saved,
    }
    results = {
        "meta": {
            "dev_questions": len(env.in_scope),
            "heldout_questions": len(questions),
            "heldout_left_out": list(TUNED_ON) + ["misuse tests"],
            "top_k": live["top_k"],
            "cap": live["cap"],
            "verdicts": "decided on dev; held-out only confirms",
            "latency": "retrieval only, rebuilt from the call times stored in "
            "the caches (as validate.py); expansion time not included; every "
            "variant includes the query embedding time",
            **run_info(),
        },
        "dev": dev,
        "heldout": heldout,
    }
    return results, rankings


def answer_cases(question_set: str) -> list[dict]:
    """The questions of an answer run: ``id`` and ``question``.

    dev: the in-scope dev questions with evidence labels (as the retrieval
    part); heldout: the scored held-out questions.
    """
    if question_set == "dev":
        from eval.experiments.common import load_dev_questions

        return load_dev_questions()[0]
    ids = set(scored_ids(json.loads(SUMMARY.read_text("utf-8"))))
    return [
        {"id": c["id"], "question": c["question"]}
        for c in json.loads(HELDOUT.read_text("utf-8"))["questions"]
        if c["id"] in ids
    ]


def answers_part(results: dict, question_set: str) -> dict:
    """One paid answer run of a question set, cost per step per question."""
    import logging

    from berlin_rag.config import RERANK_CANDIDATES, RETRIEVAL_SETUP, VECTOR_STORE
    from berlin_rag.generation.answer import AnswerGenerator, load_answer_generator
    from berlin_rag.provenance import run_info
    from berlin_rag.usage import usage_delta, usage_totals

    logging.basicConfig(level=logging.INFO)
    assert RETRIEVAL_SETUP == "v2" and VECTOR_STORE == "qdrant"
    assert RERANK_CANDIDATES == 20
    cases = answer_cases(question_set)
    base = load_answer_generator()
    generator = AnswerGenerator(
        base.retriever, cache=None, prompt_version="v2", guardrails=True
    )
    answers = results.setdefault("answers", {})
    saved = answers.get(question_set, {}).get("per_question", [])
    done = {row["id"] for row in saved}
    per_question = list(saved)
    for case in cases:
        if case["id"] in done:
            continue
        before = usage_totals()
        start = time.perf_counter()
        generator.generate(case["question"])
        seconds = round(time.perf_counter() - start, 2)
        usage = usage_delta(before, usage_totals())
        per_question.append({"id": case["id"], "seconds": seconds, "usage": usage})
        answers[question_set] = {"per_question": per_question}
        save(results)
    return {
        "meta": {"questions": len(per_question), **run_info()},
        "mean_cents": mean_cents([row["usage"] for row in per_question]),
        "per_question": per_question,
    }


def main() -> None:
    """Run the requested part and save the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers", action="store_true", help="paid answer run")
    parser.add_argument(
        "--set",
        dest="question_set",
        choices=["dev", "heldout"],
        default="dev",
        help="question set of the answer run (default dev)",
    )
    parser.add_argument(
        "--timings", action="store_true", help="step timings from final_dev.log"
    )
    parser.add_argument(
        "--fixes", action="store_true", help="what the reranker fixes (dev)"
    )
    parser.add_argument("--dry-run", action="store_true", help="print cost, stop")
    parser.add_argument("--yes", action="store_true", help="allow paid calls")
    arguments = parser.parse_args()
    if arguments.fixes:
        saved = json.loads(RANKINGS.read_text("utf-8"))["dev"]
        fixes = reranker_fixes(
            saved["rankings"][FIX_BEFORE],
            saved["rankings"][FIX_AFTER],
            saved["evidence"]["plain"],
        )
        for fix in fixes:
            print(f"{fix['id']}: {fix['chunk']} rank {fix['before']} -> {fix['after']}")
        print(f"{len(fixes)} facts moved into the top 6 ({FIX_BEFORE} -> {FIX_AFTER})")
        return
    results = load_saved()

    if arguments.timings:
        lines = DEV_LOG.read_text("utf-8").splitlines()
        results["logged_timings"] = {
            "source": "eval_results/final_dev.log (final dev run, live setup)",
            "steps": parse_timing_log(lines),
        }
        for run in results.get("answers", {}).values():
            rows = run.get("per_question", [])
            run["seconds"] = answer_seconds(rows)
            run["mean_tokens"] = mean_tokens([row["usage"] for row in rows])
        results["corpus_tokens"] = corpus_token_summary()
    elif arguments.answers:
        questions = len(answer_cases(arguments.question_set))
        lines = FINAL_LOG.read_text("utf-8").splitlines()
        cost = expected_cost(parse_usage_log(lines), questions)
        print(
            f"Answer run ({arguments.question_set}): {questions} questions, "
            f"expected about ${cost:.2f}."
        )
        if arguments.dry_run:
            return
        if cost > MAX_COST_USD:
            raise SystemExit(f"Expected cost over ${MAX_COST_USD:.2f}; stopping.")
        if not arguments.yes:
            raise SystemExit("Paid run: add --yes to start it.")
        run = answers_part(results, arguments.question_set)
        results.setdefault("answers", {})[arguments.question_set] = run
    else:
        if arguments.dry_run:
            print("Retrieval part: offline from the caches; nothing to pay.")
            return
        results["retrieval"], rankings = retrieval_part(arguments.yes)
        save(rankings, RANKINGS, indent=None)
        print(f"wrote {RANKINGS}")
    save(results)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
