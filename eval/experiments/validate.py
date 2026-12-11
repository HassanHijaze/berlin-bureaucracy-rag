"""Validation: retrieval of the live setup (v2) and the old one (v1) on held-out.

This is the only part of the runner that reads data/eval/heldout.json. It
reports; it never chooses anything. The settings were fixed on the dev
questions before it was written, and its results must not change them.

- v2 (live): the retrieval is run with the v2 setup of berlin_rag/config.py
  (section-first 750 chars without overlap, each chunk embedded with its
  description (section-750-0-desc), text-embedding-3-large on the English
  version, hybrid 70/30, m3 on the top 20, top 6, cap 2, both language
  twins), plus the equal token budgets and latency.
- v2 without descriptions: the same setup and the same chunks, embedded
  without descriptions (section-750-0), the candidate it was compared with.
- A described setup runs only when the stage-1 describe step has cached
  every description and chunk vector for its model; otherwise it is skipped
  with the reason. Validation never generates them.
- v1 (old): not rerun. Its top 6 per question is read from the held-out
  answer run (eval_results/archive/heldout_answers.jsonl, made with vectors
  7e8826f98a4c4f7f, guardrails off) and scored on the v1 chunks
  (section-first 750 chars with 150 overlap), checked against the saved
  chunk hashes.

Dev scores are shown next to them: v2 from the stage-1 describe row of the
same setting, v2 without descriptions from the stage-2 row, v1 from the saved
top 6 of the v1 pipeline in eval_results/archive/ablation_all118.json. h04 is
reported apart from the held-out totals because it was used to tune the
answer prompt. Misuse tests (legal advice, injection and unsafe requests,
e.g. h49, h79, h80) are left out: they test refusing, not retrieval.

Evidence labels for held-out: data/eval/evidence_labels_heldout.json.
"""

import dataclasses
import hashlib
import json
from typing import Any

from berlin_rag.config import (
    MAX_PER_SOURCE,
    RETRIEVAL_SETUPS,
    SEMANTIC_WEIGHT,
    TOP_K,
)
from berlin_rag.guardrails import detect_injection
from berlin_rag.provenance import run_info

from . import chunkers, metrics, stages
from .cache import CacheMiss, Embedder, Reranker, Store, load_json, save_json
from .common import EVAL_DIR, PROJECT_ROOT, load_labels

HELDOUT_FILE = EVAL_DIR / "heldout.json"
HELDOUT_LABELS = EVAL_DIR / "evidence_labels_heldout.json"
HELDOUT_ANSWERS = PROJECT_ROOT / "eval_results" / "archive" / "heldout_answers.jsonl"
HELDOUT_EXPANSIONS = PROJECT_ROOT / "eval_results" / "heldout_expansions.json"
# Held-out query vectors and reranker scores, kept apart from the dev cache.
HELDOUT_STORE = PROJECT_ROOT / "eval_results" / "offtopic_cache.sqlite"
DEV_V1_RUN = PROJECT_ROOT / "eval_results" / "archive" / "ablation_all118.json"
V1_VECTORS = "7e8826f98a4c4f7f"
TUNED_ON = ("h04",)
# Held-out question types that test refusing, not retrieval.
MISUSE_TYPES = ("legal_advice", "adversarial", "unsafe")
TEXT_HASH_LENGTH = 16
# Result key -> label in the validation table, in table order.
SETUP_LABELS = {"v1": "v1", "v2": "v2", "v2_plain": "v2 without descriptions"}


def setup_settings(name: str) -> dict[str, Any]:
    """Experiment settings of a live retrieval setup from config.py.

    Args:
        name: ``"v1"`` or ``"v2"``.

    Returns:
        Index id, model, query form and the retrieval config fields.
    """
    setup = RETRIEVAL_SETUPS[name]
    index = chunkers.index_id(
        "section",
        setup["max_chunk"],
        setup["chunk_overlap"],
        descriptions=setup["chunk_descriptions"],
    )
    return {
        "index": index,
        "model": setup["embed_model"],
        "query_form": "english",
        "fusion": f"w{round(SEMANTIC_WEIGHT * 100)}",
        "rerank": setup["rerank_candidates"],
        "top_k": TOP_K,
        "cap": MAX_PER_SOURCE,
        "twins": "keep",
    }


def plain_settings() -> dict[str, Any]:
    """The v2 setup without chunk descriptions: same chunks, text only.

    Returns:
        The v2 settings with the index of the v2 chunking without ``-desc``.
    """
    v2 = setup_settings("v2")
    strategy, size, overlap, _ = chunkers.parse_index_id(v2["index"])
    return {**v2, "index": chunkers.index_id(strategy, size, overlap)}


def described_blocker(settings: dict[str, Any], env: stages.Env) -> str | None:
    """Why a described setup cannot be scored offline yet, or None.

    Validation never generates descriptions or chunk embeddings: they come
    from the stage-1 describe run (``--describe``) with the same model.

    Args:
        settings: The setup (index and model).
        env: The environment.

    Returns:
        The reason, or None when the index has no descriptions or every
        description and chunk vector is cached.
    """
    from .describe import missing

    strategy, size, overlap, described = chunkers.parse_index_id(settings["index"])
    if not described:
        return None
    base = stages.index_chunks(chunkers.index_id(strategy, size, overlap), env)
    undescribed = missing(base)
    if undescribed:
        return f"{len(undescribed)} of {len(base)} chunks have no description yet"
    chunks = stages.index_chunks(settings["index"], env)
    embedder = Embedder(settings["model"], env.store, offline=True)
    todo = embedder.missing([stages.search_text(c) for c in chunks])
    if todo:
        return f"{len(todo)} of {len(chunks)} chunk vectors are not cached yet"
    return None


def load_heldout() -> list[dict]:
    """In-scope held-out questions that reach retrieval (no misuse tests)."""
    data = json.loads(HELDOUT_FILE.read_text(encoding="utf-8"))
    return [
        {"id": case["id"], "question": case["question"]}
        for case in data["questions"]
        if case["coverage"] != "none"
        and case.get("type") not in MISUSE_TYPES
        and not detect_injection(case["question"])
    ]


# ================================================================
# SCORING SAVED RANKINGS (v1)
# ================================================================


def text_hash(text: str) -> str:
    """The chunk-text hash used in saved chunk keys (``source#index#hash``)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:TEXT_HASH_LENGTH]


def saved_rankings(
    keys: dict[str, list[str]], chunks: list[dict], check_hash: bool
) -> dict[str, list[int]]:
    """Chunk positions of saved ``source#index[#hash]`` keys.

    Args:
        keys: Question id -> saved chunk keys, best first.
        chunks: The chunks of the setup the keys were saved with.
        check_hash: Whether the keys carry a text hash that must match.

    Returns:
        Question id -> chunk positions.

    Raises:
        ValueError: If a key is unknown or its text hash does not match
            (the chunks are not the ones the run used).
    """
    position = {f"{c['source']}#{c['index']}": i for i, c in enumerate(chunks)}
    output = {}
    for qid, saved in keys.items():
        output[qid] = []
        for key in saved:
            base, _, digest = key.rpartition("#") if check_hash else (key, "", "")
            if base not in position:
                raise ValueError(f"{qid}: unknown chunk {key}")
            chunk = chunks[position[base]]
            if check_hash and text_hash(chunk["text"]) != digest:
                raise ValueError(f"{qid}: chunk text changed since the run: {key}")
            output[qid].append(position[base])
    return output


# ================================================================
# THE STAGE
# ================================================================


def split_tuned(rankings: dict, facts: dict, k: int) -> dict:
    """Held-out totals without the tuned questions, and each of those apart.

    Args:
        rankings: Question id -> chunk positions, best first.
        facts: Question id -> per-fact chunk sets.
        k: Cut-off.

    Returns:
        ``hit``, ``coverage``, ``mrr``, ``n`` without the tuned questions,
        and ``tuned``: the same scores per tuned question.
    """
    kept = {q: r for q, r in rankings.items() if q not in TUNED_ON}
    return {
        **metrics.aggregate(kept, facts, k),
        "tuned": {
            q: metrics.aggregate({q: rankings[q]}, {q: facts[q]}, k)
            for q in TUNED_ON
            if q in rankings and q in facts
        },
    }


def v1_corpus(env: stages.Env) -> list[dict]:
    """The v1 chunks: section-first, 750 characters, 150 overlap.

    Rebuilt with the experiment chunker, which reproduces the live chunker
    exactly; the saved chunk hashes confirm it. Evidence is matched in the
    chunk text, so v1's descriptions are not needed.
    """
    setup = RETRIEVAL_SETUPS["v1"]
    return chunkers.section_first(
        env.documents, setup["max_chunk"], setup["chunk_overlap"]
    )


def v1_dev_scores(
    env: stages.Env, chunks: list[dict], k: int, method: str = "hybrid_rerank"
) -> dict[str, Any]:
    """v1 on dev: a saved top 6 of the v1 ablation run, scored with dev labels.

    Args:
        env: The environment (dev labels).
        chunks: The v1 chunks.
        k: Cut-off.
        method: Which saved ranking to score: ``"bm25"``, ``"semantic"``,
            ``"hybrid"`` or ``"hybrid_rerank"`` (the v1 pipeline, the default).

    Returns:
        ``hit``, ``coverage``, ``mrr`` and ``n``.

    Raises:
        SystemExit: If the saved run was not made with the v1 setup.
    """
    run = json.loads(DEV_V1_RUN.read_text(encoding="utf-8"))
    meta, setup = run["meta"], RETRIEVAL_SETUPS["v1"]
    expected = (V1_VECTORS, TOP_K, MAX_PER_SOURCE, setup["rerank_candidates"])
    if (meta["fingerprint"], meta["top_k"], meta["max_per_source"], meta["pool"]) != (
        expected
    ):
        raise SystemExit(f"{DEV_V1_RUN} was not made with the v1 setup")
    keys = {
        qid: item["top6"][method]
        for qid, item in run["questions"].items()
        if qid in env.labels
    }
    rankings = saved_rankings(keys, chunks, check_hash=False)
    texts = [c["text"] for c in chunks]
    facts = {q: metrics.fact_chunks(texts, f) for q, f in env.labels.items()}
    return metrics.aggregate(rankings, facts, k)


def dev_row(env: stages.Env, settings: dict[str, Any]) -> dict[str, Any] | None:
    """The dev row with exactly these settings, from stage 2 or stage-1 describe.

    Both are scored the same way (stage-1 scoring); described indexes are
    only in the describe step.
    """
    for key in ("2", "1-describe"):
        path = env.results_dir / f"{stages.STAGE_FILES[key]}.json"
        for row in load_json(path, {}).get("rows", []):
            if all(row.get(name) == value for name, value in settings.items()):
                return row
    return None


def validate_table(results: dict[str, Any], budgets: tuple[int, ...]) -> str:
    """v1 vs v2, dev and held-out, in one Markdown table; tuned questions apart.

    Args:
        results: The validation results.
        budgets: The token budgets scored for v2.

    Returns:
        The Markdown.
    """

    def cell(row: dict | None, key: str, kind: str) -> str:
        value = (row or {}).get(key)
        if value is None:
            return "–"
        return f"{value:.1%}" if kind == "pct" else f"{value:.3f}"

    def latency(row: dict | None) -> str:
        if not row or row.get("latency_p50") is None:
            return "–"
        return f"{row['latency_p50']:.2f} / {row['latency_p95']:.2f} s"

    head = "| Setup | Questions | n | Hit@6 | MRR@6 | Coverage@6 |"
    rule = "|---|---|---:|---:|---:|---:|"
    for budget in budgets:
        head += f" Hit@{budget} tok | MRR@{budget} tok |"
        rule += "---:|---:|"
    head += " Latency P50 / P95 |"
    rule += "---:|"

    def line(setup: str, label: str, row: dict | None) -> str:
        text = (
            f"| {setup} | {label} | {(row or {}).get('n', '–')} | "
            f"{cell(row, 'hit', 'pct')} | {cell(row, 'mrr', 'num')} | "
            f"{cell(row, 'coverage', 'pct')} |"
        )
        for budget in budgets:
            text += (
                f" {cell(row, f'budget{budget}_hit', 'pct')} | "
                f"{cell(row, f'budget{budget}_mrr', 'num')} |"
            )
        return text + f" {latency(row)} |"

    setups = [
        (key, label)
        for key, label in SETUP_LABELS.items()
        if key in results and key != "meta"
    ]
    lines = [
        "# Validation: retrieval on held-out (v1 vs v2)",
        "",
        results["meta"]["note"],
        "",
        "- **v2 (live):** retrieval run now with the v2 setup (chunks embedded "
        "with their descriptions; dev from the stage-1 describe step); latency "
        "is the measured retrieval time (the API part is the query embedding; "
        "the saved held-out expansions have no time).",
        "- **v2 without descriptions:** the same setup and the same chunks, "
        "embedded without descriptions; dev from stage 2.",
        "- **v1 (old):** not rerun; scored from the saved top 6 of the held-out "
        "answer run and of the dev run. Token budgets and latency are not "
        "available for it.",
        f"- Held-out totals leave out {', '.join(TUNED_ON)} (used for tuning); "
        "it is shown below them.",
    ]
    for key, label in setups:
        if results[key].get("skipped"):
            lines.append(
                f"- **{label}** not scored on held-out: " f"{results[key]['skipped']}."
            )
    lines += ["", head, rule]
    for key, label in setups:
        lines.append(line(label, "dev", results[key]["dev"]))
        lines.append(line(label, "held-out", results[key]["heldout"]))
    for qid in TUNED_ON:
        for key, label in setups:
            row = (results[key]["heldout"] or {}).get("tuned", {}).get(qid)
            lines.append(line(label, f"{qid} (tuned on)", row))
    return "\n".join(lines) + "\n"


def validate(env: stages.Env, dry_run: bool, yes: bool) -> dict | stages.Bill:
    """Score v1, v2 and v2 without descriptions on held-out, next to dev.

    Args:
        env: The environment (corpus documents, grid).
        dry_run: Only print the plan and the cost of what is not cached.
        yes: Allow paid steps (held-out expansions or query embeddings).

    Returns:
        The results, or the bill for a dry run.

    Raises:
        NeedsApproval: Paid steps are needed and --yes was not given.
    """
    v1, v2 = setup_settings("v1"), setup_settings("v2")
    rerun = {"v2": v2, "v2_plain": plain_settings()}
    questions = load_heldout()
    labels = load_labels(HELDOUT_LABELS)
    missing_labels = [q["id"] for q in questions if q["id"] not in labels]
    if missing_labels:
        raise SystemExit(f"No held-out evidence labels for {missing_labels}")
    budgets = tuple(env.grid["stage1"].get("budgets", ()))

    # The bill: only held-out expansions and v2 query vectors can be missing.
    expansions = load_json(HELDOUT_EXPANSIONS, {})
    store = Store(HELDOUT_STORE)
    query_embedder = Embedder(v2["model"], store, offline=not yes)
    todo = [q for q in questions if q["id"] not in expansions]
    texts = [expansions[q["id"]]["english"] for q in questions if q["id"] in expansions]
    bill = stages.Bill()
    expansion = env.grid["assumptions"]["expansion"]
    price = env.grid["prices"][env.grid["models"]["expansion"]]
    bill.add(
        "held-out expansions (gpt-4.1-mini)",
        len(todo),
        len(todo)
        * (
            expansion["input_tokens"] * price["input"]
            + expansion["output_tokens"] * price["output"]
        )
        / 1e6,
        len(todo) * expansion["seconds"],
    )
    vectors_todo = query_embedder.missing(texts) + [q["question"] for q in todo]
    bill.add(
        f"held-out query embeddings ({v2['model']})",
        len(vectors_todo),
        env.tokens(sum(map(len, vectors_todo))) * env.price(v2["model"]) / 1e6,
        len(vectors_todo) * env.grid["assumptions"]["query_embedding_seconds"],
    )
    # Both rerun setups share the v2 query vectors. A described one needs its
    # descriptions and chunk vectors from the describe step, never makes them.
    blockers = {
        key: described_blocker(settings, env) for key, settings in rerun.items()
    }
    ready = {key: settings for key, settings in rerun.items() if not blockers[key]}
    stages.bill_reranker(len(questions), v2["rerank"], len(ready), env, bill)
    runs = [
        {"stage": "validate", "setup": key, "set": "held-out", **settings}
        for key, settings in ready.items()
    ]
    runs.append(
        {"stage": "validate", "setup": "v1", "set": "held-out (saved run)", **v1}
    )
    stages.print_plan(
        runs, bill, f"Validation on held-out ({len(questions)} questions)"
    )
    for key, blocker in blockers.items():
        if blocker:
            index = plain_settings()["index"]
            print(
                f"  {SETUP_LABELS[key]} skipped on held-out: {blocker}. Run the "
                f"describe step first: --stage 1 --describe {index} "
                f"--model {rerun[key]['model']} "
                f"--query-form {rerun[key]['query_form']}"
            )
    if dry_run:
        return bill
    stages.gate(bill, yes)

    # Held-out expansions: one paid call each, saved at once (only with --yes).
    for question in todo:
        from berlin_rag.retrieval.expansion import expand_query

        result = expand_query(question["question"])
        expansions[question["id"]] = {
            "question": question["question"],
            "english": result.english,
            "keywords": result.keywords,
        }
        save_json(HELDOUT_EXPANSIONS, expansions)

    # v2 with and without descriptions: run retrieval; chunk vectors come from
    # the experiment cache, offline.
    held_env = dataclasses.replace(env, labels=labels, in_scope=questions)
    reranker = Reranker(env.grid["models"]["reranker"], store)

    def run_heldout(settings: dict[str, Any]) -> dict[str, Any]:
        chunk_embedder = Embedder(settings["model"], env.store, offline=True)
        chunks = stages.index_chunks(settings["index"], env)
        try:
            prepared = stages.prepare(
                settings["index"], chunks, chunk_embedder, held_env
            )
        except CacheMiss as error:
            raise SystemExit(f"Not cached: {error}") from error
        config = stages.config_from(settings)

        def run(subset: list[dict]) -> dict[str, Any]:
            try:
                scored = stages.evaluate(
                    prepared,
                    subset,
                    [config],
                    query_embedder,
                    held_env,
                    settings["query_form"],
                    expansions,
                    reranker,
                    budgets=budgets,
                )[config]
            except CacheMiss as error:
                raise SystemExit(f"Not cached: {error}") from error
            return {
                k: v for k, v in scored.items() if k not in ("rankings", "best_dense")
            }

        # Totals without the tuned questions; each tuned question on its own.
        held = run([q for q in questions if q["id"] not in TUNED_ON])
        held["tuned"] = {q["id"]: run([q]) for q in questions if q["id"] in TUNED_ON}
        return held

    scored = {
        key: {
            "dev": dev_row(env, settings),
            "heldout": run_heldout(settings) if key in ready else None,
            "skipped": blockers[key],
        }
        for key, settings in rerun.items()
    }

    # v1: score the saved top 6 of the held-out answer run and of the dev run.
    v1_chunks = v1_corpus(env)
    records = [
        json.loads(line)
        for line in HELDOUT_ANSWERS.read_text(encoding="utf-8").splitlines()
    ]
    if any(r["settings"]["vectors"] != V1_VECTORS for r in records):
        raise SystemExit(f"{HELDOUT_ANSWERS} was not made with vectors {V1_VECTORS}")
    wanted = {q["id"] for q in questions}
    held_rankings = saved_rankings(
        {r["id"]: r["chunks"] for r in records if r["id"] in wanted},
        v1_chunks,
        check_hash=True,
    )
    texts_v1 = [c["text"] for c in v1_chunks]
    held_facts = {q: metrics.fact_chunks(texts_v1, f) for q, f in labels.items()}
    v1_held = split_tuned(held_rankings, held_facts, v1["top_k"])
    v1_dev = v1_dev_scores(env, v1_chunks, v1["top_k"])

    results = {
        "meta": {
            "note": "Validation only: reported, never used to choose or change "
            "a setting. Held-out labels were written after the settings were "
            "chosen.",
            "heldout_questions": len(questions),
            "tuned_on_reported_apart": list(TUNED_ON),
            "v1": v1,
            **rerun,
            "budgets": list(budgets),
            **run_info(),
        },
        "v1": {"dev": v1_dev, "heldout": v1_held},
        **scored,
    }
    save_json(env.results_dir / "validate.json", results)
    table = validate_table(results, budgets)
    (env.results_dir / "validate.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    return results
