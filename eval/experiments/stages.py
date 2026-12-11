"""Stage plans, the bill for paid steps, evaluation and result files."""

import csv
import itertools
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from berlin_rag.corpus.descriptions import search_text
from berlin_rag.corpus.loading import build_corpus, load_documents
from berlin_rag.provenance import run_info
from berlin_rag.retrieval.bm25 import BM25Index
from berlin_rag.retrieval.embeddings import corpus_fingerprint

from . import chunkers, metrics
from .cache import CacheMiss, Embedder, Reranker, Store, is_local, load_json, save_json
from .common import (
    CACHE_DIR,
    INDEX_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    load_dev_questions,
    load_grid,
    load_labels,
    run_id,
    text_hash,
)
from .retrieval import (
    bm25_scores,
    dense_scores,
    fuse,
    rerank_pool,
    select,
    within_budget,
)

EXPANSIONS_FILE = CACHE_DIR / "expansions.json"
Config = tuple[str, int, int, int, str]
"""(fusion, rerank pool or 0, top k, cap per file, twins)."""


class NeedsApproval(RuntimeError):
    """The stage has paid steps and --yes was not given."""


# ================================================================
# BILL: what a stage would compute, and what that costs
# ================================================================


@dataclass
class Bill:
    """Estimated cost and time of the work that is not cached yet."""

    items: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self, what: str, count: int, cost: float, seconds: float, shared: bool = True
    ) -> None:
        """Add a line (skipped when there is nothing to do).

        Args:
            what: Description of the step.
            count: Number of calls, texts or pairs.
            cost: Estimated USD.
            seconds: Estimated time.
            shared: Whether the same line in another stage's bill is the same
                cached work (done once); see ``combine``.
        """
        if count:
            self.items.append(
                {
                    "what": what,
                    "count": count,
                    "cost": cost,
                    "seconds": seconds,
                    "shared": shared,
                }
            )

    @classmethod
    def combine(cls, bills: list["Bill"]) -> "Bill":
        """One bill for several stages, counting shared work once.

        Args:
            bills: The stages' bills, in order.

        Returns:
            A bill where a shared line that appears in several bills (the
            same embeddings or expansions) is kept once, at its largest.
        """
        combined = cls()
        seen: dict[str, dict[str, Any]] = {}
        for bill in bills:
            for item in bill.items:
                if not item.get("shared", True):
                    combined.items.append(dict(item))
                elif item["what"] not in seen:
                    seen[item["what"]] = dict(item)
                    combined.items.append(seen[item["what"]])
                elif item["count"] > seen[item["what"]]["count"]:
                    seen[item["what"]].update(item)
        return combined

    @property
    def cost(self) -> float:
        """Total estimated USD."""
        return sum(item["cost"] for item in self.items)

    @property
    def seconds(self) -> float:
        """Total estimated seconds."""
        return sum(item["seconds"] for item in self.items)

    def report(self) -> str:
        """The bill as printable lines.

        Returns:
            One line per step and a total.
        """
        lines = [
            f"  {item['what']}: {item['count']} -> ${item['cost']:.4f}, "
            f"~{item['seconds'] / 60:.1f} min"
            for item in self.items
        ]
        lines.append(
            f"  TOTAL: ${self.cost:.4f} (paid API), ~{self.seconds / 60:.1f} min"
            if self.items
            else "  TOTAL: nothing to compute, everything is cached ($0)"
        )
        return "\n".join(lines)


# ================================================================
# ENVIRONMENT: data, caches and model factories for one command
# ================================================================


@dataclass
class Env:
    """Everything a stage needs; tests build one with fakes."""

    grid: dict[str, Any]
    store: Store
    documents: list[dict]
    labels: dict[str, list[list[str]]]
    in_scope: list[dict]
    out_of_scope: list[dict]
    offline: bool = False
    embedder_factory: Callable[[str], Embedder] | None = None
    reranker_factory: Callable[[str], Reranker] | None = None
    expand: Callable[[str], tuple[str, str]] | None = None
    results_dir: Path = RESULTS_DIR

    def embedder(self, model: str) -> Embedder:
        """A cached embedder for a model."""
        if self.embedder_factory:
            return self.embedder_factory(model)
        return Embedder(model, self.store, offline=self.offline)

    def reranker(self) -> Reranker:
        """The cached cross-encoder (local and free, so also used offline)."""
        if self.reranker_factory:
            return self.reranker_factory(self.grid["models"]["reranker"])
        return Reranker(self.grid["models"]["reranker"], self.store)

    def price(self, model: str) -> float:
        """USD per 1M input tokens of an embedding model."""
        return float(self.grid["prices"].get(model, 0.0))

    def tokens(self, chars: float) -> float:
        """Estimated tokens of a number of characters."""
        return chars / self.grid["assumptions"]["chars_per_token"]


def make_env(offline: bool = False) -> Env:
    """The real environment: corpus, labels, dev questions and caches.

    Args:
        offline: Cache-only mode: no API calls (the local reranker still runs).

    Returns:
        The environment.
    """
    in_scope, out_of_scope = load_dev_questions()
    return Env(
        grid=load_grid(),
        store=Store(),
        documents=load_documents(),
        labels=load_labels(),
        in_scope=in_scope,
        out_of_scope=out_of_scope,
        offline=offline,
    )


# ================================================================
# EXPANSIONS: generated once, saved, reused by every run
# ================================================================


def load_expansions() -> dict[str, dict]:
    """The saved expansions (question id -> english, keywords, seconds)."""
    return load_json(EXPANSIONS_FILE, {})


def import_expansions(path: Path, env: Env) -> int:
    """Take expansions from an earlier run's file (free), e.g. the ablation.

    Args:
        path: A JSON file with ``questions`` -> id -> ``expansion``.
        env: The environment (for the dev question ids).

    Returns:
        The number of expansions imported (their time is unknown: None).
    """
    source = json.loads(path.read_text(encoding="utf-8"))["questions"]
    saved = load_expansions()
    count = 0
    for question in env.in_scope + env.out_of_scope:
        entry = source.get(question["id"])
        if entry and question["id"] not in saved:
            saved[question["id"]] = {
                "question": question["question"],
                **entry["expansion"],
                "seconds": None,
                "from": str(path),
            }
            count += 1
    save_json(EXPANSIONS_FILE, saved)
    return count


def missing_expansions(questions: list[dict]) -> list[dict]:
    """Questions without a saved expansion."""
    saved = load_expansions()
    return [q for q in questions if q["id"] not in saved]


def bill_expansions(questions: list[dict], env: Env, bill: Bill) -> None:
    """Add the expansion calls still needed to the bill."""
    todo = missing_expansions(questions)
    expansion = env.grid["assumptions"]["expansion"]
    price = env.grid["prices"][env.grid["models"]["expansion"]]
    cost = len(todo) * (
        expansion["input_tokens"] * price["input"]
        + expansion["output_tokens"] * price["output"]
    )
    bill.add(
        "query expansions (gpt-4.1-mini)",
        len(todo),
        cost / 1e6,
        len(todo) * expansion["seconds"],
    )


def ensure_expansions(questions: list[dict], env: Env) -> dict[str, dict]:
    """Generate the missing expansions once (paid) and save each at once.

    Args:
        questions: The questions that need an expansion.
        env: The environment.

    Returns:
        All saved expansions.
    """
    saved = load_expansions()
    for question in missing_expansions(questions):
        if env.offline:
            raise CacheMiss(f"expansion not cached: {question['id']}")
        if env.expand:
            start = time.perf_counter()
            english, keywords = env.expand(question["question"])
        else:
            from berlin_rag.retrieval.expansion import expand_query

            start = time.perf_counter()
            expansion = expand_query(question["question"])
            english, keywords = expansion.english, expansion.keywords
        saved[question["id"]] = {
            "question": question["question"],
            "english": english,
            "keywords": keywords,
            "seconds": round(time.perf_counter() - start, 3),
        }
        save_json(EXPANSIONS_FILE, saved)
    return saved


# ================================================================
# INDEXES: chunkings, optionally with descriptions
# ================================================================


def index_chunks(
    name: str, env: Env, sentence_embedder: Embedder | None = None
) -> list:
    """The chunks of an index, built once and saved under indexes/.

    Args:
        name: Index id, e.g. ``section-750-150``, ``semantic-1000-150-desc``
            or ``live`` (the live corpus with its descriptions).
        env: The environment.
        sentence_embedder: Needed for semantic chunking.

    Returns:
        The chunks (with ``search_text`` for ``-desc`` and ``live``).
    """
    if name == "live":
        return build_corpus()[1]
    strategy, size, overlap, described = chunkers.parse_index_id(name)
    base = chunkers.index_id(strategy, size, overlap)
    path = INDEX_DIR / f"{base}.json"
    if path.exists():
        chunks = json.loads(path.read_text(encoding="utf-8"))
    else:
        if strategy == "section":
            chunks = chunkers.section_first(env.documents, size, overlap)
        elif strategy == "fixed":
            chunks = chunkers.fixed_size(env.documents, size, overlap)
        else:
            embedder = sentence_embedder or env.embedder(
                env.grid["stage1"]["semantic"]["sentence_model"]
            )
            chunks = chunkers.semantic(
                env.documents,
                size,
                overlap,
                embedder.texts,
                env.grid["stage1"]["semantic"]["breakpoint_percentile"],
            )
        save_json(path, chunks)
    if described:
        from .describe import describe

        chunks = describe(chunks, {d["name"]: d["text"] for d in env.documents})
    return chunks


def estimate_chunk_chars(name: str, env: Env) -> float:
    """Characters of an index's embedding texts, without building it.

    Section and fixed chunkings are built (local and quick); semantic ones
    are estimated from the corpus size, overlap and heading lines.

    Args:
        name: Index id.
        env: The environment.

    Returns:
        Estimated characters to embed.
    """
    strategy, size, overlap, described = chunkers.parse_index_id(name)
    base = chunkers.index_id(strategy, size, overlap)
    if strategy != "semantic" or (INDEX_DIR / f"{base}.json").exists():
        chunks = index_chunks(base, env)
        chars = sum(len(c["text"]) for c in chunks)
    else:
        corpus = sum(len(d["text"]) for d in env.documents)
        step = max(1, size - overlap)
        chars = corpus * size / step + 80 * corpus / step
    return chars + (300 * chars / size if described else 0)


def bill_index(name: str, model: str, env: Env, bill: Bill) -> None:
    """Add what building and embedding an index still needs to the bill.

    Args:
        name: Index id.
        model: Embedding model for the chunks.
        env: The environment.
        bill: The bill.
    """
    strategy, size, overlap, described = chunkers.parse_index_id(name)
    assumptions = env.grid["assumptions"]
    built = (INDEX_DIR / f"{chunkers.index_id(strategy, size, overlap)}.json").exists()
    if strategy == "semantic" and not built:
        sentence_model = env.grid["stage1"]["semantic"]["sentence_model"]
        units = chunkers.semantic_units(env.documents, size, overlap)
        todo = env.embedder(sentence_model).missing(units)
        chars = sum(len(u) for u in todo)
        bill.add(
            f"{name}: sentence embeddings for semantic chunking ({sentence_model})",
            len(todo),
            env.tokens(chars) * env.price(sentence_model) / 1e6,
            env.tokens(chars) / assumptions["api_embedding_tokens_per_second"],
        )
    if described and (strategy != "semantic" or built):
        from .describe import missing

        base = index_chunks(chunkers.index_id(strategy, size, overlap), env)
        todo = missing(base)
        description = assumptions["description"]
        price = env.grid["prices"][env.grid["models"]["description"]]
        tokens = sum(
            description["prompt_overhead_tokens"] + 2 * env.tokens(len(c["text"]))
            for c in todo
        )
        bill.add(
            f"{name}: chunk descriptions (gpt-4.1-mini)",
            len(todo),
            (
                tokens * price["input"]
                + len(todo) * description["output_tokens"] * price["output"]
            )
            / 1e6,
            len(todo) * description["seconds"],
        )
    if described and strategy == "semantic" and not built:
        description = assumptions["description"]
        price = env.grid["prices"][env.grid["models"]["description"]]
        count = int(estimate_chunk_chars(name, env) / size) + 1
        tokens = count * (description["prompt_overhead_tokens"] + 2 * env.tokens(size))
        bill.add(
            f"{name}: chunk descriptions, estimated (gpt-4.1-mini)",
            count,
            (
                tokens * price["input"]
                + count * description["output_tokens"] * price["output"]
            )
            / 1e6,
            count * description["seconds"],
        )
    if strategy == "semantic" and not built:
        chars = estimate_chunk_chars(name, env)
        count = int(chars / size) + 1
    elif described and not _described_ready(name, env):
        count, chars = _described_embeddings(name, model, env)
    else:
        texts = [search_text(c) for c in index_chunks(name, env)]
        todo = env.embedder(model).missing(texts)
        chars, count = sum(len(t) for t in todo), len(todo)
    _bill_embedding(
        f"{name}: chunk embeddings ({model})", model, count, chars, env, bill
    )


def _described_embeddings(name: str, model: str, env: Env) -> tuple[int, float]:
    """Embeddings a ``-desc`` index still needs while descriptions are missing.

    The described index has exactly the chunks of its base index; only the
    search text gains a description. Chunks with a known description are
    checked against the cache; the others count with an estimated
    description of 300 characters.

    Args:
        name: Index id ending in ``-desc``.
        model: Embedding model.
        env: The environment.

    Returns:
        (number of texts to embed, their estimated characters).
    """
    from .describe import description_key, known_descriptions

    strategy, size, overlap, _ = chunkers.parse_index_id(name)
    base = index_chunks(chunkers.index_id(strategy, size, overlap), env)
    known = known_descriptions()
    described = [
        f"{known[key]}\n{c['text']}"
        for c in base
        if (key := description_key(c["text"])) in known
    ]
    unknown = [c for c in base if description_key(c["text"]) not in known]
    todo = env.embedder(model).missing(described)
    chars = sum(map(len, todo)) + sum(len(c["text"]) + 301 for c in unknown)
    return len(todo) + len(unknown), chars


def _described_ready(name: str, env: Env) -> bool:
    """Whether every chunk of a ``-desc`` index already has a description."""
    from .describe import missing

    strategy, size, overlap, _ = chunkers.parse_index_id(name)
    return not missing(index_chunks(chunkers.index_id(strategy, size, overlap), env))


def _bill_embedding(
    what: str, model: str, count: int, chars: float, env: Env, bill: Bill
) -> None:
    """Bill embeddings: API models cost money, local ones only time."""
    assumptions = env.grid["assumptions"]
    if is_local(model):
        seconds = chars / assumptions["local_embedding_chars_per_second"]
        bill.add(what + " [local, free]", count, 0.0, seconds)
    else:
        tokens = env.tokens(chars)
        bill.add(
            what,
            count,
            tokens * env.price(model) / 1e6,
            tokens / assumptions["api_embedding_tokens_per_second"],
        )


def bill_queries(
    questions: list[dict], model: str, form: str, env: Env, bill: Bill
) -> None:
    """Add query embeddings that are not cached yet to the bill."""
    saved = load_expansions()
    texts = [query_text(q, saved.get(q["id"]), form) for q in questions]
    todo = env.embedder(model).missing(texts)
    if form == "english":
        # Without a saved expansion the English text is not known yet.
        todo += [q["question"] for q in questions if q["id"] not in saved]
        todo = list(dict.fromkeys(todo))
    seconds = len(todo) * env.grid["assumptions"]["query_embedding_seconds"]
    chars = sum(len(t) for t in todo)
    if is_local(model):
        bill.add(
            f"query embeddings ({model}, {form}) [local, free]", len(todo), 0.0, seconds
        )
    else:
        bill.add(
            f"query embeddings ({model}, {form})",
            len(todo),
            env.tokens(chars) * env.price(model) / 1e6,
            seconds,
        )


def bill_reranker(questions: int, pool: int, units: int, env: Env, bill: Bill) -> None:
    """Add reranker time (local, free) for uncached pairs, as an upper bound."""
    pairs = questions * pool * units
    seconds = pairs * env.grid["assumptions"]["rerank_seconds_per_pair"]
    bill.add(
        "reranker pairs (local, free; cached pairs are skipped)",
        pairs,
        0.0,
        seconds,
        shared=False,
    )


def query_text(question: dict, expansion: dict | None, form: str) -> str:
    """The text the dense search (and the reranker) gets for a question.

    Args:
        question: The question.
        expansion: Its saved expansion, or None.
        form: ``"english"`` (the translation) or ``"original"``.

    Returns:
        The query text.
    """
    if form == "english" and expansion:
        return expansion["english"]
    return question["question"]


# ================================================================
# EVALUATION: one index, many configurations, shared per-question work
# ================================================================


@dataclass
class Prepared:
    """An index ready for search: chunks, vectors, BM25 and evidence sets."""

    name: str
    chunks: list[dict]
    vectors: np.ndarray
    bm25: BM25Index
    facts: dict[str, list[set[int]]]

    @property
    def sources(self) -> list[str]:
        """Source file per chunk position."""
        return [c["source"] for c in self.chunks]


def prepare(name: str, chunks: list[dict], embedder: Embedder, env: Env) -> Prepared:
    """Embed an index's chunks (cached) and match the evidence phrases.

    Evidence is matched in the chunk text the answer model sees, not in
    the description.

    Args:
        name: Index id.
        chunks: The chunks.
        embedder: Embeddings for the chunks' search text.
        env: The environment.

    Returns:
        The prepared index.
    """
    vectors = embedder.texts([search_text(c) for c in chunks])
    texts = [c["text"] for c in chunks]
    facts = {qid: metrics.fact_chunks(texts, f) for qid, f in env.labels.items()}
    return Prepared(name, chunks, vectors, BM25Index(chunks), facts)


def evaluate(
    prepared: Prepared,
    questions: list[dict],
    configs: list[Config],
    embedder: Embedder,
    env: Env,
    form: str,
    expansions: dict[str, dict] | None,
    reranker: Reranker | None = None,
    dense: Callable[[np.ndarray], tuple[np.ndarray, float]] | None = None,
    budgets: tuple[int, ...] = (),
) -> dict[Config, dict[str, Any]]:
    """Score many configurations on one index, sharing per-question work.

    Per question the query embedding, dense scores and BM25 run once; each
    fusion once; the reranker once on the largest pool (smaller pools reuse
    its cached scores).

    Args:
        prepared: The index.
        questions: Questions to search (metrics use the labelled ones).
        configs: (fusion, rerank pool, top k, cap, twins) tuples.
        embedder: Query embeddings (same model as the index vectors).
        env: The environment.
        form: Query form for dense search and reranker.
        expansions: Saved expansions, or None for no expansion (the
            original question only, no German keywords).
        reranker: Needed if any config reranks.
        dense: Optional dense search replacing exact cosine (IVF).
        budgets: Token budgets for the equal-budget comparison: the same
            ranking (pool, cap, twins) filled until the budget instead of k
            chunks; adds ``budget<B>_hit`` / ``_mrr`` / ``_coverage`` /
            ``_chunks`` / ``_tokens``.

    Returns:
        Config -> metrics, latency, context tokens and best dense scores.
    """
    rankings: dict[Config, dict[str, list[int]]] = {c: {} for c in configs}
    times: dict[Config, list[dict]] = {c: [] for c in configs}
    best_dense: dict[Config, dict[str, float]] = {c: {} for c in configs}
    tokens: dict[Config, list[float]] = {c: [] for c in configs}
    pools = sorted({c[1] for c in configs if c[1]}, reverse=True)
    budgeted: dict[tuple[Config, int], dict[str, list[int]]] = {
        (c, b): {} for c in configs for b in budgets
    }
    chunk_tokens: dict[int, float] = {}

    def tokens_of(position: int) -> float:
        if position not in chunk_tokens:
            text = prepared.chunks[position]["text"]
            chunk_tokens[position] = metrics.context_tokens([text])
        return chunk_tokens[position]

    for question in questions:
        expansion = (expansions or {}).get(question["id"])
        english = expansion["english"] if expansion else question["question"]
        keywords = expansion["keywords"] if expansion else ""
        text = query_text(question, expansion, form)
        vector, embed_seconds = embedder.query(text)
        scores, dense_seconds = (
            dense or (lambda v: dense_scores(prepared.vectors, v))
        )(vector)
        bm25, bm25_seconds = bm25_scores(
            prepared.bm25, question["question"], english, keywords
        )
        base = {
            "expansion": expansion.get("seconds") if expansion else None,
            "query_embedding": embed_seconds,
            "dense_search": dense_seconds,
            "bm25": bm25_seconds,
        }
        for fusion in sorted({c[0] for c in configs}):
            fused = fuse(scores, bm25, fusion)
            orders = {0: [int(i) for i in np.argsort(-fused, kind="stable")]}
            rerank_seconds = {0: None}
            for pool in pools:

                def pool_scores(
                    candidates: list[int], query: str = text
                ) -> tuple[list[float], float | None]:
                    texts = [search_text(prepared.chunks[i]) for i in candidates]
                    return reranker.scores(query, texts, scope=prepared.name)

                orders[pool], rerank_seconds[pool] = rerank_pool(
                    fused, pool, pool_scores
                )
            for config in configs:
                if config[0] != fusion:
                    continue
                _, pool, k, cap, twins = config
                top = select(orders[pool], prepared.sources, k, cap, twins)
                rankings[config][question["id"]] = top
                times[config].append({**base, "reranker": rerank_seconds[pool]})
                best_dense[config][question["id"]] = (
                    float(max(scores[i] for i in top)) if top else 0.0
                )
                tokens[config].append(
                    metrics.context_tokens([prepared.chunks[i]["text"] for i in top])
                )
                if budgets:
                    order = select(
                        orders[pool], prepared.sources, len(orders[pool]), cap, twins
                    )
                    for budget in budgets:
                        budgeted[config, budget][question["id"]] = within_budget(
                            order, tokens_of, budget
                        )
    output = {}
    for config in configs:
        k = config[2]
        facts = {q: f for q, f in prepared.facts.items() if q in rankings[config]}
        latency = metrics.latency_summary(times[config])
        output[config] = {
            **metrics.aggregate(rankings[config], facts, k),
            "latency_p50": latency["total"][0],
            "latency_p95": latency["total"][1],
            "api_p50": latency["api"][0],
            "api_p95": latency["api"][1],
            "local_p50": latency["local"][0],
            "local_p95": latency["local"][1],
            "stage_p50": latency["stage_p50"],
            "context_tokens": (
                round(float(np.mean(tokens[config])), 1) if tokens[config] else None
            ),
            "best_dense": best_dense[config],
            "rankings": rankings[config],
        }
        for budget in budgets:
            picked = budgeted[config, budget]
            scores = metrics.aggregate(picked, facts, k=len(prepared.chunks))
            output[config].update(
                {
                    f"budget{budget}_hit": scores["hit"],
                    f"budget{budget}_mrr": scores["mrr"],
                    f"budget{budget}_coverage": scores["coverage"],
                    f"budget{budget}_chunks": round(
                        float(np.mean([len(p) for p in picked.values()])), 2
                    ),
                    f"budget{budget}_tokens": round(
                        float(
                            np.mean([sum(map(tokens_of, p)) for p in picked.values()])
                        ),
                        1,
                    ),
                }
            )
    return output


def config_settings(config: Config) -> dict[str, Any]:
    """A config tuple as named settings."""
    fusion, rerank, k, cap, twins = config
    return {"fusion": fusion, "rerank": rerank, "top_k": k, "cap": cap, "twins": twins}


def config_from(settings: dict[str, Any]) -> Config:
    """Named settings as a config tuple."""
    return (
        settings["fusion"],
        int(settings["rerank"]),
        int(settings["top_k"]),
        int(settings["cap"]),
        settings["twins"],
    )


# ================================================================
# RESULT FILES: jsonl while running (for --resume), then CSV, JSON, scoreboard
# ================================================================

STAGE_FILES = {
    "smoke": "smoke",
    "1": "stage1",
    "1-rerank": "stage1_rerank",
    "1-describe": "stage1_describe",
    "2": "stage2",
    "3": "stage3",
    "3b": "stage3b",
}


class Results:
    """The rows of one stage, appended as they finish."""

    def __init__(self, key: str, results_dir: Path, resume: bool) -> None:
        """Open the stage's jsonl; without resume it starts empty.

        Args:
            key: Stage key, e.g. ``"1"`` or ``"3b"``.
            results_dir: Where the result files go.
            resume: Keep finished rows and skip their runs.
        """
        self.path = results_dir / f"{STAGE_FILES[key]}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not resume and self.path.exists():
            self.path.unlink()
        self.rows = (
            [json.loads(line) for line in self.path.read_text("utf-8").splitlines()]
            if self.path.exists()
            else []
        )
        self.done = {row["run_id"] for row in self.rows}

    def add(self, row: dict[str, Any]) -> None:
        """Append one finished run."""
        row = {k: v for k, v in row.items() if k != "rankings"}
        row.setdefault("code", run_info())
        self.rows.append(row)
        self.done.add(row["run_id"])
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_outputs(key: str, rows: list[dict], env: Env, meta: dict) -> list[dict]:
    """Write a stage's CSV and JSON (best first) and refresh the scoreboard.

    Args:
        key: Stage key.
        rows: The stage's rows.
        env: The environment.
        meta: Extra information for the JSON file.

    Returns:
        The rows, best first.
    """
    tie = env.grid["tie_points"] / 100
    ordered = metrics.pick_best(rows, tie=tie)
    name = STAGE_FILES[key]
    save_json(
        env.results_dir / f"{name}.json",
        {"meta": {"tie": tie, **meta, **run_info()}, "rows": ordered},
    )
    columns: list[str] = []
    for row in ordered:
        columns += [c for c in row if c not in columns]
    with (env.results_dir / f"{name}.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in ordered:
            writer.writerow(
                {
                    c: (
                        json.dumps(v, ensure_ascii=False)
                        if isinstance(v, dict | list)
                        else v
                    )
                    for c, v in row.items()
                }
            )
    write_scoreboard(env)
    return ordered


SETTING_KEYS = (
    "index",
    "model",
    "query_form",
    "fusion",
    "rerank",
    "top_k",
    "cap",
    "twins",
    "nlist",
    "nprobe",
)


def write_scoreboard(env: Env) -> Path:
    """Best row of every stage that has results, as a Markdown table.

    Args:
        env: The environment.

    Returns:
        The scoreboard path.
    """
    lines = [
        "# Retrieval experiments: scoreboard",
        "",
        "Best row per stage (dev questions only): highest Hit@k, then MRR@k. "
        f"Differences under {env.grid['tie_points']} points count as a tie; then "
        "the row with fewer context tokens wins. Latency is retrieval only "
        "(expansion, query embedding, dense search, BM25, reranker); API = "
        "expansion + query embedding.",
        "",
        "| Stage | Hit@k | Coverage@k | MRR@k | Latency P50 / P95 | API P50 / P95 "
        "| Context tokens | Settings |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, name in STAGE_FILES.items():
        path = env.results_dir / f"{name}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        if not rows:
            continue
        best = rows[0]
        settings = ", ".join(
            f"{k}={best[k]}" for k in SETTING_KEYS if best.get(k) not in (None, "")
        )
        lines.append(
            f"| {key} | {best['hit']:.1%} | {best['coverage']:.1%} | "
            f"{best['mrr']:.3f} | {_pair(best, 'latency')} | {_pair(best, 'api')} | "
            f"{best.get('context_tokens')} | {settings} |"
        )
    lines += auto_pick_lines(env)
    path = env.results_dir / "scoreboard.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


AUTO_PICKS = "auto_picks.json"


def auto_pick_lines(env: Env) -> list[str]:
    """The scoreboard section for the picks of ``--stage all --auto``.

    Args:
        env: The environment.

    Returns:
        Markdown lines (none if the automatic mode has not run).
    """
    picks = load_json(env.results_dir / AUTO_PICKS, None)
    if not picks:
        return []
    lines = [
        "",
        "## Automatic picks (--stage all --auto)",
        "",
        "Rule: highest Hit@6, then MRR@6; differences under "
        f"{env.grid['tie_points']} points are a tie, then fewer context tokens.",
        "",
        "| Step | Picked | Why |",
        "|---|---|---|",
    ]
    lines += [
        f"| {pick['step']} | {pick['picked']} | {pick['why']} |"
        for pick in picks.get("steps", [])
    ]
    choice = picks.get("k_choice")
    if choice:
        lines += [
            "",
            f"### Stage 3: choice of k for {choice['setting']}",
            "",
            choice["why"],
            "",
            "| k | Hit@k | MRR@k | Coverage@k | Context tokens |",
            "|---:|---:|---:|---:|---:|",
        ]
        for row in choice["table"]:
            k = f"**{row['k']}**" if row["k"] == choice["k"] else str(row["k"])
            lines.append(
                f"| {k} | {row['hit']:.1%} | {row['mrr']:.3f} | "
                f"{row['coverage']:.1%} | {row['context_tokens']} |"
            )
    return lines


def _pair(row: dict, prefix: str) -> str:
    """Format a P50/P95 pair in seconds."""
    p50, p95 = row.get(f"{prefix}_p50"), row.get(f"{prefix}_p95")
    if p50 is None:
        return "n/a"
    return f"{p50:.2f} / {p95:.2f} s"


def print_plan(runs: list[dict[str, Any]], bill: Bill, title: str) -> None:
    """Print the planned runs and the bill."""
    print(f"== {title}: {len(runs)} runs")
    for run in runs:
        settings = ", ".join(f"{k}={v}" for k, v in run.items() if k != "stage")
        print(f"  {run_id(run)}  {settings}")
    print("Cost and time of what is not cached yet:")
    print(bill.report())


def gate(bill: Bill, yes: bool) -> None:
    """Stop before paid steps unless --yes was given.

    Args:
        bill: The stage's bill.
        yes: Whether --yes was given.

    Raises:
        NeedsApproval: If the bill has a cost and --yes is missing.
    """
    if bill.cost > 0 and not yes:
        raise NeedsApproval(
            f"This stage makes paid API calls (~${bill.cost:.4f}). "
            "Rerun with --yes to run it."
        )


def make_row(stage: str, settings: dict[str, Any], result: dict[str, Any]) -> dict:
    """A result row: settings, run id and the scores."""
    run = {"stage": stage, **settings}
    row = {"run_id": run_id(run), **run}
    row.update(
        {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in result.items()
            if k not in ("best_dense",)
        }
    )
    return row


# ================================================================
# STAGES
# ================================================================


def stage1_runs(env: Env) -> list[dict[str, Any]]:
    """The 36 chunkings of stage 1 as runs."""
    grid = env.grid["stage1"]
    return [
        {
            "stage": "1",
            "index": chunkers.index_id(strategy, size, overlap),
            "model": grid["embedding_model"],
            "query_form": grid["query_form"],
            **grid["retrieval"],
        }
        for strategy, size, overlap in itertools.product(
            grid["strategies"], grid["sizes"], grid["overlaps"]
        )
    ]


def run_index_configs(
    key: str,
    runs: list[dict[str, Any]],
    env: Env,
    results: Results,
    questions: list[dict],
    expansions: dict | None,
    extra: Callable[[Prepared, dict], dict] | None = None,
    budgets: tuple[int, ...] = (),
) -> None:
    """Evaluate runs grouped by (index, model, query form); skip finished ones.

    Args:
        key: Stage key.
        runs: Planned runs (settings).
        env: The environment.
        results: The stage's rows (for resume and saving).
        questions: Questions to search.
        expansions: Saved expansions, or None (no expansion).
        extra: Adds fields to a row (e.g. phrase survival), given the
            prepared index and the run.
        budgets: Token budgets for the equal-budget comparison.
    """
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        if run_id(run) in results.done:
            continue
        groups.setdefault((run["index"], run["model"], run["query_form"]), []).append(
            run
        )
    reranker = None
    for (name, model, form), group in groups.items():
        print(f"-- {key}: {name} / {model} / {form}: {len(group)} runs")
        embedder = env.embedder(model)
        prepared = prepare(name, index_chunks(name, env), embedder, env)
        configs = [config_from(run) for run in group]
        if any(c[1] for c in configs) and reranker is None:
            reranker = env.reranker()
        scored = evaluate(
            prepared,
            questions,
            configs,
            embedder,
            env,
            form,
            expansions,
            reranker,
            budgets=budgets,
        )
        for run, config in zip(group, configs, strict=True):
            row = make_row(
                key, {k: v for k, v in run.items() if k != "stage"}, scored[config]
            )
            row["chunks"] = len(prepared.chunks)
            if extra:
                row.update(extra(prepared, run))
            results.add(row)


def survival_fields(prepared: Prepared, env: Env) -> dict[str, Any]:
    """Evidence-phrase survival of an index, as row fields."""
    found = metrics.survival([c["text"] for c in prepared.chunks], env.labels)
    return {
        "survival_phrases": round(found["phrases"], 4),
        "survival_facts": round(found["facts"], 4),
        "survival_questions": round(found["questions"], 4),
        "survival_broken": found["broken_questions"],
    }


def stage1(env: Env, dry_run: bool, resume: bool, yes: bool) -> list | Bill | None:
    """Stage 1: 36 chunkings; hybrid 70/30, m3 on the top 20, top 6, cap 2.

    Also scores the same reranked ranking at equal token budgets and writes
    both comparisons, sorted by Hit, to ``stage1_tables.md``.
    """
    grid = env.grid["stage1"]
    runs = stage1_runs(env)
    bill = Bill()
    bill_expansions(env.in_scope, env, bill)
    done = Results("1", env.results_dir, resume=True).done if resume else set()
    todo = [run for run in runs if run_id(run) not in done]
    for run in todo:
        bill_index(run["index"], run["model"], env, bill)
    bill_queries(env.in_scope, grid["embedding_model"], "english", env, bill)
    if grid["retrieval"]["rerank"]:
        bill_reranker(
            len(env.in_scope), grid["retrieval"]["rerank"], len(todo), env, bill
        )
    print_plan(runs, bill, "Stage 1: chunking")
    if dry_run:
        return bill
    gate(bill, yes)
    expansions = ensure_expansions(env.in_scope, env)
    results = Results("1", env.results_dir, resume)
    budgets = tuple(grid.get("budgets", ()))
    run_index_configs(
        "1",
        runs,
        env,
        results,
        env.in_scope,
        expansions,
        extra=lambda prepared, run: survival_fields(prepared, env),
        budgets=budgets,
    )
    ordered = write_outputs("1", results.rows, env, {"grid": grid})
    tables = stage1_tables(ordered, budgets)
    (env.results_dir / "stage1_tables.md").write_text(tables, encoding="utf-8")
    print("\n" + tables)
    return ordered


def stage1_tables(rows: list[dict], budgets: tuple[int, ...]) -> str:
    """Stage 1 as Markdown: top 6, then each token budget, sorted by Hit.

    Args:
        rows: Stage-1 rows.
        budgets: The token budgets that were scored.

    Returns:
        The tables.
    """

    def by(prefix: str) -> list[dict]:
        return sorted(
            rows, key=lambda r: (-r[f"{prefix}hit"], -r[f"{prefix}mrr"], r["index"])
        )

    lines = [
        "# Stage 1: chunkings (hybrid 70/30, m3 rerank of the top 20, cap 2)",
        "",
        "Sorted by Hit, then MRR. The selection rule (scoreboard) also treats "
        "differences under 2 points as a tie and then prefers fewer tokens.",
        "",
        "## Top 6 chunks",
        "",
        "| # | Index | Hit@6 | MRR@6 | Coverage@6 | Context tokens | Chunks |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(by(""), 1):
        lines.append(
            f"| {rank} | {row['index']} | {row['hit']:.1%} | {row['mrr']:.3f} | "
            f"{row['coverage']:.1%} | {row['context_tokens']} | {row['chunks']} |"
        )
    for budget in budgets:
        prefix = f"budget{budget}_"
        lines += [
            "",
            f"## Equal budget: {budget} tokens",
            "",
            "Same reranked ranking, filled until the next chunk would exceed "
            f"{budget} tokens.",
            "",
            "| # | Index | Hit | MRR | Coverage | Chunks used | Tokens used |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
        for rank, row in enumerate(by(prefix), 1):
            lines.append(
                f"| {rank} | {row['index']} | {row[prefix + 'hit']:.1%} | "
                f"{row[prefix + 'mrr']:.3f} | {row[prefix + 'coverage']:.1%} | "
                f"{row[prefix + 'chunks']} | {row[prefix + 'tokens']} |"
            )
    return "\n".join(lines) + "\n"


def stage1_rerank(
    env: Env, dry_run: bool, resume: bool, yes: bool
) -> list | Bill | None:
    """Stage 1 sub-step: rerank the top chunkings (m3, pool 80), mark the best."""
    grid = env.grid["stage1"]
    path = env.results_dir / "stage1.json"
    if not path.exists():
        print("Stage 1 has no results yet: run --stage 1 first.")
        top: list[str] = []
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        top = [row["index"] for row in rows[: grid["rerank_top"]]]
    runs = [
        {
            "stage": "1-rerank",
            "index": name,
            "model": grid["embedding_model"],
            "query_form": grid["query_form"],
            **{**grid["retrieval"], "rerank": grid["rerank_pool"]},
        }
        for name in top
    ]
    bill = Bill()
    bill_expansions(env.in_scope, env, bill)
    units = len(runs) or grid["rerank_top"]  # before stage 1 ran: the planned top
    bill_reranker(len(env.in_scope), grid["rerank_pool"], units, env, bill)
    print_plan(runs, bill, f"Stage 1 rerank: top {grid['rerank_top']} chunkings")
    if dry_run:
        return bill
    if not runs:
        return None
    gate(bill, yes)
    expansions = ensure_expansions(env.in_scope, env)
    results = Results("1-rerank", env.results_dir, resume)
    run_index_configs("1-rerank", runs, env, results, env.in_scope, expansions)
    ordered = metrics.pick_best(results.rows, tie=env.grid["tie_points"] / 100)
    for position, row in enumerate(ordered):
        row["selected"] = position < grid["rerank_select"]
    return write_outputs(
        "1-rerank",
        ordered,
        env,
        {"selected": [r["index"] for r in ordered if r["selected"]]},
    )


def stage1_describe(
    env: Env,
    names: list[str],
    dry_run: bool,
    resume: bool,
    yes: bool,
    model: str | None = None,
    form: str | None = None,
) -> list | Bill | None:
    """Stage 1 sub-step: descriptions for chosen chunkings, then re-score them.

    The described indexes are scored with the stage-1 retrieval (same
    reranker pool, top k, cap and token budgets) and the given embedding
    model and query form (stage 1's by default). ``stage1_describe.md``
    shows them next to the same chunkings without descriptions, scored with
    the same model and query form (from stage 1 or stage 2).

    Args:
        env: The environment.
        names: Chunkings to describe (without ``-desc``).
        dry_run: Only print the plan and the bill.
        resume: Keep finished runs (also earlier runs with another model).
        yes: Allow paid steps.
        model: Embedding model; ``stage1.embedding_model`` if None.
        form: Query form; ``stage1.query_form`` if None.

    Returns:
        The rows best first, or the bill for a dry run.
    """
    grid = env.grid["stage1"]
    model = model or grid["embedding_model"]
    form = form or grid["query_form"]
    runs = [
        {
            "stage": "1-describe",
            "index": f"{name}-desc",
            "model": model,
            "query_form": form,
            **grid["retrieval"],
        }
        for name in names
    ]
    bill = Bill()
    bill_expansions(env.in_scope, env, bill)
    for name in names:
        bill_index(f"{name}-desc", model, env, bill)
    bill_queries(env.in_scope, model, form, env, bill)
    if grid["retrieval"]["rerank"]:
        bill_reranker(
            len(env.in_scope), grid["retrieval"]["rerank"], len(names), env, bill
        )
    print_plan(runs, bill, "Stage 1 describe: descriptions for the chosen chunkings")
    if dry_run:
        return bill
    gate(bill, yes)
    expansions = ensure_expansions(env.in_scope, env)
    results = Results("1-describe", env.results_dir, resume)
    budgets = tuple(grid.get("budgets", ()))
    run_index_configs(
        "1-describe", runs, env, results, env.in_scope, expansions, budgets=budgets
    )
    ordered = write_outputs("1-describe", results.rows, env, {"indexes": names})
    plain = [
        row
        for key in ("1", "2")
        for row in load_json(env.results_dir / f"{STAGE_FILES[key]}.json", {}).get(
            "rows", []
        )
    ]
    settings = {"model": model, "query_form": form, **grid["retrieval"]}
    candidates = describe_candidates(plain, ordered, names, settings)
    table = describe_table(candidates, budgets)
    (env.results_dir / "stage1_describe.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    return ordered


def describe_candidates(
    plain_rows: list[dict],
    describe_rows: list[dict],
    names: list[str],
    settings: dict[str, Any],
) -> list[dict]:
    """The chosen chunkings with and without descriptions, scored alike.

    Args:
        plain_rows: Rows without descriptions (stage 1, stage 2).
        describe_rows: Rows of the description step.
        names: The chosen chunkings (without ``-desc``).
        settings: What every candidate must share: retrieval settings, and
            ``model`` / ``query_form`` if given.

    Returns:
        One row per candidate (missing ones left out), plain then described;
        a chunking found in several stages is kept once.
    """
    wanted = {name for name in names} | {f"{name}-desc" for name in names}

    def same(row: dict) -> bool:
        return row["index"] in wanted and all(
            row.get(key) == value for key, value in settings.items()
        )

    output, seen = [], set()
    for row in [r for r in plain_rows if same(r)] + [
        r for r in describe_rows if same(r)
    ]:
        if row["index"] not in seen:
            seen.add(row["index"])
            output.append(row)
    return output


def score_table(
    title: str,
    note: str,
    rows: list[dict],
    columns: list[tuple[str, Callable[[dict], str]]],
    budgets: tuple[int, ...],
) -> str:
    """Rows as one Markdown table: Hit and MRR at top k and at each budget.

    Sorted by Hit, then MRR.

    Args:
        title: The heading.
        note: A sentence under the heading.
        rows: Result rows (with ``budget<B>_hit`` / ``_mrr`` for each budget).
        columns: (header, value function) for the leading label columns.
        budgets: The token budgets that were scored.

    Returns:
        The Markdown.
    """
    k = rows[0]["top_k"] if rows else 6
    head = "| " + " | ".join(h for h, _ in columns) + f" | Hit@{k} | MRR@{k} |"
    rule = "|" + "---|" * len(columns) + "---:|---:|"
    for budget in budgets:
        head += f" Hit@{budget} tok | MRR@{budget} tok |"
        rule += "---:|---:|"
    lines = [f"# {title}", "", note, "", head, rule]
    for row in sorted(rows, key=lambda r: (-r["hit"], -r["mrr"], r["index"])):
        line = "| " + " | ".join(value(row) for _, value in columns)
        line += f" | {row['hit']:.1%} | {row['mrr']:.3f} |"
        for budget in budgets:
            hit, mrr = row[f"budget{budget}_hit"], row[f"budget{budget}_mrr"]
            line += f" {hit:.1%} | {mrr:.3f} |"
        lines.append(line)
    return "\n".join(lines) + "\n"


def scoring_note(rows: list[dict]) -> str:
    """The sentence saying how every row in a table was scored."""
    pool = rows[0]["rerank"] if rows else "?"
    k = rows[0]["top_k"] if rows else "?"
    cap = rows[0]["cap"] if rows else "?"
    return (
        f"Every row is scored the same way: hybrid 70/30, m3 rerank of the top "
        f"{pool}, top {k}, cap {cap}; plus equal token budgets. Sorted by Hit, "
        "then MRR."
    )


def describe_table(rows: list[dict], budgets: tuple[int, ...]) -> str:
    """With and without descriptions in one table, sorted by Hit@6 then MRR@6.

    Args:
        rows: The candidates.
        budgets: The token budgets that were scored.

    Returns:
        A Markdown table: Hit and MRR at top 6 and at each budget.
    """
    columns = [
        ("Index", lambda r: r["index"].removesuffix("-desc")),
        ("Descriptions", lambda r: "yes" if r["index"].endswith("-desc") else "no"),
    ]
    return score_table(
        "Stage 1: with and without descriptions",
        scoring_note(rows),
        rows,
        columns,
        budgets,
    )


def stage2(
    env: Env, names: list[str], dry_run: bool, resume: bool, yes: bool
) -> list | Bill | None:
    """Stage 2: embedding models x query forms on the chosen chunkings.

    Scored exactly like stage 1 (``stage1.retrieval`` and ``stage1.budgets``
    in grid.json): hybrid 70/30, m3 on the top 20, top 6, cap 2, plus the
    equal token budgets. ``stage2_tables.md`` shows all runs in one table.
    """
    grid = env.grid["stage2"]
    retrieval = env.grid["stage1"]["retrieval"]
    budgets = tuple(env.grid["stage1"].get("budgets", ()))
    runs = [
        {
            "stage": "2",
            "index": name,
            "model": model,
            "query_form": form,
            **retrieval,
        }
        for name in names
        for model in grid["models"]
        for form in grid["query_forms"]
    ]
    questions = env.in_scope + env.out_of_scope
    bill = Bill()
    bill_expansions(questions, env, bill)
    for name in names:
        for model in grid["models"]:
            bill_index(name, model, env, bill)
            for form in grid["query_forms"]:
                bill_queries(questions, model, form, env, bill)
    if any(is_local(m) for m in grid["models"]):
        bill.add(
            "local model download (first use only)",
            1,
            0.0,
            env.grid["assumptions"]["local_model_download_seconds"],
        )
    if retrieval["rerank"]:
        bill_reranker(len(questions), retrieval["rerank"], len(runs), env, bill)
    print_plan(runs, bill, "Stage 2: embedding models")
    if dry_run:
        return bill
    gate(bill, yes)
    expansions = ensure_expansions(questions, env)
    results = Results("2", env.results_dir, resume)
    reranker = env.reranker()
    out_ids = {q["id"] for q in env.out_of_scope}
    for run in runs:
        if run_id(run) in results.done:
            continue
        print(f"-- 2: {run['index']} / {run['model']} / {run['query_form']}")
        embedder = env.embedder(run["model"])
        prepared = prepare(run["index"], index_chunks(run["index"], env), embedder, env)
        config = config_from(run)
        scored = evaluate(
            prepared,
            questions,
            [config],
            embedder,
            env,
            run["query_form"],
            expansions,
            reranker,
            budgets=budgets,
        )[config]
        best = scored["best_dense"]
        inside = [v for q, v in best.items() if q not in out_ids]
        outside = [v for q, v in best.items() if q in out_ids]
        row = make_row("2", {k: v for k, v in run.items() if k != "stage"}, scored)
        row["offtopic"] = {
            "in_scope_min_p5_p50": [
                round(float(x), 4) for x in np.percentile(inside, [0, 5, 50])
            ],
            "out_of_scope_p50_p95_max": (
                [round(float(x), 4) for x in np.percentile(outside, [50, 95, 100])]
                if outside
                else None
            ),
        }
        print(
            f"   best-score distribution: in-scope min/P5/P50 = "
            f"{row['offtopic']['in_scope_min_p5_p50']}, out-of-scope P50/P95/max = "
            f"{row['offtopic']['out_of_scope_p50_p95_max']}"
        )
        results.add(row)
    ordered = write_outputs("2", results.rows, env, {"indexes": names})
    columns = [
        ("Index", lambda r: r["index"]),
        ("Model", lambda r: r["model"]),
        ("Query form", lambda r: r["query_form"]),
    ]
    table = score_table(
        "Stage 2: embedding models", scoring_note(ordered), ordered, columns, budgets
    )
    (env.results_dir / "stage2_tables.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    return ordered


def stage3_runs(env: Env, name: str, model: str, form: str) -> list[dict[str, Any]]:
    """The 288 retrieval settings of stage 3 as runs."""
    grid = env.grid["stage3"]
    return [
        {
            "stage": "3",
            "index": name,
            "model": model,
            "query_form": form,
            **config_settings(config),
        }
        for config in itertools.product(
            grid["fusions"],
            grid["reranks"],
            grid["top_ks"],
            grid["caps"],
            grid["twins"],
        )
    ]


def stage3(
    env: Env, name: str, model: str, form: str, dry_run: bool, resume: bool, yes: bool
) -> list | Bill | None:
    """Stage 3: the retrieval grid on one index (offline once stage 2 ran)."""
    runs = stage3_runs(env, name, model, form)
    bill = Bill()
    bill_expansions(env.in_scope, env, bill)
    bill_index(name, model, env, bill)
    bill_queries(env.in_scope, model, form, env, bill)
    pool = max(env.grid["stage3"]["reranks"])
    bill_reranker(
        len(env.in_scope), pool, len(env.grid["stage3"]["fusions"]), env, bill
    )
    print_plan(runs, bill, f"Stage 3: retrieval grid on {name} / {model} / {form}")
    if dry_run:
        return bill
    gate(bill, yes)
    expansions = ensure_expansions(env.in_scope, env)
    results = Results("3", env.results_dir, resume)
    run_index_configs("3", runs, env, results, env.in_scope, expansions)
    return write_outputs(
        "3", results.rows, env, {"index": name, "model": model, "query_form": form}
    )


def stage3b(
    env: Env,
    name: str,
    model: str,
    form: str,
    setting: dict[str, Any],
    dry_run: bool,
    resume: bool,
    yes: bool,
) -> list | Bill | None:
    """Stage 3b: faiss IVF instead of exact dense search, for one setting.

    Also scores the stage-1 token budgets (``stage1.budgets``).
    """
    grid = env.grid["stage3b"]
    budgets = tuple(env.grid["stage1"].get("budgets", ()))
    base = {"index": name, "model": model, "query_form": form, **setting}
    runs = [{"stage": "3b", **base, "nlist": 0, "nprobe": 0}] + [
        {"stage": "3b", **base, "nlist": nlist, "nprobe": nprobe}
        for nlist in grid["nlists"]
        for nprobe in grid["nprobes"]
    ]
    bill = Bill()
    bill_expansions(env.in_scope, env, bill)
    bill_index(name, model, env, bill)
    bill_queries(env.in_scope, model, form, env, bill)
    print_plan(runs, bill, "Stage 3b: IVF (nlist 0 = exact search, for reference)")
    if dry_run:
        return bill
    gate(bill, yes)
    from .ivf import agreement, ivf_search

    expansions = ensure_expansions(env.in_scope, env)
    results = Results("3b", env.results_dir, resume)
    embedder = env.embedder(model)
    prepared = prepare(name, index_chunks(name, env), embedder, env)
    config = config_from(setting)
    reranker = env.reranker() if config[1] else None
    queries = [
        embedder.query(query_text(q, expansions.get(q["id"]), form))[0]
        for q in env.in_scope
    ]
    for run in runs:
        if run_id(run) in results.done:
            continue
        dense = None
        if run["nlist"]:
            nprobe = run["nlist"] if run["nprobe"] == "all" else int(run["nprobe"])
            dense = ivf_search(prepared.vectors, run["nlist"], nprobe)
        scored = evaluate(
            prepared,
            env.in_scope,
            [config],
            embedder,
            env,
            form,
            expansions,
            reranker,
            dense,
            budgets=budgets,
        )[config]
        row = make_row("3b", {k: v for k, v in run.items() if k != "stage"}, scored)
        if dense:
            row.update(agreement(prepared.vectors, queries, dense))
        results.add(row)
    return write_outputs("3b", results.rows, env, {**base})


# ================================================================
# SMOKE: live index, cached vectors, a few questions, no API calls
# ================================================================


def seed_live_cache(env: Env) -> int:
    """Copy already-paid vectors into the experiment cache (free).

    Chunk vectors of the live index (data/cache/vectors_<fingerprint>.npy)
    and the query vectors saved by the off-topic measurement.

    Args:
        env: The environment.

    Returns:
        The number of vectors seeded.
    """
    model = "text-embedding-3-small"
    count = 0
    chunks = build_corpus()[1]
    path = PROJECT_ROOT / "data" / "cache" / f"vectors_{corpus_fingerprint(chunks)}.npy"
    if path.exists():
        vectors = np.load(path)
        env.store.put_vectors(
            model,
            [
                (text_hash(search_text(c)), v)
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
        count += len(vectors)
    scores = PROJECT_ROOT / "eval_results" / "archive" / "offtopic_scores.json"
    queries = PROJECT_ROOT / "eval_results" / "offtopic_query_vectors.npy"
    if scores.exists() and queries.exists():
        items = json.loads(scores.read_text(encoding="utf-8"))["questions"]
        texts = [item["english"] for item in items.values()]
        vectors = np.load(queries)
        env.store.put_vectors(
            model, [(text_hash(t), v) for t, v in zip(texts, vectors, strict=True)]
        )
        count += len(vectors)
    return count


def smoke(env: Env, dry_run: bool) -> list | None:
    """Free end-to-end check on real data, with no API calls at all.

    The live index and its cached vectors, the first dev questions whose
    original text has a cached embedding, no expansion, no reranker.

    Args:
        env: The environment (offline).
        dry_run: Only print the plan.

    Returns:
        The rows, or None for a dry run.
    """
    grid = env.grid["smoke"]
    model = "text-embedding-3-small"
    runs = [
        {
            "stage": "smoke",
            "index": "live",
            "model": model,
            "query_form": grid["query_form"],
            **grid["retrieval"],
        }
    ]
    bill = Bill()
    print_plan(runs, bill, "Smoke run (offline: cached vectors only, no API calls)")
    if dry_run:
        return None
    seeded = seed_live_cache(env)
    embedder = env.embedder(model)
    picked = [
        q
        for q in env.in_scope
        if q["id"] in env.labels and not embedder.missing([q["question"]])
    ][: grid["questions"]]
    print(f"seeded {seeded} cached vectors; questions: {[q['id'] for q in picked]}")
    prepared = prepare("live", index_chunks("live", env), embedder, env)
    config = config_from(grid["retrieval"])
    scored = evaluate(
        prepared, picked, [config], embedder, env, grid["query_form"], None
    )[config]
    for question in picked:
        top = scored["rankings"][question["id"]]
        evidence = set().union(*prepared.facts[question["id"]])
        print(f"\n{question['id']}: {question['question']}")
        for rank, position in enumerate(top, 1):
            chunk = prepared.chunks[position]
            mark = "EVIDENCE" if position in evidence else ""
            print(f"  {rank}. {chunk['source']}#{chunk['index']} {mark}")
    results = Results("smoke", env.results_dir, resume=False)
    results.add(
        make_row("smoke", {k: v for k, v in runs[0].items() if k != "stage"}, scored)
    )
    return write_outputs(
        "smoke", results.rows, env, {"questions": [q["id"] for q in picked]}
    )
