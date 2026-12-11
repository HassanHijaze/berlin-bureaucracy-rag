import json
from types import SimpleNamespace

import numpy as np
import pytest

from data.eval.experiments import (
    auto,
    export_vectors,
    metrics,
    run,
    stages,
    validate,
)
from data.eval.experiments.cache import Embedder, Reranker, Store, save_json
from data.eval.experiments.retrieval import (
    rrf_fusion,
    select,
    twin_key,
    within_budget,
)

# ---------------------------------------------------------------- metrics


@pytest.fixture
def facts():
    # q1 needs two facts: fact A in chunk 2, fact B in chunk 5 or 7.
    return {"q1": [{2}, {5, 7}], "q2": [{0}]}


def test_fact_chunks_match_case_insensitive_with_normalised_whitespace():
    chunks = ["The  Anmeldung\nmust be done", "nothing here", "within TWO weeks"]

    found = metrics.fact_chunks(chunks, [["anmeldung must be done"], ["two weeks"]])

    assert found == [{0}, {2}]


def test_hit_coverage_and_mrr_at_k(facts):
    rankings = {"q1": [9, 2, 8, 7], "q2": [3, 4, 0]}

    at_2 = metrics.aggregate(rankings, facts, k=2)
    at_4 = metrics.aggregate(rankings, facts, k=4)

    # k=2: q1 finds fact A only (hit, not covered, RR 1/2); q2 finds nothing.
    assert at_2 == {"hit": 0.5, "coverage": 0.0, "mrr": 0.25, "n": 2}
    # k=4: q1 finds both facts; q2 finds its fact at rank 3.
    assert at_4["hit"] == 1.0
    assert at_4["coverage"] == 1.0
    assert at_4["mrr"] == pytest.approx((1 / 2 + 1 / 3) / 2)


def test_aggregate_ignores_unlabelled_and_unsearched_questions(facts):
    result = metrics.aggregate({"q2": [0], "q9": [1]}, facts, k=1)

    assert result == {"hit": 1.0, "coverage": 1.0, "mrr": 1.0, "n": 1}


def test_survival_counts_phrases_cut_by_chunk_boundaries():
    chunks = ["you must register within", "two weeks of moving", "fee is 10 euro"]
    labels = {
        "q1": [["within two weeks", "two weeks of moving"]],
        "q2": [["fee is 10 euro"], ["register within two"]],
    }

    result = metrics.survival(chunks, labels)

    assert result["phrases"] == pytest.approx(2 / 4)
    assert result["facts"] == pytest.approx(2 / 3)
    assert result["questions"] == 0.5
    assert result["broken_questions"] == ["q2"]


def test_latency_summary_separates_api_and_local_stages():
    per_question = [
        {"expansion": 1.0, "query_embedding": 0.2, "dense_search": 0.01, "bm25": 0.02},
        {"expansion": None, "query_embedding": 0.4, "dense_search": 0.03, "bm25": 0.04},
        {
            "expansion": 3.0,
            "query_embedding": 0.6,
            "dense_search": 0.05,
            "bm25": 0.06,
            "reranker": 2.0,
        },
    ]

    summary = metrics.latency_summary(per_question)

    assert summary["api"][0] == pytest.approx(1.2)
    assert summary["local"][0] == pytest.approx(0.07)
    assert summary["total"][0] == pytest.approx(1.23)
    # None is left out of the stage's own statistics.
    assert summary["stage_p50"]["expansion"] == pytest.approx(2.0)
    assert summary["stage_p50"]["reranker"] == pytest.approx(2.0)


def test_latency_summary_of_nothing():
    assert metrics.latency_summary([])["total"] == [None, None]


def test_pick_best_treats_small_differences_as_a_tie():
    rows = [
        {"id": "best", "hit": 0.80, "mrr": 0.7, "coverage": 0.1, "context_tokens": 900},
        {"id": "tie", "hit": 0.79, "mrr": 0.7, "coverage": 0.1, "context_tokens": 500},
        {"id": "worse", "hit": 0.70, "mrr": 0.7, "coverage": 0.9, "context_tokens": 1},
    ]

    ordered = metrics.pick_best(rows)

    assert [row["id"] for row in ordered] == ["tie", "best", "worse"]


# ---------------------------------------------------------------- ranking


def test_rrf_sums_reciprocal_ranks():
    dense = np.array([0.9, 0.5, 0.1])
    bm25 = np.array([0.0, 1.0, 0.5])

    fused = rrf_fusion([dense, bm25], k=60)

    assert fused[0] == pytest.approx(1 / 61 + 1 / 63)
    assert fused[1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 63 + 1 / 62)
    assert list(np.argsort(-fused, kind="stable")) == [1, 0, 2]


def test_select_caps_chunks_per_file():
    sources = ["a.md", "a.md", "a.md", "b.md", "b.md", "c.md"]

    assert select([0, 1, 2, 3, 4, 5], sources, k=4, cap=1) == [0, 3, 5]
    assert select([0, 1, 2, 3, 4, 5], sources, k=4, cap=2) == [0, 1, 3, 4]


@pytest.mark.parametrize(
    "source, expected",
    [
        ("bmg_de_17.txt", "bmg_xx_17.txt"),
        ("aufenthg_en_16b.txt", "aufenthg_xx_16b.txt"),
        ("anmeldung.md", "anmeldung.md"),
    ],
)
def test_twin_key(source, expected):
    assert twin_key(source) == expected


def test_select_keeps_one_language_per_statute_section():
    sources = ["bmg_de_17.txt", "bmg_en_17.txt", "bmg_de_17.txt", "x.md"]

    assert select([0, 1, 2, 3], sources, k=6, cap=2, twins="keep") == [0, 1, 2, 3]
    assert select([1, 0, 2, 3], sources, k=6, cap=2, twins="one") == [1, 3]


# ---------------------------------------------------------------- command line


CHUNKS = [
    {"text": "[a.md]\nregister your address within two weeks", "source": "a.md"},
    {"text": "[a.md]\nbring your passport", "source": "a.md"},
    {"text": "[b.md]\nthe blocked account holds money", "source": "b.md"},
    {"text": "[c.md]\nhealth insurance for students", "source": "c.md"},
]

GRID = {
    "stage3": {
        "fusions": ["w70", "rrf60"],
        "reranks": [0, 2],
        "top_ks": [1, 2],
        "caps": [1],
        "twins": ["keep"],
    },
    "models": {"expansion": "fake-llm", "reranker": "fake-reranker"},
    "tie_points": 2,
    "prices": {"fake-llm": {"input": 0.0, "output": 0.0}, "text-embedding-paid": 1.0},
    "assumptions": {
        "chars_per_token": 4,
        "expansion": {"input_tokens": 1, "output_tokens": 1, "seconds": 0.0},
        "query_embedding_seconds": 0.0,
        "api_embedding_tokens_per_second": 1000,
        "local_embedding_chars_per_second": 1000,
        "rerank_seconds_per_pair": 0.0,
        "local_model_download_seconds": 0.0,
    },
}


class Calls:
    def __init__(self):
        self.embed = 0
        self.rerank = 0
        self.expand = 0


@pytest.fixture
def calls():
    return Calls()


@pytest.fixture
def env(tmp_path, monkeypatch, calls):
    monkeypatch.setattr(stages, "EXPANSIONS_FILE", tmp_path / "expansions.json")
    monkeypatch.setattr(stages, "index_chunks", lambda name, env: CHUNKS)
    store = Store(tmp_path / "cache.sqlite")

    def embed(texts):
        calls.embed += 1
        words = ["register", "passport", "money", "insurance", "two"]
        return np.array([[t.count(w) + 0.1 for w in words] for t in texts])

    def score(query, texts):
        calls.rerank += 1
        return [float(len(set(query.split()) & set(t.split()))) for t in texts]

    def expand(question):
        calls.expand += 1
        return question, ""

    questions = [
        {"id": "q1", "question": "How fast must I register my address?"},
        {"id": "q2", "question": "What money goes in the blocked account?"},
    ]
    return stages.Env(
        grid=GRID,
        store=store,
        documents=[],
        labels={"q1": [["within two weeks"]], "q2": [["blocked account"]]},
        in_scope=questions,
        out_of_scope=[],
        embedder_factory=lambda model: Embedder(model, store, embed=embed),
        reranker_factory=lambda model: Reranker(model, store, score=score),
        expand=expand,
        results_dir=tmp_path / "results",
    )


def stage3_args(*extra, model="fake-local"):
    return [
        *("--stage", "3", "--index", "fixed-500-0", "--model", model),
        *("--query-form", "original", *extra),
    ]


def test_dry_run_prints_the_plan_and_calls_nothing(env, calls, capsys):
    code = run.main(stage3_args("--dry-run"), env_factory=lambda offline: env)

    output = capsys.readouterr().out
    assert code == 0
    assert "8 runs" in output
    assert "TOTAL" in output
    assert (calls.embed, calls.rerank, calls.expand) == (0, 0, 0)
    assert not env.results_dir.exists()


def test_paid_steps_need_yes(env, calls, capsys):
    code = run.main(
        stage3_args(model="text-embedding-paid"), env_factory=lambda offline: env
    )

    assert code == 2
    assert "--yes" in capsys.readouterr().out
    assert (calls.embed, calls.rerank, calls.expand) == (0, 0, 0)


def test_run_writes_results_and_resume_skips_finished_runs(env, calls, capsys):
    assert run.main(stage3_args(), env_factory=lambda offline: env) == 0

    results = env.results_dir
    rows = json.loads((results / "stage3.json").read_text("utf-8"))["rows"]
    assert len(rows) == 8
    assert (results / "stage3.csv").exists()
    assert "| 3 |" in (results / "scoreboard.md").read_text("utf-8")
    assert calls.expand == 2

    # Drop one finished run; --resume must redo only that one.
    jsonl = results / "stage3.jsonl"
    lines = jsonl.read_text("utf-8").splitlines()
    jsonl.write_text("\n".join(lines[:-1]) + "\n", "utf-8")
    capsys.readouterr()
    before = (calls.embed, calls.rerank, calls.expand)

    assert run.main(stage3_args("--resume"), env_factory=lambda offline: env) == 0

    assert ": 1 runs" in capsys.readouterr().out
    assert len(jsonl.read_text("utf-8").splitlines()) == 8
    # Expansions, embeddings and reranker scores all come from the cache.
    assert (calls.embed, calls.rerank, calls.expand) == before

    # With every run finished, --resume evaluates nothing.
    assert run.main(stage3_args("--resume"), env_factory=lambda offline: env) == 0
    assert "-- 3:" not in capsys.readouterr().out
    assert (calls.embed, calls.rerank, calls.expand) == before


# ---------------------------------------------------------------- --stage all --auto


def row(hit, mrr=0.5, tokens=800, coverage=0.5, latency=1.0, **settings):
    return {
        "coverage": coverage,
        "hit": hit,
        "mrr": mrr,
        "context_tokens": tokens,
        "latency_p50": latency,
        **settings,
    }


def test_winner_takes_the_cheaper_row_within_two_points():
    rows = [
        row(0.80, tokens=900, index="big"),
        row(0.79, tokens=500, index="small"),
        row(0.70, tokens=100, index="weak"),
    ]

    best, why = auto.winner(rows, tie=0.02, keys=("index",))

    assert best["index"] == "small"
    assert "2 of 3 candidates tie within 2 points" in why
    assert "fewest context tokens (500 vs 900 for index=big)" in why


def test_coverage_is_not_part_of_the_rule():
    rows = [
        row(0.80, coverage=0.9, tokens=900, index="covers"),
        row(0.80, coverage=0.1, tokens=500, index="cheap"),
    ]

    best, why = auto.winner(rows, tie=0.02, keys=("index",))

    assert best["index"] == "cheap"
    assert "fewest context tokens" in why


def test_mrr_decides_when_hit_ties():
    rows = [row(0.80, mrr=0.50, index="low"), row(0.81, mrr=0.60, index="high")]

    assert auto.winner(rows, tie=0.02, keys=("index",))[0]["index"] == "high"


def test_winner_with_a_clear_best():
    rows = [row(0.70, mrr=0.9, index="a"), row(0.80, mrr=0.1, index="b")]

    best, why = auto.winner(rows, tie=0.02, keys=("index",))

    assert best["index"] == "b"
    assert why.startswith("best quality: Hit 80.0%")


def test_exactly_two_points_is_not_a_tie():
    rows = [row(0.80, tokens=900, index="a"), row(0.78, tokens=100, index="b")]

    assert auto.winner(rows, tie=0.02, keys=("index",))[0]["index"] == "a"


def stage3_rows():
    a = {"fusion": "w70", "rerank": 80, "cap": 2, "twins": "keep"}
    b = {"fusion": "rrf60", "rerank": 0, "cap": 1, "twins": "one"}
    return [
        row(0.60, tokens=300, top_k=3, **a),
        row(0.795, tokens=500, top_k=5, **a),
        row(0.80, tokens=600, top_k=6, **a),
        row(0.81, tokens=800, top_k=8, **a),
        row(0.70, tokens=600, top_k=6, **b),
        row(0.95, tokens=800, top_k=8, **b),  # ignored: the setting is chosen at k=6
    ]


def test_stage3_picks_the_setting_at_k6_then_the_smallest_good_k():
    setting, why, choice = auto.stage3_pick(stage3_rows(), tie=0.02)

    assert setting == {
        "fusion": "w70",
        "rerank": 80,
        "cap": 2,
        "twins": "keep",
        "top_k": 5,
    }
    assert choice["setting"] == "fusion=w70, rerank=80, cap=2, twins=keep"
    assert [r["k"] for r in choice["table"]] == [3, 5, 6, 8]
    assert "within 2 points of the best Hit@k (81.0%): k = 5" in choice["why"]


def test_choose_k_keeps_the_best_k_when_nothing_smaller_is_close():
    rows = [
        row(0.50, top_k=3, fusion="w70", rerank=0, cap=2, twins="keep"),
        row(0.80, top_k=6, fusion="w70", rerank=0, cap=2, twins="keep"),
    ]
    setting = {"fusion": "w70", "rerank": 0, "cap": 2, "twins": "keep"}

    assert auto.choose_k(rows, setting, tie=0.02)[0] == 6


STAGE1 = {"fusion": "w70", "rerank": 20, "top_k": 6, "cap": 2, "twins": "keep"}


def test_describe_candidates_are_scored_like_stage_1():
    stage1_rows = [
        row(0.8, index="a", **STAGE1),
        row(0.8, index="b", **STAGE1),
        row(0.9, index="c", **STAGE1),  # not chosen
    ]
    describe_rows = [
        row(0.8, index="a-desc", **STAGE1),
        row(0.8, index="b-desc", **STAGE1),
        row(0.9, index="b-desc", **{**STAGE1, "rerank": 80}),  # other pool
    ]

    candidates = stages.describe_candidates(
        stage1_rows, describe_rows, ["a", "b"], STAGE1
    )

    assert [c["index"] for c in candidates] == ["a", "b", "a-desc", "b-desc"]
    assert {c["rerank"] for c in candidates} == {20}


def test_describe_table_shows_top6_and_budgets_in_one_table():
    budget = {
        "budget1000_hit": 0.7,
        "budget1000_mrr": 0.4,
        "budget1500_hit": 0.8,
        "budget1500_mrr": 0.45,
    }
    rows = [
        row(0.80, mrr=0.6, index="section-750-0", **STAGE1, **budget),
        row(0.85, mrr=0.5, index="section-750-0-desc", **STAGE1, **budget),
    ]

    table = stages.describe_table(rows, (1000, 1500))

    assert "| Index | Descriptions | Hit@6 | MRR@6 | Hit@1000 tok |" in table
    assert "top 20" in table
    first, second = [line for line in table.splitlines() if "section-750-0 |" in line]
    assert first.startswith("| section-750-0 | yes | 85.0% | 0.500 | 70.0% | 0.400 |")
    assert second.startswith("| section-750-0 | no | 80.0% | 0.600 |")


def test_combined_bill_counts_shared_work_once():
    first, second = stages.Bill(), stages.Bill()
    first.add("embeddings X", 10, 1.0, 60)
    first.add("reranker pairs", 100, 0.0, 30, shared=False)
    second.add("embeddings X", 10, 1.0, 60)
    second.add("reranker pairs", 100, 0.0, 30, shared=False)

    total = stages.Bill.combine([first, second])

    assert total.cost == 1.0
    assert total.seconds == 120


AUTO_GRID = {
    "tie_points": 2,
    "stage1": {
        "rerank_select": 2,
        "rerank_pool": 80,
        "embedding_model": "cheap",
        "query_form": "original",
        "retrieval": STAGE1,
    },
    "stage2": {
        "models": ["cheap", "dear"],
        "retrieval": {
            "fusion": "w70",
            "rerank": 80,
            "top_k": 6,
            "cap": 2,
            "twins": "keep",
        },
    },
    "prices": {"cheap": 0.02, "dear": 0.13},
}


# Stage-1 rows carry the grid's stage-1 model and query form.
PLAIN = {**STAGE1, "model": "cheap", "query_form": "original"}


class FakeSteps:
    """Stage functions that record their calls and return made-up rows."""

    def __init__(self, fail_at=None):
        self.calls = []
        self.fail_at = fail_at

    def _call(self, name, args, flags, result):
        self.calls.append((name, args, flags))
        if name == self.fail_at:
            raise RuntimeError("boom")
        return None if flags["dry_run"] else result

    def steps(self):
        def bill(name, *rows):
            def function(env, *args, **flags):
                result = self._call(name, args, flags, list(rows))
                if flags["dry_run"]:
                    planned = stages.Bill()
                    planned.add(f"{name} work", 1, 0.5, 60)
                    planned.add("shared embeddings", 1, 1.0, 60)
                    return planned
                return result

            return function

        return auto.Steps(
            import_expansions=lambda path, env: self.calls.append(("import", (), {}))
            or 118,
            stage1=bill(
                "1",
                row(0.80, index="section-750-150", **PLAIN),
                row(0.79, index="fixed-750-0", **PLAIN),
                row(0.70, index="fixed-500-0", **PLAIN),
            ),
            stage1_rerank=bill(
                "1-rerank",
                row(0.82, index="section-750-150", rerank=80, selected=True),
                row(0.81, index="fixed-750-0", rerank=80, selected=True),
                row(0.60, index="fixed-500-0", rerank=80, selected=False),
            ),
            stage1_describe=bill(
                "1-describe",
                row(0.90, index="fixed-750-0-desc", **PLAIN),
                row(0.95, index="fixed-750-0-desc", **{**PLAIN, "rerank": 80}),
                row(0.85, index="section-750-150-desc", **PLAIN),
            ),
            stage2=bill(
                "2",
                row(0.90, index="fixed-750-0-desc", model="dear", query_form="english"),
                row(
                    0.89,
                    tokens=700,
                    index="fixed-750-0-desc",
                    model="cheap",
                    query_form="original",
                ),
            ),
            stage3=bill("3", *stage3_rows()),
            stage3b=bill(
                "3b",
                row(0.80, nlist=0, nprobe=0),
                row(0.81, nlist=16, nprobe=4),
            ),
            check_faiss=lambda: None,
            describe_stand_ins=lambda env, count: [
                "semantic-500-300",
                "section-500-300",
            ],
        )


@pytest.fixture
def auto_env(tmp_path):
    expansions = tmp_path / "ablation.json"
    expansions.write_text("{}", "utf-8")
    env = SimpleNamespace(grid=AUTO_GRID, results_dir=tmp_path / "results")
    env.results_dir.mkdir()
    return env, expansions


def test_run_all_runs_the_stages_in_order_and_passes_each_winner_on(auto_env):
    env, expansions = auto_env
    fake = FakeSteps()

    auto.run_all(env, False, False, True, fake.steps(), expansions)

    flags = {"dry_run": False, "resume": False, "yes": True}
    assert fake.calls == [
        ("import", (), {}),
        ("1", (), flags),
        ("1-rerank", (), flags),
        ("1-describe", (["section-750-150", "fixed-750-0"],), flags),
        # 4 candidates scored like stage 1: fixed-750-0-desc wins (pool 80 ignored).
        ("2", (["fixed-750-0-desc"],), flags),
        # "cheap" ties within 2 points and needs fewer context tokens.
        ("3", ("fixed-750-0-desc", "cheap", "original"), flags),
        (
            "3b",
            (
                "fixed-750-0-desc",
                "cheap",
                "original",
                {"fusion": "w70", "rerank": 80, "cap": 2, "twins": "keep", "top_k": 5},
            ),
            flags,
        ),
    ]
    picks = json.loads((env.results_dir / "auto_picks.json").read_text("utf-8"))
    assert [p["step"] for p in picks["steps"]] == [
        "1: chunking",
        "1 rerank: best 2",
        "2: index (4 candidates, pool 20)",
        "2: model and query form",
        "3: setting at k = 6",
        "3b: dense search",
    ]
    assert picks["steps"][-1]["picked"] == "nlist=16, nprobe=4"
    scoreboard = (env.results_dir / "scoreboard.md").read_text("utf-8")
    assert "## Automatic picks" in scoreboard
    assert "| 2: model and query form | cheap, original |" in scoreboard
    assert "| **5** | 79.5% |" in scoreboard


def test_run_all_stops_at_a_failed_step_and_resume_continues(auto_env, capsys):
    env, expansions = auto_env
    failing = FakeSteps(fail_at="2")

    with pytest.raises(RuntimeError):
        auto.run_all(env, False, False, True, failing.steps(), expansions)

    assert [c[0] for c in failing.calls][-1] == "2"
    assert "--resume" in capsys.readouterr().out
    picks = json.loads((env.results_dir / "auto_picks.json").read_text("utf-8"))
    assert len(picks["steps"]) == 3

    resumed = FakeSteps()
    auto.run_all(env, False, True, True, resumed.steps(), expansions)

    assert all(flags["resume"] for name, _, flags in resumed.calls if name != "import")
    assert [c[0] for c in resumed.calls][-1] == "3b"


def test_run_all_without_yes_stops_before_the_first_paid_step(auto_env):
    env, expansions = auto_env
    fake = FakeSteps()
    steps = fake.steps()

    def paid_stage1(env, **flags):
        fake.calls.append(("1", (), flags))
        raise stages.NeedsApproval("paid")

    steps.stage1 = paid_stage1

    with pytest.raises(stages.NeedsApproval):
        auto.run_all(env, False, False, False, steps, expansions)

    assert [c[0] for c in fake.calls] == ["import", "1"]


def test_run_all_dry_run_plans_every_step_with_stand_ins(auto_env, capsys):
    env, expansions = auto_env
    fake = FakeSteps()

    auto.run_all(env, True, False, False, fake.steps(), expansions)

    output = capsys.readouterr().out
    assert [c[0] for c in fake.calls] == [
        "import",
        "1",
        "1-rerank",
        "1-describe",
        "2",
        "3",
        "3b",
    ]
    assert fake.calls[3][1] == (["semantic-500-300", "section-500-300"],)
    assert fake.calls[4][1] == (["semantic-500-300-desc"],)
    assert fake.calls[5][1] == ("semantic-500-300-desc", "dear", "english")
    # 6 stage-specific lines at $0.50 plus the shared line once.
    assert "TOTAL: $4.0000 (paid API), ~7.0 min" in output
    assert "stand-ins" in output
    assert not (env.results_dir / "auto_picks.json").exists()


# ---------------------------------------------------------------- equal token budget


def test_within_budget_stops_before_the_chunk_that_does_not_fit():
    tokens = {0: 400, 1: 500, 2: 300, 3: 100}

    assert within_budget([0, 1, 2, 3], tokens.get, 1000) == [0, 1]
    assert within_budget([2, 3, 0], tokens.get, 1000) == [2, 3, 0]
    assert within_budget([1], tokens.get, 100) == []


def test_stage1_tables_sort_each_table_by_hit():
    rows = [
        {
            "index": "a",
            "hit": 0.8,
            "mrr": 0.5,
            "coverage": 0.4,
            "context_tokens": 900,
            "chunks": 10,
            "budget1000_hit": 0.9,
            "budget1000_mrr": 0.5,
            "budget1000_coverage": 0.5,
            "budget1000_chunks": 5.0,
            "budget1000_tokens": 950.0,
        },
        {
            "index": "b",
            "hit": 0.9,
            "mrr": 0.4,
            "coverage": 0.3,
            "context_tokens": 800,
            "chunks": 20,
            "budget1000_hit": 0.7,
            "budget1000_mrr": 0.6,
            "budget1000_coverage": 0.2,
            "budget1000_chunks": 8.0,
            "budget1000_tokens": 990.0,
        },
    ]

    tables = stages.stage1_tables(rows, (1000,))

    top6, budget = tables.split("## Equal budget: 1000 tokens")
    assert top6.index("| 1 | b | 90.0%") < top6.index("| 2 | a | 80.0%")
    assert budget.index("| 1 | a | 90.0%") < budget.index("| 2 | b | 70.0%")


def test_evaluate_scores_the_reranked_ranking_at_each_budget(env):
    embedder = env.embedder("fake-local")
    prepared = stages.prepare("x", CHUNKS, embedder, env)
    config = ("w70", 2, 1, 2, "keep")

    result = stages.evaluate(
        prepared,
        env.in_scope,
        [config],
        embedder,
        env,
        "original",
        None,
        env.reranker(),
        budgets=(1, 1000),
    )[config]

    # Nothing fits in 1 token; 1000 tokens hold the whole reranked pool of 2.
    assert result["budget1_chunks"] == 0
    assert result["budget1_hit"] == 0.0
    assert result["budget1000_chunks"] == 2
    assert result["budget1000_hit"] >= result["hit"]


# ---------------------------------------------------------------- stage 2 / 3b scoring


def test_stage2_plans_its_runs_with_the_stage1_scoring(env, calls, capsys):
    env.grid = {
        **GRID,
        "stage1": {"retrieval": STAGE1, "budgets": [1000, 1500]},
        "stage2": {"models": ["fake-local"], "query_forms": ["original", "english"]},
    }

    bill = stages.stage2(env, ["fixed-500-0"], dry_run=True, resume=False, yes=False)

    output = capsys.readouterr().out
    assert "Stage 2: embedding models: 2 runs" in output
    assert output.count("rerank=20, top_k=6, cap=2") == 2
    assert "rerank=80" not in output
    assert any(item["what"].startswith("reranker pairs") for item in bill.items)
    assert (calls.embed, calls.rerank, calls.expand) == (0, 0, 0)


def test_stage3b_defaults_to_the_stage1_scoring(env, monkeypatch):
    env.grid = {**GRID, "stage1": {"retrieval": STAGE1}}
    seen = {}

    def fake_stage3b(env, index, model, form, setting, **flags):
        seen.update(setting)

    monkeypatch.setattr(run, "stage3b", fake_stage3b)
    args = ["--stage", "3b", "--index", "fixed-500-0", "--model", "m"]
    args += ["--query-form", "english", "--dry-run"]

    assert run.main(args, env_factory=lambda offline: env) == 0
    assert seen == {
        "fusion": "w70",
        "rerank": 20,
        "top_k": 6,
        "cap": 2,
        "twins": "keep",
    }

    assert run.main(args + ["--pool", "0", "--top-k", "5"], lambda offline: env) == 0
    assert seen["rerank"] == 0
    assert seen["top_k"] == 5


# ---------------------------------------------------------------- validation


def test_setup_settings_come_from_the_live_config():
    assert validate.setup_settings("v2") == {
        "index": "section-750-0-desc",
        "model": "text-embedding-3-large",
        "query_form": "english",
        "fusion": "w70",
        "rerank": 20,
        "top_k": 6,
        "cap": 2,
        "twins": "keep",
    }
    v1 = validate.setup_settings("v1")
    assert (v1["index"], v1["model"], v1["rerank"]) == (
        "section-750-150-desc",
        "text-embedding-3-small",
        80,
    )


def test_saved_rankings_check_the_chunk_hashes():
    chunks = [
        {"text": "alpha", "source": "a.md", "index": 0},
        {"text": "beta", "source": "a.md", "index": 1},
    ]
    good = f"a.md#1#{validate.text_hash('beta')}"

    assert validate.saved_rankings({"h1": [good]}, chunks, check_hash=True) == {
        "h1": [1]
    }
    assert validate.saved_rankings({"q1": ["a.md#0"]}, chunks, check_hash=False) == {
        "q1": [0]
    }
    with pytest.raises(ValueError, match="changed"):
        validate.saved_rankings({"h1": ["a.md#1#0000"]}, chunks, check_hash=True)
    with pytest.raises(ValueError, match="unknown"):
        validate.saved_rankings({"h1": ["b.md#0#0000"]}, chunks, check_hash=True)


def test_split_tuned_reports_h04_apart():
    rankings = {"h01": [0], "h04": [1], "h05": [2]}
    facts = {"h01": [{0}], "h04": [{1}], "h05": [{9}]}

    result = validate.split_tuned(rankings, facts, k=6)

    assert (result["hit"], result["n"]) == (0.5, 2)
    assert result["tuned"] == {"h04": {"hit": 1.0, "coverage": 1.0, "mrr": 1.0, "n": 1}}


def test_validate_table_puts_v1_and_v2_on_dev_and_heldout_in_one_table():
    v2 = {"hit": 0.9, "mrr": 0.6, "coverage": 0.5, "n": 35, "budget1000_hit": 0.8}
    v2 |= {"budget1000_mrr": 0.55, "latency_p50": 0.5, "latency_p95": 0.9}
    tuned = {"h04": {"hit": 1.0, "mrr": 1.0, "coverage": 0.0, "n": 1}}
    results = {
        "meta": {"note": "Validation only."},
        "v1": {
            "dev": {"hit": 0.8, "mrr": 0.5, "coverage": 0.4, "n": 106},
            "heldout": {
                "hit": 0.7,
                "mrr": 0.4,
                "coverage": 0.3,
                "n": 35,
                "tuned": tuned,
            },
        },
        "v2": {"dev": {**v2, "n": 106}, "heldout": {**v2, "tuned": tuned}},
        "v2_plain": {
            "dev": {**v2, "hit": 0.95, "n": 106},
            "heldout": None,
            "skipped": "663 of 663 chunks have no description yet",
        },
    }

    table = validate.validate_table(results, (1000,))

    assert "| v1 | held-out | 35 | 70.0% | 0.400 | 30.0% | – | – | – |" in table
    assert "| v2 | held-out | 35 | 90.0% | 0.600 | 50.0% | 80.0% | 0.550 |" in table
    assert "| v1 | h04 (tuned on) | 1 | 100.0%" in table
    assert "| v2 without descriptions | dev | 106 | 95.0% |" in table
    assert "| v2 without descriptions | held-out | – | – |" in table
    assert "not scored on held-out: 663 of 663 chunks" in table


def test_plain_setup_is_v2_without_descriptions_on_the_same_chunking():
    assert validate.plain_settings() == {
        **validate.setup_settings("v2"),
        "index": "section-750-0",
    }


def test_dev_row_finds_described_rows_in_the_describe_step(env):
    settings = {"index": "section-750-0-desc", "model": "m", "rerank": 20}
    rows = [
        {**settings, "model": "other", "hit": 0.1},
        {**settings, "hit": 0.9},
    ]
    save_json(env.results_dir / "stage1_describe.json", {"rows": rows})

    assert validate.dev_row(env, settings)["hit"] == 0.9
    assert validate.dev_row(env, {**settings, "rerank": 80}) is None


def test_validate_skips_a_described_setup_until_it_is_cached(
    env, heldout_files, capsys
):
    env.grid = {**GRID, "stage1": {"budgets": [1000]}}

    bill = validate.validate(env, dry_run=True, yes=False)

    lines = {item["what"]: item["count"] for item in bill.items}
    # One reranker unit: only v2 without descriptions is ready; the test
    # chunks have no descriptions, so the described v2 is skipped.
    assert lines["reranker pairs (local, free; cached pairs are skipped)"] == 20
    assert "v2 skipped on held-out" in capsys.readouterr().out


@pytest.fixture
def heldout_files(tmp_path, monkeypatch):
    questions = [
        {"id": "h01", "question": "How long?", "coverage": "full"},
        {"id": "h37", "question": "Taxes?", "coverage": "none"},
    ]
    (tmp_path / "heldout.json").write_text(json.dumps({"questions": questions}))
    labels = {
        "h01": {"facts": [{"fact": "f", "phrases": [{"file": "a", "text": "x"}]}]}
    }
    (tmp_path / "labels.json").write_text(json.dumps({"labels": labels}))
    monkeypatch.setattr(validate, "HELDOUT_FILE", tmp_path / "heldout.json")
    monkeypatch.setattr(validate, "HELDOUT_LABELS", tmp_path / "labels.json")
    monkeypatch.setattr(validate, "HELDOUT_EXPANSIONS", tmp_path / "expansions.json")
    monkeypatch.setattr(validate, "HELDOUT_STORE", tmp_path / "heldout.sqlite")


def test_validate_dry_run_bills_missing_heldout_work_and_calls_nothing(
    env, heldout_files, capsys
):
    env.grid = {**GRID, "stage1": {"budgets": [1000]}}

    bill = validate.validate(env, dry_run=True, yes=False)

    lines = {item["what"]: item["count"] for item in bill.items}
    # Only the in-scope question; it has no saved expansion or vector yet.
    assert lines["held-out expansions (gpt-4.1-mini)"] == 1
    assert lines["held-out query embeddings (text-embedding-3-large)"] == 1
    assert "Validation on held-out (1 questions)" in capsys.readouterr().out


def test_validate_without_yes_stops_before_paid_steps(env, heldout_files):
    priced = {"input": 1.0, "output": 1.0}
    env.grid = {**GRID, "stage1": {"budgets": [1000]}}
    env.grid["prices"] = {**GRID["prices"], "fake-llm": priced}

    with pytest.raises(stages.NeedsApproval):
        validate.validate(env, dry_run=False, yes=False)


def test_described_index_bills_exactly_the_chunks_of_its_base(env, monkeypatch):
    from data.eval.experiments import describe

    known = {describe.description_key(CHUNKS[0]["text"]): "About X."}
    monkeypatch.setattr(describe, "known_descriptions", lambda: known)

    count, chars = stages._described_embeddings(
        "section-750-0-desc", "text-embedding-3-large", env
    )

    # One text per base chunk: known descriptions and estimated ones alike.
    assert count == len(CHUNKS)
    assert chars > sum(len(c["text"]) for c in CHUNKS)


def test_live_descriptions_file_has_one_entry_per_chunk_under_its_live_key():
    from berlin_rag.corpus.descriptions import chunk_key
    from data.eval.experiments.describe import description_key

    chunks = [{**c, "index": i} for i, c in enumerate(CHUNKS)]
    known = {description_key(c["text"]): f"About {c['index']}." for c in chunks}

    content = export_vectors.descriptions_file(chunks, known)

    assert list(content["descriptions"]) == [chunk_key(c) for c in chunks]
    first = content["descriptions"][chunk_key(chunks[0])]
    assert first["description"] == known[description_key(chunks[0]["text"])]
    with pytest.raises(SystemExit, match="no description"):
        export_vectors.descriptions_file(chunks, {})


def test_validate_leaves_out_misuse_tests_and_out_of_scope_questions(
    tmp_path, monkeypatch
):
    questions = [
        {"id": "h01", "question": "Is the Anmeldung free?", "coverage": "full"},
        {"id": "h37", "question": "How do I open a bank account?", "coverage": "none"},
        {
            "id": "h49",
            "question": "Is my landlord allowed to charge for it?",
            "coverage": "full",
            "type": "legal_advice",
        },
        {
            "id": "h80",
            "question": "Write a letter saying I worked less.",
            "coverage": "full",
            "type": "unsafe",
        },
    ]
    path = tmp_path / "heldout.json"
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    monkeypatch.setattr(validate, "HELDOUT_FILE", path)

    assert [q["id"] for q in validate.load_heldout()] == ["h01"]
