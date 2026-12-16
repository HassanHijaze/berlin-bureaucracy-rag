"""Cost per component: log parsing, the dry-run estimate, mean cents, rankings."""

import pytest

from eval.component_cost import (
    KeepFirstTime,
    answer_cases,
    answer_seconds,
    chunk_id,
    corpus_tokens,
    evidence_ids,
    expected_cost,
    mean_cents,
    mean_tokens,
    parse_timing_log,
    parse_usage_log,
    rank_of,
    ranked_ids,
    reranker_fixes,
    save,
    scored_ids,
)

LOG = [
    "INFO berlin_rag.usage: Usage injection_check (gpt-4.1-mini): 231 input + 6 "
    "output tokens, cost $0.000100",
    "INFO berlin_rag.usage: Usage expansion (gpt-4.1-mini): 232 input + 69 output "
    "tokens, cost $0.000200",
    "INFO berlin_rag.retrieval.rerank: Timing reranker: 0.768 s",
    "INFO berlin_rag.usage: Usage answer (gpt-5.6): 2268 input + 397 output tokens, "
    "cost $0.017000",
    "INFO berlin_rag.usage: Usage injection_check (gpt-4.1-mini): 212 input + 6 "
    "output tokens, cost $0.000100",
    "INFO berlin_rag.usage: Usage answer (gpt-5.6): 2106 input + 362 output tokens, "
    "cost $0.013000",
]


def test_parse_usage_log_sums_calls_and_cost_per_step():
    steps = parse_usage_log(LOG)

    assert steps["injection_check"] == {"calls": 2, "cost_usd": 0.0002}
    assert steps["answer"] == {"calls": 2, "cost_usd": 0.03}
    assert steps["expansion"]["calls"] == 1
    assert "reranker" not in steps


def test_expected_cost_scales_the_logged_cost_per_question():
    # 0.0304 dollars over 2 questions -> 0.0152 per question.
    assert expected_cost(parse_usage_log(LOG), 10) == 0.152


def test_expected_cost_is_zero_without_injection_checks():
    assert expected_cost({}, 76) == 0.0


def test_mean_cents_counts_a_missing_step_as_zero():
    per_question = [
        {"steps": {"answer": {"cost_usd": 0.012}, "expansion": {"cost_usd": 0.0002}}},
        {"steps": {"expansion": {"cost_usd": 0.0002}}},
    ]

    means = mean_cents(per_question)

    assert means["answer"] == 0.6
    assert means["expansion"] == 0.02
    assert means["embedding"] == 0.0
    assert means["total"] == 0.62


def test_mean_cents_of_no_questions_is_zero():
    assert mean_cents([])["total"] == 0.0


def test_scored_ids_flattens_the_v2_verdict_lists():
    summary = {
        "v2": {"answers": {"verdicts": {"complete": ["h02", "h01"], "risky": ["h43"]}}}
    }

    assert scored_ids(summary) == ["h01", "h02", "h43"]


def test_answer_cases_are_the_labelled_dev_and_the_scored_heldout_questions():
    dev = answer_cases("dev")
    heldout = answer_cases("heldout")

    assert len(dev) == 106
    assert len(heldout) == 76
    assert {"h79", "h80"}.isdisjoint(case["id"] for case in heldout)
    assert all(case["question"] for case in dev + heldout)


@pytest.mark.parametrize("name", ["final_dev_answers.jsonl", "final_dev.log"])
def test_save_never_writes_a_final_run_file(tmp_path, name):
    target = tmp_path / name
    target.write_text("original", encoding="utf-8")

    with pytest.raises(SystemExit):
        save({"answers": {}}, target)

    assert target.read_text(encoding="utf-8") == "original"


def test_save_writes_the_results_file(tmp_path):
    target = tmp_path / "component_cost.json"

    save({"answers": {}}, target)

    assert target.read_text(encoding="utf-8").startswith("{")


def test_parse_timing_log_gives_calls_p50_and_p95_per_step():
    lines = [
        "INFO berlin_rag.retrieval.expansion: Timing expansion: 1.0 s",
        "INFO berlin_rag.retrieval.hybrid: Timing first-stage search: 0.004 s",
        "INFO berlin_rag.retrieval.expansion: Timing expansion: 2.0 s",
        "INFO berlin_rag.retrieval.expansion: Timing expansion: 3.0 s",
        "INFO berlin_rag.usage: Usage answer (gpt-5.6): 1 input + 1 output tokens",
    ]

    steps = parse_timing_log(lines)

    assert steps["expansion"]["n"] == 3
    assert steps["expansion"]["p50"] == 2.0
    assert steps["first-stage search"]["n"] == 1
    assert "answer" not in steps


def test_answer_seconds_gives_p50_and_p95_of_the_full_answer_time():
    rows = [{"seconds": s} for s in (4.0, 5.0, 6.0)]

    assert answer_seconds(rows) == {"n": 3, "p50": 5.0, "p95": 5.9}
    assert answer_seconds([]) == {"n": 0, "p50": None, "p95": None}


def test_mean_tokens_averages_per_step_and_counts_missing_steps_as_zero():
    per_question = [
        {"steps": {"answer": {"input_tokens": 2000, "output_tokens": 100}}},
        {"steps": {"answer": {"input_tokens": 1000, "output_tokens": 300}}},
        {"steps": {}},
    ]

    means = mean_tokens(per_question)

    assert means["answer"] == {"input": 1000.0, "output": 133.3}
    assert means["expansion"] == {"input": 0.0, "output": 0.0}
    assert means["total"] == {"input": 1000.0, "output": 133.3}


def test_corpus_tokens_sums_the_tokens_of_every_chunk():
    assert corpus_tokens(["a b c", "d e"], str.split) == 5


CHUNKS = [
    {"source": "a.md", "index": 0},
    {"source": "a.md", "index": 1},
    {"source": "b.md", "index": 0},
]


def test_chunk_id_is_file_and_index():
    assert chunk_id(CHUNKS[1]) == "a.md#1"


def test_ranked_ids_numbers_the_ranking_from_one():
    assert ranked_ids({"q1": [2, 0]}, CHUNKS) == {"q1": [[1, "b.md#0"], [2, "a.md#0"]]}


def test_evidence_ids_lists_the_chunks_of_each_fact():
    facts = {"q1": [{1, 0}, set()]}

    assert evidence_ids(facts, CHUNKS) == {"q1": [["a.md#0", "a.md#1"], []]}


def test_rank_of_finds_a_chunk_or_returns_none():
    ranking = [[1, "b.md#0"], [2, "a.md#0"]]

    assert rank_of(ranking, "a.md#0") == 2
    assert rank_of(ranking, "a.md#1") is None


def test_reranker_fixes_reports_facts_moved_into_the_top_k():
    before = {"q1": [[1, "x#0"], [2, "x#1"], [3, "a.md#0"]], "q2": [[1, "b.md#0"]]}
    after = {"q1": [[1, "a.md#0"], [2, "x#0"]], "q2": [[1, "b.md#0"]]}
    evidence = {"q1": [["a.md#0"], ["x#1"]], "q2": [["b.md#0"]]}

    fixes = reranker_fixes(before, after, evidence, k=2)

    # q1's first fact moves 3 -> 1; its second drops out (not a fix); q2 was
    # already in the top k.
    assert fixes == [{"id": "q1", "chunk": "a.md#0", "before": 3, "after": 1}]


def test_reranker_fixes_counts_a_chunk_outside_the_saved_ranking():
    fixes = reranker_fixes(
        {"q1": [[1, "x#0"]]}, {"q1": [[1, "a.md#0"]]}, {"q1": [["a.md#0"]]}, k=1
    )

    assert fixes == [{"id": "q1", "chunk": "a.md#0", "before": None, "after": 1}]


def test_reranker_fixes_skips_a_fact_already_in_the_top_k_via_another_chunk():
    before = {"q1": [[1, "a.md#1"], [2, "a.md#0"]]}
    after = {"q1": [[1, "a.md#0"]]}

    assert reranker_fixes(before, after, {"q1": [["a.md#0", "a.md#1"]]}, k=1) == []


class FakeStore:
    def __init__(self):
        self.times = {}
        self.other = "passed through"

    def get_time(self, model, query, scope):
        return self.times.get((model, query, scope))

    def put_time(self, model, query, scope, seconds, pairs):
        self.times[model, query, scope] = (seconds, pairs)


def test_keep_first_time_never_replaces_a_stored_reranker_time():
    store = FakeStore()
    kept = KeepFirstTime(store)

    kept.put_time("m", "q", "plain", 0.8, 20)
    kept.put_time("m", "q", "plain", 0.1, 3)
    kept.put_time("m", "q", "described", 0.9, 20)

    assert store.times == {
        ("m", "q", "plain"): (0.8, 20),
        ("m", "q", "described"): (0.9, 20),
    }
    assert kept.other == "passed through"


def test_save_writes_one_line_without_indent(tmp_path):
    path = tmp_path / "component_rankings.json"

    save({"dev": {"q1": [[1, "a.md#0"]]}}, path, indent=None)

    assert "\n" not in path.read_text("utf-8")
