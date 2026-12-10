import json

import pytest

from data.eval.reranker_parity import (
    QUESTION_IDS,
    compare,
    request_hash,
    spearman,
    summarise,
)


def test_parity_uses_40_in_scope_dev_questions():
    questions = {
        q["id"]: q
        for q in json.loads(open("data/eval/100.json", encoding="utf-8").read())[
            "questions"
        ]
    }

    assert len(QUESTION_IDS) == len(set(QUESTION_IDS)) == 40
    assert all(questions[q]["coverage"] != "none" for q in QUESTION_IDS)


@pytest.mark.parametrize(
    "local, pinecone, expected_result",
    [
        (["a", "b"], ["a", "b"], (True, True, 1.0, True)),
        (["a", "b"], ["b", "a"], (True, False, 1.0, False)),
        (["a", "b"], ["a", "c"], (False, False, 0.5, True)),
    ],
)
def test_compare(local, pinecone, expected_result):
    result = compare(local, pinecone)
    assert (
        result["same_set"],
        result["same_order"],
        result["overlap"],
        result["top1"],
    ) == expected_result


def test_spearman():
    assert spearman([0.1, 0.5, 0.9], [1, 2, 3]) == pytest.approx(1.0)
    assert spearman([0.1, 0.5, 0.9], [3, 2, 1]) == pytest.approx(-1.0)


def test_request_hash_changes_with_the_documents():
    assert request_hash("Q", ["a", "b"]) != request_hash("Q", ["b", "a"])
    assert request_hash("Q", ["a"]) == request_hash("Q", ["a"])


def test_summarise_flags_offtopic_differences():
    row = {
        "same_set": True,
        "same_order": False,
        "overlap": 1.0,
        "top1": True,
        "spearman": 0.9,
        "pairs_over_512_tokens": 1,
        "best_semantic_local": 0.21,
        "best_semantic_pinecone": 0.19,
    }

    summary = summarise({"q01": row})

    assert summary["offtopic_decision_differs"] == ["q01"]
    assert summary["different_order_only"] == ["q01"]
    assert summary["same_top6_ids"] == 1
