"""Tests for the dry-run cost estimate of an answer run."""

import pytest

from berlin_rag.config import (
    CHAT_MODEL,
    MAX_COMPLETION_TOKENS_ANSWER,
)
from berlin_rag.usage import call_cost
from data.eval.answer_cost import estimate_question, format_estimate, tokens

CHUNKS = {
    "a.md#0#x": {"source": "a.md", "index": 0, "text": "Register within two weeks."},
    "b.md#0#y": {"source": "b.md", "index": 0, "text": "The Anmeldung is free."},
}


def record(**changes):
    base = {
        "question": "How long do I have to register?",
        "answer": "Two weeks [a.md].",
        "blocked": None,
        "chunks": ["a.md#0#x", "b.md#0#y"],
    }
    return {**base, **changes}


def test_tokens_round_up():
    assert tokens("") == 0
    assert tokens("abcd") == 1
    assert tokens("abcde") == 2


def test_pattern_blocked_question_costs_nothing():
    estimate = estimate_question(record(blocked="prompt_injection", chunks=[]), CHUNKS)

    assert estimate == {"low": 0.0, "high": 0.0, "answer_call": False}


def test_offtopic_question_has_no_answer_call():
    estimate = estimate_question(record(blocked="offtopic", chunks=[]), CHUNKS)

    assert estimate["answer_call"] is False
    assert 0 < estimate["low"] == estimate["high"]


def test_answered_question_ranges_from_visible_answer_to_the_cap():
    estimate = estimate_question(record(), CHUNKS)
    blocked = estimate_question(record(blocked="offtopic"), CHUNKS)

    answer_low = estimate["low"] - blocked["low"]
    answer_high = estimate["high"] - blocked["high"]
    cap_minus_visible = MAX_COMPLETION_TOKENS_ANSWER - tokens(record()["answer"])
    assert estimate["answer_call"] is True
    assert answer_high - answer_low == pytest.approx(
        call_cost(CHAT_MODEL, 0, cap_minus_visible), abs=1e-6
    )


def test_missing_chunk_is_an_error():
    with pytest.raises(KeyError):
        estimate_question(record(chunks=["gone.md#0#z"]), CHUNKS)


def test_format_estimate_lists_each_question_and_the_totals():
    report = format_estimate(
        {
            "q01": {"low": 0.01, "high": 0.13, "answer_call": True},
            "g05": {"low": 0.0, "high": 0.0, "answer_call": False},
        }
    )

    assert "q01" in report and "g05" in report
    assert "total" in report
    assert "Per question: 0.50 to 6.50 cents" in report
