"""Tests for the load-test stubs and statistics (no server, no API calls)."""

import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ParsedChatCompletion

from berlin_rag import guardrails, openai_client
from berlin_rag.api.main import create_app
from berlin_rag.config import get_settings
from berlin_rag.generation import answer
from berlin_rag.generation.answer import StructuredAnswer
from berlin_rag.guardrails import InjectionCheck, check_injection
from berlin_rag.retrieval.embeddings import embed_query
from berlin_rag.retrieval.expansion import expand_query
from berlin_rag.usage import reset_usage, usage_totals
from scripts import load_test
from scripts.load_test import (
    FakeOpenAI,
    FakePineconeScorer,
    block_real_openai,
    format_table,
    install_stubs,
    run_level,
    summarize,
)

NO_DELAYS = dict.fromkeys(load_test.DELAYS, 0.0)
VECTORS = np.eye(4)


@pytest.fixture
def fake(monkeypatch):
    client = FakeOpenAI(VECTORS, NO_DELAYS)
    monkeypatch.setattr(openai_client, "_client", client)
    return client


def test_importing_the_script_changes_no_api_key():
    # The invalid keys are only set inside main(), never at import.
    assert load_test.INVALID_KEY not in os.environ.values()


def test_expansion_through_the_fake_keeps_the_question(fake):
    expansion = expand_query("How long do I have to register?")

    assert expansion.english == "How long do I have to register?"
    assert expansion.keywords


def test_injection_check_through_the_fake_says_no_injection(fake):
    assert check_injection("How long do I have to register?") is False


def test_embedding_through_the_fake_is_a_cached_chunk_vector(fake):
    vector = embed_query("How long do I have to register?")

    assert any(np.array_equal(vector, row) for row in VECTORS)
    assert np.array_equal(vector, embed_query("How long do I have to register?"))


def test_fake_answer_cites_the_first_retrieved_file(fake):
    messages = [{"role": "user", "content": "--- CHUNK 1 [bmg_en_17.txt] ---\nText"}]

    completion = fake.chat.completions.parse(
        model="gpt-5.6", messages=messages, response_format=StructuredAnswer
    )

    parsed = completion.choices[0].message.parsed
    assert parsed.citations == ["bmg_en_17.txt"]
    assert "[bmg_en_17.txt]" in parsed.answer
    assert parsed.refused is False


def test_fake_responses_are_real_sdk_types_with_zero_usage(fake):
    completion = fake.chat.completions.parse(
        model="gpt-4.1-mini", messages=[{"content": ""}], response_format=InjectionCheck
    )

    assert isinstance(completion, ParsedChatCompletion)
    message = completion.choices[0].message
    assert message.refusal is None
    assert message.parsed == InjectionCheck(injection=False)
    assert completion.choices[0].finish_reason == "stop"
    assert completion.usage.prompt_tokens == completion.usage.completion_tokens == 0


def test_fake_pinecone_keeps_the_order():
    scores = FakePineconeScorer(0.0).score("q", ["a", "b", "c"])

    assert scores == sorted(scores, reverse=True)
    assert len(scores) == 3


def test_real_openai_client_is_blocked():
    with pytest.raises(RuntimeError, match="must not create"):
        block_real_openai(api_key="x")


def test_summary_counts_errors_and_uses_only_successes_for_latency():
    results = [(1.0, True), (2.0, True), (3.0, True), (9.0, False)]

    summary = summarize(5, results, wall=2.0)

    assert summary == {
        "concurrency": 5,
        "requests": 4,
        "errors": 1,
        "requests_per_second": 1.5,
        "p50_seconds": 2.0,
        "p95_seconds": 2.9,
    }


def test_run_level_sends_every_request_and_counts_failures():
    sent = []
    failing = set(load_test.QUESTIONS[:2])

    def send(question):
        sent.append(question)
        if question in failing:
            raise ConnectionError("dropped")
        return True

    level = run_level(send, concurrency=3, requests=8)

    assert len(sent) == 8
    assert level["requests"] == 8
    assert level["errors"] == 2
    assert set(sent) <= set(load_test.QUESTIONS)


def test_table_handles_a_level_without_successes():
    level = summarize(1, [(1.0, False)], wall=1.0)

    assert "None" in format_table([level])


@pytest.fixture
def fresh_settings():
    """The stubs change the keys and clear the cached settings; clear again."""
    get_settings.cache_clear()
    reset_usage()
    yield
    get_settings.cache_clear()
    reset_usage()


def test_full_ask_request_goes_through_every_fake(monkeypatch, fresh_settings):
    # The real injection check, which the suite's conftest replaces.
    monkeypatch.setattr(answer, "check_injection", guardrails.check_injection)
    install_stubs("stub", NO_DELAYS, patch=monkeypatch)

    with TestClient(create_app()) as client:
        response = client.post("/ask", json={"question": load_test.QUESTIONS[0]})
        assert client.app.state.answer_generator.cache is None

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["refused"] is False
    assert body["answer"].startswith("Stub answer from the load test")
    assert len(body["sources"]) == 1
    assert body["reranker"] == "pinecone"
    # Every stubbed step was called once, at zero tokens.
    steps = usage_totals()["steps"]
    assert set(steps) == {"expansion", "injection_check", "embedding", "answer"}
    for step in steps.values():
        assert step["calls"] == 1
        assert step["input_tokens"] == step["output_tokens"] == 0


def test_stubs_leave_no_real_key_and_block_the_real_client(monkeypatch, fresh_settings):
    install_stubs("stub", NO_DELAYS, patch=monkeypatch)

    settings = get_settings()
    assert settings.openai_api_key.get_secret_value() == load_test.INVALID_KEY
    assert settings.pinecone_api_key.get_secret_value() == load_test.INVALID_KEY
    with pytest.raises(RuntimeError, match="must not create"):
        openai_client.OpenAI(api_key="x")
