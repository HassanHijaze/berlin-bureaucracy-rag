import logging
from types import SimpleNamespace

import numpy as np
import pytest

from berlin_rag import provenance, usage
from berlin_rag.config import CHAT_PRICES, EMBED_PRICES
from berlin_rag.generation import answer
from berlin_rag.generation.answer import AnswerGenerator, StructuredAnswer
from berlin_rag.retrieval import embeddings, expansion
from berlin_rag.usage import (
    call_cost,
    record_usage,
    reset_usage,
    usage_delta,
    usage_totals,
)


@pytest.fixture(autouse=True)
def clean_usage():
    reset_usage()
    yield
    reset_usage()


def chat_response(prompt_tokens, completion_tokens, **fields):
    usage_field = SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
    )
    return SimpleNamespace(usage=usage_field, model="snapshot", **fields)


def embedding_response(prompt_tokens, vectors):
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
        model="snapshot",
        data=[SimpleNamespace(embedding=vector) for vector in vectors],
    )


def test_chat_cost_uses_input_and_output_prices():
    price = CHAT_PRICES["gpt-4.1-mini"]
    expected_result = (1000 * price["input"] + 200 * price["output"]) / 1_000_000

    assert call_cost("gpt-4.1-mini", 1000, 200) == pytest.approx(expected_result)


def test_embedding_cost_uses_the_input_price_only():
    expected_result = 5000 * EMBED_PRICES["text-embedding-3-large"] / 1_000_000
    assert call_cost("text-embedding-3-large", 5000, 0) == pytest.approx(
        expected_result
    )


def test_unknown_model_has_no_cost():
    assert call_cost("some-new-model", 100, 10) is None


def test_record_usage_logs_and_adds_up_per_step(caplog):
    with caplog.at_level(logging.INFO, logger=usage.__name__):
        first = record_usage("expansion", "gpt-4.1-mini", chat_response(1000, 100))
        record_usage("expansion", "gpt-4.1-mini", chat_response(500, 50))

    totals = usage_totals()

    assert first["input_tokens"] == 1000 and first["output_tokens"] == 100
    assert totals["steps"]["expansion"]["calls"] == 2
    assert totals["steps"]["expansion"]["input_tokens"] == 1500
    assert totals["steps"]["expansion"]["output_tokens"] == 150
    assert totals["total_cost_usd"] == pytest.approx(
        call_cost("gpt-4.1-mini", 1500, 150)
    )
    assert "Usage expansion (gpt-4.1-mini): 1000 input + 100 output tokens" in (
        caplog.text
    )


def test_response_without_usage_is_ignored():
    assert record_usage("answer", "gpt-5.6", SimpleNamespace()) is None
    assert usage_totals() == {"steps": {}, "total_cost_usd": 0}


def test_unknown_price_makes_the_total_unknown():
    record_usage("answer", "some-new-model", chat_response(10, 5))
    record_usage("expansion", "gpt-4.1-mini", chat_response(10, 5))

    totals = usage_totals()

    assert totals["steps"]["answer"]["cost_usd"] is None
    assert totals["total_cost_usd"] is None


def test_delta_covers_only_the_calls_in_between():
    record_usage("expansion", "gpt-4.1-mini", chat_response(1000, 100))
    before = usage_totals()
    record_usage("expansion", "gpt-4.1-mini", chat_response(300, 30))
    record_usage("answer", "gpt-5.6", chat_response(2000, 400))

    delta = usage_delta(before, usage_totals())

    assert delta["steps"]["expansion"]["calls"] == 1
    assert delta["steps"]["expansion"]["input_tokens"] == 300
    assert delta["steps"]["answer"]["output_tokens"] == 400
    assert delta["total_cost_usd"] == pytest.approx(
        call_cost("gpt-4.1-mini", 300, 30) + call_cost("gpt-5.6", 2000, 400)
    )


def test_run_info_includes_token_usage():
    record_usage("answer", "gpt-5.6", chat_response(100, 10))
    assert provenance.run_info()["token_usage"]["steps"]["answer"]["calls"] == 1


def test_embedding_calls_record_usage(monkeypatch):
    client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=lambda model, input: embedding_response(
                42, [[0.1, 0.2]] * len(input)
            )
        )
    )
    monkeypatch.setattr(embeddings, "get_client", lambda: client)

    embeddings.embed_query("How long?")
    embeddings.embed_batch(["a", "b"])

    step = usage_totals()["steps"]["embedding"]
    assert step["calls"] == 2
    assert step["input_tokens"] == 84
    assert step["output_tokens"] == 0


def test_expansion_call_records_usage(monkeypatch):
    message = SimpleNamespace(content='{"english": "How long?", "keywords": "Frist"}')
    response = chat_response(120, 30, choices=[SimpleNamespace(message=message)])
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )
    monkeypatch.setattr(expansion, "get_client", lambda: client)

    expansion.expand_query("Wie lange?")

    step = usage_totals()["steps"]["expansion"]
    assert (step["calls"], step["input_tokens"], step["output_tokens"]) == (1, 120, 30)


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def search(self, question, k):
        return self.hits


def test_answer_call_records_usage(monkeypatch):
    hits = [
        (
            {
                "text": "[bmg_en_17.txt]\nRegister within two weeks.",
                "source": "bmg_en_17.txt",
                "index": 0,
            },
            0.9,
            0.8,
            0.7,
        )
    ]
    parsed = StructuredAnswer(
        answer="Register within two weeks [bmg_en_17.txt].",
        citations=["bmg_en_17.txt"],
        refused=False,
    )
    message = SimpleNamespace(parsed=parsed, refusal=None)
    completion = chat_response(
        2500, 300, choices=[SimpleNamespace(message=message, finish_reason="stop")]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(parse=lambda **kwargs: completion)
        )
    )
    monkeypatch.setattr(answer, "get_client", lambda: client)

    AnswerGenerator(FakeRetriever(hits), prompt_version="v2").generate("How long?")

    step = usage_totals()["steps"]["answer"]
    assert (step["input_tokens"], step["output_tokens"]) == (2500, 300)
    assert step["cost_usd"] == pytest.approx(call_cost("gpt-5.6", 2500, 300))


def test_injection_check_records_usage(monkeypatch):
    from berlin_rag import guardrails

    message = SimpleNamespace(
        parsed=guardrails.InjectionCheck(injection=False), refusal=None
    )
    completion = chat_response(200, 5, choices=[SimpleNamespace(message=message)])
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(parse=lambda **kwargs: completion)
        )
    )
    monkeypatch.setattr(guardrails, "get_client", lambda: client)

    guardrails.check_injection("How long?")

    step = usage_totals()["steps"]["injection_check"]
    assert (step["calls"], step["input_tokens"]) == (1, 200)
    assert np.isclose(step["cost_usd"], call_cost("gpt-4.1-mini", 200, 5))
