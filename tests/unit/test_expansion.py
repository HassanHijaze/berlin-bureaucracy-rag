from types import SimpleNamespace

import pytest

from berlin_rag.retrieval import expansion
from berlin_rag.retrieval.expansion import (
    QueryExpansion,
    expand_query,
    parse_expansion,
)


@pytest.fixture
def fake_client(monkeypatch):
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        message = SimpleNamespace(
            content=(
                "English: How long do I have to register?\n"
                "German:  Anmeldung Wohnung Frist § 17 BMG\n"
            )
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(expansion, "get_client", lambda: client)
    return requests


def test_expand_query(fake_client):
    expected_result = QueryExpansion(
        english="How long do I have to register?",
        keywords="Anmeldung Wohnung Frist § 17 BMG",
    )

    assert expand_query("Wie lange habe ich Zeit?") == expected_result
    assert "Wie lange habe ich Zeit?" in fake_client[0]["messages"][0]["content"]


def test_expand_query_logs_its_time(fake_client, caplog):
    caplog.set_level("INFO")

    expand_query("Wie lange habe ich Zeit?")

    assert "Timing expansion:" in caplog.text


def test_expand_query_falls_back_when_the_call_fails(monkeypatch, caplog):
    def failing_client():
        raise RuntimeError("OPENAI_API_KEY not found")

    monkeypatch.setattr(expansion, "get_client", failing_client)

    assert expand_query("How long do I have to register?") == QueryExpansion(
        english="How long do I have to register?", keywords=""
    )
    assert "Query expansion failed: OPENAI_API_KEY not found" in caplog.text


@pytest.mark.parametrize(
    "text, expected_result",
    [
        (
            "English: Can I work?\nGerman: Erwerbstätigkeit Studium",
            QueryExpansion("Can I work?", "Erwerbstätigkeit Studium"),
        ),
        (
            "  english:   Can I work?  \n\ngerman: § 16b AufenthG",
            QueryExpansion("Can I work?", "§ 16b AufenthG"),
        ),
        ("German: Erwerbstätigkeit", QueryExpansion("Q?", "Erwerbstätigkeit")),
        ("English: Can I work?", QueryExpansion("Can I work?", "")),
        ("Erwerbstätigkeit Studium", QueryExpansion("Q?", "")),
        ("", QueryExpansion("Q?", "")),
    ],
)
def test_parse_expansion(text, expected_result):
    assert parse_expansion(text, "Q?") == expected_result


def test_expansion_prompt_asks_for_both_lines_and_the_topic():
    prompt = expansion.EXPANSION_PROMPT
    assert "English:" in prompt
    assert "German:" in prompt
    assert "Stay on the topic of the question" in prompt
    assert "The user is an international student in Berlin." in prompt
    assert prompt.count("{question}") == 1
