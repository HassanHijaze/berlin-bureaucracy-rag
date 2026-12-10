import pytest

from berlin_rag.generation.cache import AnswerCache, normalize_question


@pytest.mark.parametrize(
    "question, expected_result",
    [
        ("How long for Anmeldung?", "how long for anmeldung"),
        ("  how   long for  ANMELDUNG ?! ", "how long for anmeldung"),
        ("Wie lange habe ich Zeit.", "wie lange habe ich zeit"),
        ("What is § 17?", "what is § 17"),
    ],
)
def test_normalize_question(question, expected_result):
    assert normalize_question(question) == expected_result


def test_cache_returns_stored_answers():
    cache = AnswerCache(max_size=10)
    cache.put("How long for Anmeldung?", 6, "Two weeks.")

    assert cache.get("how long for anmeldung", 6) == "Two weeks."
    assert cache.get("How long for Anmeldung?", 12) is None
    assert cache.get("How long is a visa?", 6) is None


def test_cache_evicts_the_least_recently_used_answer():
    cache = AnswerCache(max_size=2)
    cache.put("a", 6, "A")
    cache.put("b", 6, "B")
    cache.get("a", 6)
    cache.put("c", 6, "C")

    assert len(cache) == 2
    assert cache.get("b", 6) is None
    assert cache.get("a", 6) == "A"


def test_cache_with_size_zero_stores_nothing():
    cache = AnswerCache(max_size=0)
    cache.put("a", 6, "A")
    assert cache.get("a", 6) is None
