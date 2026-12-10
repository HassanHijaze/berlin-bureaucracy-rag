import pytest

from berlin_rag.generation import answer
from berlin_rag.retrieval import vector_store


@pytest.fixture(scope="session", autouse=True)
def qdrant_in_memory():
    """Tests never open the local Qdrant folder (data/qdrant/).

    Session-scoped, so it is in place before module-scoped fixtures that
    build the app (tests/unit/test_routes.py).
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vector_store, "QDRANT_PATH", vector_store.MEMORY)
        yield


@pytest.fixture(autouse=True)
def no_injection_check_calls(monkeypatch):
    """Unit tests never call the LLM injection check (a paid API call).

    It counts as "not an injection"; tests of the check patch it themselves.
    """
    monkeypatch.setattr(answer, "check_injection", lambda question: False)
