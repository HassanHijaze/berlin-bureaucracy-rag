import pytest
from pydantic import ValidationError

from berlin_rag.config import Settings


def test_settings_reads_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    settings = Settings(_env_file=None)
    assert settings.openai_api_key.get_secret_value() == "sk-test"


def test_settings_hide_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    settings = Settings(_env_file=None)
    assert "sk-test" not in repr(settings)


def test_settings_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.openai_api_key is None


def test_settings_reranker_is_local_by_default(monkeypatch):
    monkeypatch.delenv("RERANKER", raising=False)
    assert Settings(_env_file=None).reranker == "local"


def test_settings_read_the_pinecone_reranker_and_hide_its_key(monkeypatch):
    monkeypatch.setenv("RERANKER", "pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pc-secret")
    settings = Settings(_env_file=None)

    assert settings.reranker == "pinecone"
    assert settings.pinecone_api_key.get_secret_value() == "pc-secret"
    assert "pc-secret" not in repr(settings)


def test_settings_reject_an_unknown_reranker(monkeypatch):
    monkeypatch.setenv("RERANKER", "pinecon")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
