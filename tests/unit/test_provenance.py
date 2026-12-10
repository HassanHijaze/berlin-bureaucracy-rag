import re
import subprocess
from types import SimpleNamespace

import pytest

from berlin_rag import guardrails, provenance
from berlin_rag.config import INJECTION_CHECK_MODEL
from berlin_rag.guardrails import InjectionCheck, check_injection


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(provenance, "_served", {})
    provenance.code_version.cache_clear()
    yield
    provenance.code_version.cache_clear()


def test_code_version_gives_the_full_commit_and_a_dirty_flag():
    version = provenance.code_version()

    assert re.fullmatch(r"[0-9a-f]{40}", version["git_commit"])
    assert isinstance(version["git_dirty"], bool)


def test_code_version_is_none_without_git(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(provenance.subprocess, "run", no_git)

    assert provenance.code_version() == {"git_commit": None, "git_dirty": None}


def test_code_version_reports_uncommitted_changes(monkeypatch):
    outputs = {"rev-parse": "a" * 40 + "\n", "status": " M berlin_rag/config.py\n"}

    def fake_git(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout=outputs[command[1]])

    monkeypatch.setattr(provenance.subprocess, "run", fake_git)

    assert provenance.code_version() == {"git_commit": "a" * 40, "git_dirty": True}


def test_served_models_collect_snapshots_by_requested_name():
    provenance.record_served_model("gpt-4.1-mini", "gpt-4.1-mini-2025-04-14")
    provenance.record_served_model("gpt-4.1-mini", "gpt-4.1-mini-2025-04-14")
    provenance.record_served_model("text-embedding-3-large", "text-embedding-3-large")

    assert provenance.served_models() == {
        "gpt-4.1-mini": ["gpt-4.1-mini-2025-04-14"],
        "text-embedding-3-large": ["text-embedding-3-large"],
    }


@pytest.mark.parametrize("served", [None, "", object()])
def test_missing_or_fake_served_names_are_ignored(served):
    provenance.record_served_model("gpt-4.1-mini", served)

    assert provenance.served_models() == {}


def test_run_info_combines_code_version_and_served_models():
    provenance.record_served_model("m", "m-2026-01-01")

    info = provenance.run_info()

    assert set(info) == {"git_commit", "git_dirty", "served_models", "token_usage"}
    assert info["served_models"] == {"m": ["m-2026-01-01"]}


def test_an_api_call_records_the_model_the_response_names(monkeypatch):
    def parse(**kwargs):
        message = SimpleNamespace(parsed=InjectionCheck(injection=False), refusal=None)
        return SimpleNamespace(
            model="gpt-4.1-mini-2025-04-14", choices=[SimpleNamespace(message=message)]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(parse=parse))
    )
    monkeypatch.setattr(guardrails, "get_client", lambda: client)

    check_injection("When do I register?")

    assert provenance.served_models() == {
        INJECTION_CHECK_MODEL: ["gpt-4.1-mini-2025-04-14"]
    }
