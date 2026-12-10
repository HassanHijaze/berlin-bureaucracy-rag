import copy
import hashlib
import json

import pytest

from berlin_rag.corpus.descriptions import (
    add_search_text,
    chunk_key,
    load_descriptions,
    search_text,
)


@pytest.fixture
def chunks():
    return [
        {
            "text": "[bmg_de_54.txt]\n§ 54 Bußgeldvorschriften",
            "source": "bmg_de_54.txt",
            "index": 0,
        },
        {"text": "[lea_termine.md]\nTermine", "source": "lea_termine.md", "index": 0},
    ]


def test_chunk_key(chunks):
    digest = hashlib.sha256(chunks[0]["text"].encode("utf-8")).hexdigest()[:16]
    assert chunk_key(chunks[0]) == f"bmg_de_54.txt#0#{digest}"


def test_chunk_key_changes_with_the_text(chunks):
    changed = dict(chunks[0], text=chunks[0]["text"] + " (geändert)")
    assert chunk_key(changed) != chunk_key(chunks[0])


def test_load_descriptions(tmp_path):
    path = tmp_path / "descriptions.json"
    path.write_text(
        json.dumps(
            {"meta": {}, "descriptions": {"a.md#0#x": {"description": "Fines."}}}
        ),
        encoding="utf-8",
    )
    assert load_descriptions(path) == {"a.md#0#x": "Fines."}


def test_load_descriptions_without_a_file(tmp_path):
    assert load_descriptions(tmp_path / "missing.json") == {}


def test_add_search_text(chunks):
    descriptions = {chunk_key(chunks[0]): "BMG § 54 – fines."}

    result = add_search_text(chunks, descriptions)

    assert result[0]["search_text"] == f"BMG § 54 – fines.\n{chunks[0]['text']}"
    assert result[0]["text"] == chunks[0]["text"]
    assert "search_text" not in result[1]


def test_add_search_text_does_not_change_the_input(chunks):
    original = copy.deepcopy(chunks)
    add_search_text(chunks, {chunk_key(chunks[0]): "Fines."})
    assert chunks == original


@pytest.mark.parametrize(
    "chunk, expected_result",
    [
        ({"text": "Text", "search_text": "Description\nText"}, "Description\nText"),
        ({"text": "Text"}, "Text"),
    ],
)
def test_search_text(chunk, expected_result):
    assert search_text(chunk) == expected_result
