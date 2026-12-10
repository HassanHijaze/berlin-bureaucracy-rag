import hashlib
import json

import numpy as np
import pytest

from berlin_rag import indexing
from berlin_rag.config import EMBED_MODEL, EMBED_PRICES
from berlin_rag.corpus.loading import build_corpus
from berlin_rag.retrieval.embeddings import corpus_fingerprint, vector_cache_path
from berlin_rag.retrieval.vector_store import MEMORY

CORPUS_FILES = 68
CORPUS_CHUNKS = 663


@pytest.fixture
def corpus_dir(tmp_path):
    statutes = tmp_path / "corpus" / "bmg_sections"
    statutes.mkdir(parents=True)
    statutes.joinpath("bmg_de_17.txt").write_text("§ 17\n(1) Short.", encoding="utf-8")
    statutes.parent.joinpath("lea.md").write_text("Intro", encoding="utf-8")
    return statutes.parent


@pytest.fixture
def no_api_calls(monkeypatch):
    def refuse(texts):
        raise AssertionError("embedding API called")

    monkeypatch.setattr(indexing, "embed_batch", refuse)


def test_file_sha256(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"abc")
    assert indexing.file_sha256(path) == hashlib.sha256(b"abc").hexdigest()


def test_reembed_cost_uses_the_model_price():
    chunks = [{"text": "x" * 4000, "source": "a.md", "index": 0}]
    expected_result = 1000 / 1_000_000 * EMBED_PRICES[EMBED_MODEL]
    assert indexing.reembed_cost(chunks) == pytest.approx(expected_result)


def test_manifest_lists_files_hashes_chunks_model_and_commit(corpus_dir, tmp_path):
    chunks = [
        {"text": "[bmg_de_17.txt]\nA", "source": "bmg_de_17.txt", "index": 0},
        {"text": "[bmg_de_17.txt]\nB", "source": "bmg_de_17.txt", "index": 1},
    ]
    descriptions = tmp_path / "descriptions.json"
    descriptions.write_text("{}", encoding="utf-8")

    manifest = indexing.build_manifest(
        chunks, np.ones((2, 5)), "chunks_x_uuid5", corpus_dir, descriptions
    )

    assert manifest["files"] == [
        {
            "path": "bmg_sections/bmg_de_17.txt",
            "sha256": hashlib.sha256(
                corpus_dir.joinpath("bmg_sections/bmg_de_17.txt").read_bytes()
            ).hexdigest(),
            "chunks": 2,
        },
        {
            "path": "lea.md",
            "sha256": hashlib.sha256(b"Intro").hexdigest(),
            "chunks": 0,
        },
    ]
    assert manifest["chunk_count"] == 2
    assert manifest["dimensions"] == 5
    assert manifest["embedding_model"] == EMBED_MODEL
    assert manifest["vector_fingerprint"] == corpus_fingerprint(chunks)
    assert manifest["vector_file"] == f"vectors_{corpus_fingerprint(chunks)}.npy"
    assert manifest["qdrant_collection"] == "chunks_x_uuid5"
    assert manifest["descriptions_file"] == {
        "path": "descriptions.json",
        "sha256": hashlib.sha256(b"{}").hexdigest(),
    }
    assert {"git_commit", "git_dirty", "built"} <= manifest.keys()


def test_rebuild_from_cached_vectors_writes_the_manifest(tmp_path, no_api_calls):
    path = tmp_path / "manifest.json"

    manifest = indexing.rebuild_index(location=MEMORY, manifest_path=path)

    assert json.loads(path.read_text(encoding="utf-8")) == manifest
    assert len(manifest["files"]) == CORPUS_FILES
    assert manifest["chunk_count"] == CORPUS_CHUNKS
    assert sum(file["chunks"] for file in manifest["files"]) == CORPUS_CHUNKS
    assert manifest["qdrant_collection"].endswith("_uuid5")


def test_rebuild_without_cached_vectors_fails(tmp_path, no_api_calls):
    with pytest.raises(FileNotFoundError, match="--reembed --yes"):
        indexing.rebuild_index(
            cache_dir=tmp_path,
            location=MEMORY,
            manifest_path=tmp_path / "manifest.json",
        )


def test_cached_vectors_with_the_wrong_count_fail(tmp_path):
    chunks = [{"text": "[a.md]\nA", "source": "a.md", "index": 0}]
    np.save(vector_cache_path(chunks, tmp_path), np.ones((2, 3)))

    with pytest.raises(ValueError, match="2 vectors for 1 chunks"):
        indexing.load_cached_vectors(chunks, tmp_path)


def test_reembed_saves_new_vectors(tmp_path, monkeypatch):
    calls = []

    def fake_embed(texts):
        calls.append(len(texts))
        return np.ones((len(texts), 4))

    monkeypatch.setattr(indexing, "embed_batch", fake_embed)

    manifest = indexing.rebuild_index(
        reembed=True,
        cache_dir=tmp_path,
        location=MEMORY,
        manifest_path=tmp_path / "manifest.json",
    )

    _, chunks = build_corpus()
    assert calls == [CORPUS_CHUNKS]
    assert np.load(vector_cache_path(chunks, tmp_path)).shape == (CORPUS_CHUNKS, 4)
    assert manifest["dimensions"] == 4
