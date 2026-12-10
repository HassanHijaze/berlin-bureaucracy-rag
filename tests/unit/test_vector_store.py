import logging
import uuid

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from berlin_rag.corpus.descriptions import chunk_key
from berlin_rag.corpus.loading import build_corpus
from berlin_rag.retrieval import vector_store
from berlin_rag.retrieval.embeddings import cached_vectors, corpus_fingerprint
from berlin_rag.retrieval.hybrid import cosine_similarities
from berlin_rag.retrieval.vector_store import (
    MEMORY,
    POINT_ID_NAMESPACE,
    QdrantStore,
    build_vector_store,
    chunk_payload,
    point_id,
)

TOP = 6
TOLERANCE = 1e-6


def test_payload_has_id_file_language_section_text_and_description():
    chunk = {
        "text": "[bmg_en_17.txt]\n[§ 17 BMG Registration]\n(1) Register.",
        "source": "bmg_en_17.txt",
        "index": 0,
    }
    described = {**chunk, "search_text": "BMG § 17 – Registration.\n" + chunk["text"]}

    payload = chunk_payload(described)

    assert payload == {
        "chunk_id": chunk_key(chunk),
        "file": "bmg_en_17.txt",
        "language": "en",
        "section": "§ 17 BMG Registration",
        "text": chunk["text"],
        "description": "BMG § 17 – Registration.",
    }
    assert chunk_payload({**chunk, "source": "vab_a16b.txt"})["language"] == "de"
    assert chunk_payload(chunk)["description"] == ""


def test_qdrant_scores_every_chunk_in_chunk_order():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(30, 8))
    chunks = [
        {"text": f"[a.md]\n[A]\nchunk {i}", "source": "a.md", "index": i}
        for i in range(30)
    ]
    store = QdrantStore(chunks, vectors, MEMORY)
    query = rng.normal(size=8)

    scores = store.scores(query)

    assert scores.shape == (30,)
    np.testing.assert_allclose(
        scores, cosine_similarities(vectors, query), atol=TOLERANCE
    )


def test_local_folder_collection_is_reused_after_reopening(tmp_path, caplog):
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(12, 8))
    chunks = [
        {"text": f"[a.md]\n[A]\nchunk {i}", "source": "a.md", "index": i}
        for i in range(12)
    ]
    query = rng.normal(size=8)

    with caplog.at_level(logging.INFO, logger=vector_store.__name__):
        first = QdrantStore(chunks, vectors, tmp_path)
        first_scores = first.scores(query)
        first._client.close()
        built = [r.getMessage() for r in caplog.records]
        caplog.clear()

        second = QdrantStore(chunks, vectors, tmp_path)
        reopened = [r.getMessage() for r in caplog.records]
        second_scores = second.scores(query)
        second._client.close()

    assert any(message.startswith("Built Qdrant collection") for message in built)
    assert any(message.startswith("Using Qdrant collection") for message in reopened)
    assert not any(message.startswith("Built") for message in reopened)
    np.testing.assert_allclose(second_scores, first_scores, atol=TOLERANCE, rtol=0)


def fake_chunks(count):
    return [
        {"text": f"[a.md]\n[A]\nchunk {i}", "source": "a.md", "index": i}
        for i in range(count)
    ]


def test_point_id_is_a_uuid5_of_the_chunk_id():
    chunk = fake_chunks(1)[0]

    point = uuid.UUID(point_id(chunk))

    assert point.version == 5
    assert point == uuid.uuid5(POINT_ID_NAMESPACE, chunk_key(chunk))
    assert point_id(dict(chunk)) == point_id(chunk)
    assert point_id({**chunk, "text": chunk["text"] + "!"}) != point_id(chunk)


def test_point_ids_do_not_depend_on_position():
    chunks = fake_chunks(10)
    reordered = chunks[::-1]

    assert [point_id(c) for c in reordered] == [point_id(c) for c in chunks][::-1]
    assert len({point_id(c) for c in chunks}) == len(chunks)


def test_scores_follow_chunk_order_for_any_order():
    rng = np.random.default_rng(2)
    chunks = fake_chunks(10)
    vectors = rng.normal(size=(10, 8))
    query = rng.normal(size=8)
    order = rng.permutation(10)

    scores = QdrantStore(chunks, vectors, MEMORY).scores(query)
    reordered_scores = QdrantStore(
        [chunks[i] for i in order], vectors[order], MEMORY
    ).scores(query)

    np.testing.assert_allclose(reordered_scores, scores[order], atol=TOLERANCE)


def test_points_are_stored_under_their_uuid5_ids():
    chunks = fake_chunks(3)
    store = QdrantStore(chunks, np.eye(3), MEMORY)

    points, _ = store._client.scroll(store.collection, limit=10)

    assert store.collection.endswith("_uuid5")
    assert {str(point.id) for point in points} == {point_id(c) for c in chunks}
    assert {point.payload["chunk_id"] for point in points} == {
        chunk_key(c) for c in chunks
    }


def test_duplicate_chunks_are_rejected():
    chunk = fake_chunks(1)[0]
    with pytest.raises(ValueError, match="same point ID"):
        QdrantStore([chunk, chunk], np.eye(2), MEMORY)


def test_old_position_id_collection_is_not_reused(tmp_path, caplog):
    chunks = fake_chunks(4)
    vectors = np.eye(4)
    old_name = f"chunks_{corpus_fingerprint(chunks)}"
    client = QdrantClient(path=str(tmp_path))
    client.create_collection(
        old_name,
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )
    client.upload_points(
        old_name,
        [models.PointStruct(id=i, vector=v.tolist()) for i, v in enumerate(vectors)],
    )
    client.close()

    with caplog.at_level(logging.INFO, logger=vector_store.__name__):
        store = QdrantStore(chunks, vectors, tmp_path)
    store._client.close()

    assert store.collection != old_name
    assert any(r.getMessage().startswith("Built") for r in caplog.records)


def test_rebuild_deletes_old_collections_and_builds_again(tmp_path, caplog):
    chunks = fake_chunks(4)
    vectors = np.eye(4)
    QdrantStore(fake_chunks(3), np.eye(3), tmp_path)._client.close()
    QdrantStore(chunks, vectors, tmp_path)._client.close()

    with caplog.at_level(logging.INFO, logger=vector_store.__name__):
        store = QdrantStore(chunks, vectors, tmp_path, rebuild=True)
    names = [c.name for c in store._client.get_collections().collections]
    count = store._client.count(store.collection, exact=True).count
    store._client.close()

    messages = [r.getMessage() for r in caplog.records]
    assert names == [store.collection]
    assert count == 4
    assert sum(m.startswith("Deleted Qdrant collection") for m in messages) == 2
    assert any(m.startswith("Built Qdrant collection") for m in messages)


def test_vector_store_setting_picks_qdrant_or_numpy(monkeypatch):
    chunks = [{"text": "[a.md]\n[A]\nx", "source": "a.md", "index": 0}]
    vectors = np.ones((1, 4))

    monkeypatch.setattr(vector_store, "VECTOR_STORE", "numpy")
    assert build_vector_store(chunks, vectors) is None
    monkeypatch.setattr(vector_store, "VECTOR_STORE", "qdrant")
    assert isinstance(build_vector_store(chunks, vectors), QdrantStore)
    monkeypatch.setattr(vector_store, "VECTOR_STORE", "faiss")
    with pytest.raises(ValueError, match="faiss"):
        build_vector_store(chunks, vectors)


@pytest.fixture(scope="module")
def corpus():
    _, chunks = build_corpus()
    vectors = cached_vectors(chunks)
    return chunks, vectors, QdrantStore(chunks, vectors, MEMORY)


@pytest.mark.parametrize(
    "query_chunks",
    [
        [("bmg_en_17.txt", 0)],
        [("aufenthg_en_16b.txt", 0)],
        [("tk_studenten_ausland.md", 0)],
        # A query between two topics, so no chunk matches it exactly.
        [("bmg_en_17.txt", 0), ("tk_studenten_ausland.md", 0)],
    ],
)
def test_numpy_and_qdrant_give_the_same_ids_and_scores(corpus, query_chunks):
    chunks, vectors, store = corpus
    position = {(c["source"], c["index"]): i for i, c in enumerate(chunks)}
    query = np.mean([vectors[position[key]] for key in query_chunks], axis=0)

    numpy_scores = cosine_similarities(vectors, query)
    qdrant_scores = store.scores(query)

    numpy_top = np.argsort(numpy_scores)[::-1][:TOP]
    qdrant_top = np.argsort(qdrant_scores)[::-1][:TOP]
    assert [chunk_key(chunks[i]) for i in qdrant_top] == [
        chunk_key(chunks[i]) for i in numpy_top
    ]
    np.testing.assert_allclose(qdrant_scores, numpy_scores, atol=TOLERANCE, rtol=0)


def test_points_are_uploaded_in_batches(monkeypatch):
    # Qdrant's local mode lists every point of one call at once, so the
    # store must make one call per batch to keep the startup peak small.
    _, chunks = build_corpus()
    vectors = cached_vectors(chunks).astype(np.float32)
    sizes = []
    real_upload = QdrantClient.upload_points

    def counting_upload(self, collection_name, points, **kwargs):
        points = list(points)
        sizes.append(len(points))
        return real_upload(self, collection_name, points, **kwargs)

    monkeypatch.setattr(QdrantClient, "upload_points", counting_upload)
    store = QdrantStore(chunks, vectors, MEMORY)

    assert sum(sizes) == len(chunks)
    assert max(sizes) <= vector_store.UPLOAD_BATCH_SIZE
    assert len(sizes) > 1
    query = vectors[0]
    assert np.allclose(
        store.scores(query), cosine_similarities(vectors, query), atol=TOLERANCE
    )


def test_float32_and_float64_vectors_give_identical_qdrant_scores():
    _, chunks = build_corpus()
    vectors = cached_vectors(chunks)
    full = QdrantStore(chunks, vectors, MEMORY)
    half = QdrantStore(chunks, vectors.astype(np.float32), MEMORY)

    for row in (0, 100, 400, len(chunks) - 1):
        assert np.array_equal(full.scores(vectors[row]), half.scores(vectors[row]))
