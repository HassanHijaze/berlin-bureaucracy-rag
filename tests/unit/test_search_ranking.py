import numpy as np
import pytest

from berlin_rag.config import RETRIEVAL_SETUP
from berlin_rag.corpus.loading import build_corpus
from berlin_rag.retrieval import hybrid
from berlin_rag.retrieval.embeddings import cached_vectors
from berlin_rag.retrieval.expansion import QueryExpansion
from berlin_rag.retrieval.vector_store import MEMORY, QdrantStore


@pytest.fixture(scope="module", params=["numpy", "qdrant"])
def retriever(request):
    """The same golden rankings with either vector store."""
    _, chunks = build_corpus()
    vectors = cached_vectors(chunks)
    store = None
    if request.param == "qdrant":
        store = QdrantStore(chunks, vectors, MEMORY)
    return hybrid.Retriever(chunks, vectors, store=store)


CASES = [
    (
        "How long do I have to register my address?",
        "Anmeldung Wohnung Frist zwei Wochen § 17 BMG",
        ("bmg_en_17.txt", 0),
    ),
    (
        "Can I work as a student in Germany?",
        "Erwerbstätigkeit Studium 140 Tage § 16b AufenthG",
        ("aufenthg_en_16b.txt", 0),
    ),
    (
        "Do I need health insurance as a student?",
        "Krankenversicherung Studierende Versicherungspflicht § 5 SGB V",
        ("tk_studenten_ausland.md", 0),
    ),
]
# Expected top 12 per retrieval setup (chunks and vectors differ per setup).
EXPECTED = {
    "v1": (
        [
            ("bmg_en_17.txt", 0, 0.8154),
            ("bmg_de_17.txt", 0, 0.7699),
            ("bmg_en_27.txt", 3, 0.7083),
            ("bmg_en_54.txt", 1, 0.6865),
            ("bmg_en_17.txt", 1, 0.6708),
            ("bmg_en_21.txt", 2, 0.6231),
            ("bmg_en_23.txt", 8, 0.6163),
            ("bmg_en_19.txt", 6, 0.6161),
            ("bmg_en_19.txt", 3, 0.6113),
            ("bmg_de_17.txt", 1, 0.6047),
            ("bmg_en_23.txt", 9, 0.6031),
            ("bmg_de_27.txt", 2, 0.5994),
        ],
        [
            ("aufenthg_en_16b.txt", 0, 0.7386),
            ("aufenthg_en_16b.txt", 2, 0.6806),
            ("lea_aufenthaltserlaubnis_studium.md", 0, 0.6667),
            ("aufenthg_de_16b.txt", 0, 0.6619),
            ("aufenthg_en_16f.txt", 2, 0.6506),
            ("aufenthg_de_16b.txt", 10, 0.6477),
            ("vab_a16b.txt", 23, 0.6106),
            ("aufenthg_en_20.txt", 0, 0.6099),
            ("vab_a16b.txt", 66, 0.6082),
            ("lea_aufenthaltserlaubnis_studium.md", 8, 0.6053),
            ("aufenthg_de_16f.txt", 0, 0.5879),
            ("aufenthg_en_20.txt", 1, 0.5871),
        ],
        [
            ("tk_studenten_ausland.md", 0, 0.8982),
            ("lea_krankenversicherung.md", 0, 0.6354),
            ("tk_studenten_ausland.md", 3, 0.6237),
            ("lea_krankenversicherung.md", 1, 0.5968),
            ("sgb_de_199a.txt", 1, 0.5153),
            ("sgb_de_199a.txt", 0, 0.5066),
            ("sgb_de_5.txt", 5, 0.4720),
            ("sgb_de_5.txt", 13, 0.4657),
            ("gkv_versicherte.md", 21, 0.4646),
            ("gkv_versicherte.md", 12, 0.4645),
            ("sgb_de_9.txt", 0, 0.4415),
            ("sgb_de_6.txt", 2, 0.4341),
        ],
    ),
    "v2": (
        [
            ("bmg_en_17.txt", 0, 0.8125),
            ("bmg_de_17.txt", 0, 0.7604),
            ("bmg_en_27.txt", 2, 0.7150),
            ("bmg_en_21.txt", 1, 0.6228),
            ("bmg_en_23.txt", 5, 0.6077),
            ("bmg_en_17.txt", 1, 0.5961),
            ("bmg_de_27.txt", 2, 0.5829),
            ("bmg_en_19.txt", 2, 0.5815),
            ("bmg_de_17.txt", 1, 0.5778),
            ("bmg_en_19.txt", 4, 0.5728),
            ("bmg_en_29.txt", 3, 0.5545),
            ("bmg_en_23.txt", 0, 0.5468),
        ],
        [
            ("aufenthg_en_16b.txt", 8, 0.7474),
            ("aufenthg_en_16b.txt", 0, 0.7358),
            ("aufenthg_de_16b.txt", 0, 0.7184),
            ("lea_aufenthaltserlaubnis_studium.md", 0, 0.6718),
            ("aufenthg_de_16b.txt", 7, 0.6510),
            ("vab_a16b.txt", 75, 0.6259),
            ("lea_aufenthaltserlaubnis_studium.md", 7, 0.6211),
            ("vab_a16b.txt", 71, 0.6088),
            ("aufenthg_en_16f.txt", 1, 0.5982),
            ("vab_a16f.txt", 15, 0.5955),
            ("aufenthg_en_16f.txt", 2, 0.5828),
            ("aufenthg_de_16f.txt", 0, 0.5705),
        ],
        [
            ("tk_studenten_ausland.md", 0, 0.9239),
            ("lea_krankenversicherung.md", 0, 0.6872),
            ("tk_studenten_ausland.md", 3, 0.6231),
            ("lea_krankenversicherung.md", 4, 0.6047),
            ("sgb_de_199a.txt", 1, 0.5238),
            ("sgb_de_199a.txt", 6, 0.5050),
            ("gkv_versicherte.md", 17, 0.4921),
            ("sgb_de_5.txt", 4, 0.4608),
            ("gkv_versicherte.md", 3, 0.4339),
            ("sgb_de_9.txt", 0, 0.4246),
            ("sgb_de_5.txt", 10, 0.4140),
            ("sgb_de_6.txt", 8, 0.4021),
        ],
    ),
}


@pytest.mark.parametrize(
    "question, expansion, query_chunk, expected_result",
    [
        (*case, expected)
        for case, expected in zip(CASES, EXPECTED[RETRIEVAL_SETUP], strict=True)
    ],
)
def test_search_ranking(
    retriever, monkeypatch, question, expansion, query_chunk, expected_result
):
    chunk_positions = {
        (chunk["source"], chunk["index"]): position
        for position, chunk in enumerate(retriever.chunks)
    }
    query_vector = retriever.vectors[chunk_positions[query_chunk]]
    monkeypatch.setattr(hybrid, "embed_query", lambda text: query_vector)
    monkeypatch.setattr(
        hybrid, "expand_query", lambda text: QueryExpansion(text, expansion)
    )

    hits = retriever.search(question, k=12)
    ranking = [(chunk["source"], chunk["index"]) for chunk, *_ in hits]
    scores = [final_score for _, final_score, _, _ in hits]

    assert ranking == [(source, index) for source, index, _ in expected_result]
    np.testing.assert_allclose(
        scores, [score for _, _, score in expected_result], atol=1e-4
    )
