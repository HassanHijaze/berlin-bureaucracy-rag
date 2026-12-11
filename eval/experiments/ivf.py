"""Stage 3b: approximate dense search with faiss IndexIVFFlat.

faiss is only needed for this stage: ``pip install faiss-cpu``.
"""

import time
from collections.abc import Callable

import numpy as np


def _faiss():  # noqa: ANN202
    """Import faiss with a clear message if it is missing."""
    try:
        import faiss
    except ImportError as error:
        raise SystemExit(
            "Stage 3b needs faiss: pip install faiss-cpu (not part of the app)."
        ) from error
    return faiss


def _normalised(vectors: np.ndarray) -> np.ndarray:
    """Float32 rows scaled to unit length, so inner product = cosine."""
    array = np.asarray(vectors, dtype=np.float32)
    return array / (np.linalg.norm(array, axis=1, keepdims=True) + 1e-12)


def ivf_search(
    vectors: np.ndarray, nlist: int, nprobe: int
) -> Callable[[np.ndarray], tuple[np.ndarray, float]]:
    """A dense search function backed by an IVF index.

    Chunks in clusters that are not probed get the lowest found score, so
    they rank last in fusion, as if the dense search never saw them.

    Args:
        vectors: Chunk embeddings.
        nlist: Number of clusters.
        nprobe: Clusters searched per query.

    Returns:
        Query vector -> (score per chunk, seconds of the IVF search).
    """
    faiss = _faiss()
    data = _normalised(vectors)
    quantizer = faiss.IndexFlatIP(data.shape[1])
    index = faiss.IndexIVFFlat(
        quantizer, data.shape[1], nlist, faiss.METRIC_INNER_PRODUCT
    )
    index.train(data)
    index.add(data)
    index.nprobe = nprobe

    def search(query: np.ndarray) -> tuple[np.ndarray, float]:
        start = time.perf_counter()
        found, ids = index.search(_normalised(query[None, :]), len(data))
        seconds = time.perf_counter() - start
        valid = ids[0] >= 0
        scores = np.full(
            len(data), float(found[0][valid].min()) - 1.0 if valid.any() else -1.0
        )
        scores[ids[0][valid]] = found[0][valid]
        return scores, seconds

    return search


def agreement(
    vectors: np.ndarray,
    queries: list[np.ndarray],
    search: Callable[[np.ndarray], tuple[np.ndarray, float]],
) -> dict[str, float]:
    """How much of exact dense search's top 80 and top 6 IVF finds.

    Args:
        vectors: Chunk embeddings.
        queries: Query embeddings.
        search: The IVF search function.

    Returns:
        ``agreement_top80`` and ``agreement_top6``: average overlap share.
    """
    data = _normalised(vectors)
    shares: dict[int, list[float]] = {80: [], 6: []}
    for query in queries:
        exact = data @ _normalised(query[None, :])[0]
        approximate, _ = search(query)
        for k in shares:
            top_exact = set(np.argsort(-exact)[:k])
            top_ivf = set(np.argsort(-approximate)[:k])
            shares[k].append(len(top_exact & top_ivf) / k)
    return {f"agreement_top{k}": round(float(np.mean(v)), 4) for k, v in shares.items()}
