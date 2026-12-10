"""Memory of the app with the deployment reranker: startup and one question.

Runs the real app startup (corpus, cached vectors, Qdrant, BM25) and one
POST /ask in this process, with RERANKER=pinecone and every OpenAI and
Pinecone call replaced by the load test's stubs, so nothing is paid. Prints
the resident memory (RSS) after the imports, after startup and after the
question, the peak, and which heavy ML libraries got imported.

By default Qdrant is built in a new temporary folder, as in a fresh Docker
container (data/qdrant/ is not in the image, so the collection is built from
the cached vectors on every start). Measure on Linux for numbers close to
Render; RSS on Windows and macOS is counted differently.

Usage (from the project root; needs psutil from requirements-dev.txt):
    python scripts/measure_memory.py
    python scripts/measure_memory.py --reranker local   # the local model (2.3 GB)
"""

import argparse
import json
import platform
import sys
import tempfile
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HEAVY_MODULES = ("torch", "transformers", "sentence_transformers")
QUESTION = "How long do I have to register my address after moving to Berlin?"
MB = 2**20
KB_PER_MB = 1024
HTTP_OK = 200


def rss_mb() -> float:
    """The current resident memory of this process, in MB."""
    return round(psutil.Process().memory_info().rss / MB, 1)


def peak_mb() -> float:
    """The highest resident memory of this process so far, in MB."""
    if sys.platform == "win32":
        return round(psutil.Process().memory_info().peak_wset / MB, 1)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    return round(peak / MB if sys.platform == "darwin" else peak / KB_PER_MB, 1)


def heavy_modules() -> list[str]:
    """The heavy ML libraries imported so far."""
    return [name for name in HEAVY_MODULES if name in sys.modules]


def measure(reranker: str, qdrant_path: Path) -> dict:
    """Start the app with stubs, ask one question and record the memory.

    Args:
        reranker: "stub" (Pinecone-hosted, stubbed) or "local".
        qdrant_path: Folder for the Qdrant collection.

    Returns:
        RSS per stage, the peak, the heavy modules after startup and after the
        question, the answer's status code and reranker.
    """
    from fastapi.testclient import TestClient

    import berlin_rag.retrieval.vector_store as vector_store
    from berlin_rag.api.main import create_app
    from scripts.load_test import DELAYS, install_stubs

    after_imports = rss_mb()
    install_stubs(reranker, dict.fromkeys(DELAYS, 0.0))
    vector_store.QDRANT_PATH = qdrant_path
    with TestClient(create_app()) as client:
        after_startup = rss_mb()
        modules_after_startup = heavy_modules()
        response = client.post("/ask", json={"question": QUESTION})
        after_question = rss_mb()
    return {
        "platform": f"{platform.system()} {platform.machine()}",
        "reranker": response.json().get("reranker"),
        "status": response.status_code,
        "rss_mb": {
            "after_imports": after_imports,
            "after_startup": after_startup,
            "after_one_question": after_question,
        },
        "peak_mb": peak_mb(),
        "heavy_modules_after_startup": modules_after_startup,
        "heavy_modules_after_question": heavy_modules(),
    }


def main(argv: list[str]) -> None:
    """Measure and print the result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reranker", choices=["stub", "local"], default="stub")
    parser.add_argument("--qdrant-path", type=Path)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        result = measure(args.reranker, args.qdrant_path or Path(folder))
    print(json.dumps(result, indent=2))
    if result["status"] != HTTP_OK:
        raise SystemExit(f"/ask returned {result['status']}")


if __name__ == "__main__":
    main(sys.argv[1:])
