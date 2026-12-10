"""The deployed app's memory: no ML libraries, and well under 512 MB.

Runs scripts/measure_memory.py in a fresh process (startup and one /ask with
RERANKER=pinecone and stubbed OpenAI and Pinecone calls), so modules that
other tests import cannot hide an import made by the app.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Render's instance has 512 MB; the app should stay far below it.
PEAK_LIMIT_MB = 400


def test_pinecone_app_imports_no_ml_library_and_fits_the_instance(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "measure_memory.py"),
            "--qdrant-path",
            str(tmp_path / "qdrant"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    result = json.loads(completed.stdout)
    print(json.dumps(result, indent=2))

    assert result["status"] == 200
    assert result["reranker"] == "pinecone"
    assert result["heavy_modules_after_startup"] == []
    assert result["heavy_modules_after_question"] == []
    assert result["peak_mb"] < PEAK_LIMIT_MB
