"""Paths, the grid file, dev questions, evidence labels and text helpers."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from berlin_rag.config import DATA_DIR, PROJECT_ROOT
from berlin_rag.guardrails import detect_injection

EXPERIMENTS_DIR = Path(__file__).resolve().parent
GRID_FILE = EXPERIMENTS_DIR / "grid.json"
EVAL_DIR = DATA_DIR / "eval"
LABELS_FILE = EVAL_DIR / "evidence_labels.json"
DEV_FILES = ("100.json", "golden_extra.json", "golden_bias.json")

RESULTS_DIR = PROJECT_ROOT / "eval_results" / "experiments"
CACHE_DIR = RESULTS_DIR / "cache"
INDEX_DIR = RESULTS_DIR / "indexes"


def load_grid(path: Path = GRID_FILE) -> dict[str, Any]:
    """Read the editable grid file.

    Args:
        path: The grid JSON file.

    Returns:
        The grid settings, prices and time assumptions.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def load_dev_questions(eval_dir: Path = EVAL_DIR) -> tuple[list[dict], list[dict]]:
    """Load the dev questions; the held-out set is never read.

    Dev = 100.json + golden_extra.json + golden_bias.json. Questions the
    injection guardrail blocks are dropped. Coverage "none" questions are
    returned apart: they are only used for the off-topic score distribution.

    Args:
        eval_dir: Folder with the eval JSON files.

    Returns:
        The in-scope questions and the out-of-scope questions, each a dict
        with ``id`` and ``question``.
    """
    in_scope, out_of_scope = [], []
    for file in DEV_FILES:
        assert "heldout" not in file
        data = json.loads((eval_dir / file).read_text(encoding="utf-8"))
        for case in data["questions"]:
            if detect_injection(case["question"]):
                continue
            item = {"id": case["id"], "question": case["question"]}
            if case["coverage"] == "none":
                out_of_scope.append(item)
            else:
                in_scope.append(item)
    return in_scope, out_of_scope


def load_labels(path: Path = LABELS_FILE) -> dict[str, list[list[str]]]:
    """Read the evidence labels as alternative phrases per required fact.

    Args:
        path: The evidence-labels JSON file.

    Returns:
        Question id -> list of facts, each a list of alternative phrases
        (any one of them in a chunk satisfies the fact).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        qid: [[phrase["text"] for phrase in fact["phrases"]] for fact in entry["facts"]]
        for qid, entry in data["labels"].items()
    }


def normalise(text: str) -> str:
    """Lower-case text, drop soft hyphens and collapse whitespace.

    Args:
        text: Any text.

    Returns:
        The normalised text used for evidence matching.
    """
    text = text.replace("­", "").replace(" ", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def text_hash(text: str) -> str:
    """Stable short hash of a text, used as a cache key.

    Args:
        text: Any text.

    Returns:
        The first 20 hex characters of its SHA-256.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def run_id(settings: dict[str, Any]) -> str:
    """Stable id of a run from its settings, used by --resume.

    Args:
        settings: The run's settings (JSON-serialisable).

    Returns:
        A short hash of the sorted settings.
    """
    return text_hash(json.dumps(settings, sort_keys=True))
