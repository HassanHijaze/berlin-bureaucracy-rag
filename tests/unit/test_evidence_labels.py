"""Every labelled evidence phrase must sit inside one chunk of the live corpus.

Hit@k, MRR@k and Coverage@k count a chunk as evidence when it contains a
labelled phrase. A phrase split across two chunks can never be found, so the
question would count as a miss whatever the retriever does.
"""

import json
from collections import defaultdict

import pytest

from berlin_rag.config import DATA_DIR
from berlin_rag.corpus.loading import build_corpus
from data.eval.experiments.common import load_dev_questions, normalise

LABEL_FILES = {
    "dev": DATA_DIR / "eval" / "evidence_labels.json",
    "heldout": DATA_DIR / "eval" / "evidence_labels_heldout.json",
}
HELDOUT_FILE = DATA_DIR / "eval" / "heldout.json"

# Phrases known to cross a chunk boundary: (question, fact index, file).
KNOWN_SPLITS = {
    # "Gebühren keine" ends chunk 18, "Rechtsgrundlagen …" starts chunk 19. The
    # twin phrase in anmeldung_nebenwohnung.md is in one chunk, so the fact can
    # still be found.
    ("h06", 0, "anmeldung_hauptwohnung.md"),
}


def load_labels(path):
    return json.loads(path.read_text(encoding="utf-8"))["labels"]


LABELS = {name: load_labels(path) for name, path in LABEL_FILES.items()}
CASES = [(name, qid) for name, labels in LABELS.items() for qid in labels]


@pytest.fixture(scope="module")
def corpus():
    documents, chunks = build_corpus()
    chunk_texts = defaultdict(list)
    for chunk in chunks:
        chunk_texts[chunk["source"]].append(normalise(chunk["text"]))
    file_texts = {
        document["name"]: normalise(document["text"]) for document in documents
    }
    return chunk_texts, file_texts


def phrase_problems(entry, qid, chunk_texts, file_texts):
    """The phrases of one question that no single chunk of their file contains."""
    problems = []
    for index, fact in enumerate(entry["facts"]):
        for phrase in fact["phrases"]:
            text = normalise(phrase["text"])
            if any(text in chunk for chunk in chunk_texts[phrase["file"]]):
                continue
            if phrase["file"] not in file_texts:
                reason = "file not in the corpus"
            elif text in file_texts[phrase["file"]]:
                reason = "split across chunks"
            else:
                reason = "not in the file"
            problems.append((qid, index, phrase["file"], reason, phrase["text"]))
    return problems


def test_dev_labels_cover_exactly_the_in_scope_dev_questions():
    in_scope, _ = load_dev_questions()
    assert set(LABELS["dev"]) == {question["id"] for question in in_scope}


def test_heldout_labels_cover_exactly_the_in_scope_heldout_questions():
    questions = json.loads(HELDOUT_FILE.read_text(encoding="utf-8"))["questions"]
    in_scope = {q["id"] for q in questions if q["coverage"] != "none"}
    assert set(LABELS["heldout"]) == in_scope


@pytest.mark.parametrize(
    "label_set, qid",
    [
        pytest.param(
            name,
            qid,
            marks=(
                pytest.mark.xfail(strict=True, reason="phrase split across chunks")
                if any(split[0] == qid for split in KNOWN_SPLITS)
                else ()
            ),
        )
        for name, qid in CASES
    ],
)
def test_every_evidence_phrase_is_inside_one_chunk(corpus, label_set, qid):
    chunk_texts, file_texts = corpus

    problems = phrase_problems(LABELS[label_set][qid], qid, chunk_texts, file_texts)

    assert problems == []


def test_known_splits_are_still_split(corpus):
    chunk_texts, file_texts = corpus
    found = {
        problem[:3]
        for name, qid in CASES
        for problem in phrase_problems(LABELS[name][qid], qid, chunk_texts, file_texts)
        if problem[3] == "split across chunks"
    }
    assert found == KNOWN_SPLITS
