import pytest

from berlin_rag.evaluation import (
    check_retrieval,
    evaluate_question,
    format_recall,
    format_result,
    format_summary,
    parse_question,
    run_recall,
    run_review,
    sample_questions,
    select_questions,
)
from berlin_rag.generation.answer import GeneratedAnswer
from berlin_rag.generation.prompts import is_refusal


class FakeAnswerGenerator:
    def __init__(self, answer):
        self.answer = answer

    def generate(self, question):
        hits = [({"source": "bmg_en_17.txt", "index": 0}, 0.9, 0.8, 0.7)]
        return GeneratedAnswer(self.answer, hits, is_refusal(self.answer), [])


class FakeRetriever:
    def __init__(self, sources):
        self.sources = sources
        self.calls = []

    def search(self, question, k):
        self.calls.append((question, k))
        return [({"source": source}, 0.5, 0.5, 0.5) for source in self.sources]


@pytest.fixture
def entry():
    return {
        "id": "R1",
        "text": "How long do I have to register?",
        "sources": ["bmg_en_17.txt"],
        "coverage": "full",
        "expected": "Two weeks.",
    }


@pytest.mark.parametrize(
    "question, expected_result",
    [
        (
            {"id": "A", "question": "Q?", "source_files": ["a.md"], "coverage": "none"},
            {
                "id": "A",
                "text": "Q?",
                "sources": ["a.md"],
                "coverage": "none",
                "expected": None,
            },
        ),
        (
            "Plain question",
            {
                "id": "Q3",
                "text": "Plain question",
                "sources": [],
                "coverage": "-",
                "expected": None,
            },
        ),
    ],
)
def test_parse_question(question, expected_result):
    assert parse_question(question, 3) == expected_result


@pytest.mark.parametrize(
    "questions, ids, expected_result",
    [
        ({"questions": [{"id": "A"}, {"id": "B"}]}, None, [{"id": "A"}, {"id": "B"}]),
        ([{"id": "A"}, {"id": "B"}, "plain"], ["B"], [{"id": "B"}]),
    ],
)
def test_select_questions(questions, ids, expected_result):
    assert select_questions(questions, ids) == expected_result


@pytest.mark.parametrize(
    "answer, expected_refused",
    [
        ("  Two weeks [bmg_en_17.txt].\n", False),
        ("The sources I have do not cover this.", True),
    ],
)
def test_evaluate_question(entry, answer, expected_refused):
    result = evaluate_question(FakeAnswerGenerator(answer), entry)

    assert result["id"] == "R1"
    assert result["refused"] is expected_refused
    assert result["retrieved_correct"] is True
    assert result["answer"] == answer.strip()


def test_run_review_numbers_each_question():
    questions = {"questions": ["First?", "Second?"]}
    progress = [
        (number, total, entry["id"])
        for number, total, entry, _ in run_review(FakeAnswerGenerator("A"), questions)
    ]
    assert progress == [(1, 2, "Q1"), (2, 2, "Q2")]


def test_format_result(entry):
    result = evaluate_question(FakeAnswerGenerator("Two weeks."), entry)
    expected_result = "\n".join(
        [
            "=" * 80,
            "[1/5] R1   coverage: full",
            "Q: How long do I have to register?",
            "-" * 80,
            "Two weeks.",
            "-" * 80,
            "EXPECTED: Two weeks.",
            "RETRIEVED TOP-1:",
            "   1. final=0.9000 semantic=0.8000 bm25=0.7000 | bmg_en_17.txt (chunk 0)",
            "CORRECT SOURCE FOUND: yes (wanted: bmg_en_17.txt)",
            "",
        ]
    )
    assert format_result(1, 5, entry, result) == expected_result


def test_format_summary():
    results = [
        {"coverage": "full", "refused": False, "retrieved_correct": True},
        {"coverage": "full", "refused": True, "retrieved_correct": False},
        {"coverage": "none", "refused": True, "retrieved_correct": False},
    ]
    summary = format_summary(results)

    assert "  right source retrieved: 1/2 (50.0%)" in summary
    assert "  produced an answer: 1/2 (50.0%)" in summary
    assert "  correctly refused: 1/1 (100.0%)" in summary


@pytest.mark.parametrize(
    "count, expected_length",
    [(3, 3), (10, 10), (50, 10)],
)
def test_sample_questions(count, expected_length):
    questions = [f"Q{number}" for number in range(10)]
    sample = sample_questions(questions, count, seed=7)

    assert len(sample) == expected_length
    assert sample == sorted(sample, key=questions.index)
    assert sample == sample_questions(questions, count, seed=7)


@pytest.mark.parametrize(
    "retrieved, expected_found",
    [
        (["bmg_de_17.txt", "bmg_en_17.txt"], True),
        (["bmg_en_54.txt", "lea_studium.md"], False),
        ([], False),
    ],
)
def test_check_retrieval(entry, retrieved, expected_found):
    result = check_retrieval(FakeRetriever(retrieved), entry, k=3)

    assert result["found"] is expected_found
    assert result["retrieved"] == sorted(set(retrieved))
    assert result["expected"] == ["bmg_en_17.txt"]


def test_run_recall_skips_uncovered_and_unlabelled_questions():
    questions = {
        "questions": [
            {"id": "A", "question": "A?", "source_files": ["a.md"], "coverage": "full"},
            {"id": "B", "question": "B?", "source_files": [], "coverage": "none"},
            {"id": "C", "question": "C?"},
            {
                "id": "D",
                "question": "D?",
                "source_files": ["d.md"],
                "coverage": "partial",
            },
        ]
    }
    retriever = FakeRetriever(["a.md"])
    results = run_recall(retriever, questions, k=5)

    assert [(r["id"], r["found"]) for r in results] == [("A", True), ("D", False)]
    assert retriever.calls == [("A?", 5), ("D?", 5)]


def test_format_recall():
    results = [
        {
            "id": "A",
            "coverage": "full",
            "found": True,
            "expected": ["a.md"],
            "retrieved": ["a.md"],
        },
        {
            "id": "B",
            "coverage": "full",
            "found": False,
            "expected": ["b.md"],
            "retrieved": ["x.md", "y.md"],
        },
        {
            "id": "C",
            "coverage": "partial",
            "found": True,
            "expected": ["c.md"],
            "retrieved": ["c.md"],
        },
    ]
    report = format_recall(results, k=12)

    assert "RECALL@12" in report
    assert "  overall: 2/3 (66.7%)" in report
    assert "  full: 1/2 (50.0%)" in report
    assert "  partial: 1/1 (100.0%)" in report
    assert "MISSES (1):" in report
    assert "  B [full] wanted: b.md\n      retrieved: x.md, y.md" in report


def test_format_recall_without_results():
    assert "no questions with source files" in format_recall([], k=12)
