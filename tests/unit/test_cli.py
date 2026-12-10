import json

import pytest

from berlin_rag import cli
from berlin_rag.generation.answer import GeneratedAnswer
from berlin_rag.generation.prompts import REFUSAL_TEXT


class FakeRetriever:
    def search(self, question, k):
        return [({"source": "bmg_en_17.txt", "index": 0}, 0.9, 0.8, 0.7)]


class FakeAnswerGenerator:
    retriever = FakeRetriever()

    def ask(self, question):
        result = self.generate(question)
        return result.text, result.hits

    def generate(self, question):
        hits = [({"source": "bmg_en_17.txt", "index": 0}, 0.9, 0.8, 0.7)]
        text = "  Register within 14 days [bmg_en_17.txt].\n"
        return GeneratedAnswer(text, hits, refused=False, citations=["bmg_en_17.txt"])


@pytest.fixture
def fake_generator(monkeypatch):
    monkeypatch.setattr(cli, "load_answer_generator", FakeAnswerGenerator)


@pytest.fixture
def eval_file(tmp_path, monkeypatch):
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps({"questions": [{"id": "R1", "question": "How long?"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "EVAL_FILE", path)
    return path


def test_ask(fake_generator, capsys):
    cli.main(["ask", "How", "long?"])
    expected_result = (
        "\nANSWER\n" + "=" * 80 + "\nRegister within 14 days [bmg_en_17.txt].\n"
    )
    assert capsys.readouterr().out == expected_result


@pytest.mark.parametrize("args", [["ask"], ["unknown"], ["recall", "--sample", "5"]])
def test_invalid_arguments_print_usage(args, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)

    assert exit_info.value.code == cli.EXIT_USAGE_ERROR
    assert capsys.readouterr().out == cli.USAGE + "\n"


def test_no_arguments_print_help_without_running_anything(monkeypatch, capsys):
    def fail():
        raise AssertionError("the paid evaluation started")

    monkeypatch.setattr(cli, "load_answer_generator", fail)

    cli.main([])

    assert capsys.readouterr().out == cli.USAGE + "\n"


def test_ask_with_an_empty_answer_prints_the_refusal(monkeypatch, capsys):
    class EmptyGenerator:
        def ask(self, question):
            return None, []

    monkeypatch.setattr(cli, "load_answer_generator", EmptyGenerator)

    cli.main(["ask", "How", "long?"])

    assert capsys.readouterr().out.endswith(REFUSAL_TEXT + "\n")


def test_evaluate(fake_generator, eval_file, capsys):
    cli.main(["evaluate"])
    output = capsys.readouterr().out

    assert "[1/1] R1   coverage: -" in output
    assert "SUMMARY EVALUATION" in output
    assert "produced an answer: 1/1 (100.0%)" in output


def test_evaluate_without_question_file(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "EVAL_FILE", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        cli.main(["evaluate"])


@pytest.mark.parametrize(
    "options, expected_result",
    [
        ([], (None, None)),
        (["--sample", "10"], (10, None)),
        (["--sample", "10", "--seed", "42"], (10, 42)),
        (["--seed", "0", "--sample", "3"], (3, 0)),
    ],
)
def test_parse_evaluate_options(options, expected_result):
    assert cli.parse_evaluate_options(options) == expected_result


@pytest.mark.parametrize(
    "options",
    [["--sample"], ["--sample", "abc"], ["--sample", "0"], ["--size", "10"]],
)
def test_parse_evaluate_options_rejects_bad_input(options):
    with pytest.raises(ValueError):
        cli.parse_evaluate_options(options)


def test_evaluate_with_bad_sample_prints_usage(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["evaluate", "--sample", "abc"])

    assert exit_info.value.code == cli.EXIT_USAGE_ERROR
    assert capsys.readouterr().out == cli.USAGE + "\n"


def test_evaluate_sample(fake_generator, tmp_path, monkeypatch, capsys):
    path = tmp_path / "questions.json"
    questions = [{"id": f"R{number}", "question": "How?"} for number in range(20)]
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    monkeypatch.setattr(cli, "EVAL_FILE", path)

    cli.main(["evaluate", "--sample", "5", "--seed", "42"])
    output = capsys.readouterr().out

    assert "Random sample: 5 of 20 questions (seed 42)" in output
    assert output.count("coverage: -") == 5
    assert "[5/5]" in output


def test_recall(fake_generator, tmp_path, monkeypatch, capsys):
    path = tmp_path / "questions.json"
    questions = [
        {"id": "R1", "question": "How long?", "source_files": ["bmg_en_17.txt"]},
        {"id": "R2", "question": "Fee?", "source_files": ["x.md"], "coverage": "full"},
        {"id": "R3", "question": "Tax?", "source_files": [], "coverage": "none"},
    ]
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    monkeypatch.setattr(cli, "EVAL_FILE", path)

    cli.main(["recall"])
    output = capsys.readouterr().out

    assert "overall: 1/2 (50.0%)" in output
    assert "MISSES (1):" in output
    assert "R2 [full] wanted: x.md" in output


def test_recall_without_question_file(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "EVAL_FILE", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        cli.main(["recall"])


@pytest.fixture
def fake_rebuild(monkeypatch):
    calls = []

    def rebuild_index(reembed=False):
        calls.append(reembed)
        return {
            "qdrant_collection": "chunks_x_uuid5",
            "chunk_count": 2,
            "files": [{}],
            "embedding_model": "model",
        }

    monkeypatch.setattr(cli, "rebuild_index", rebuild_index)
    return calls


@pytest.mark.parametrize(
    "args, expected_result",
    [
        (["rebuild-index"], [False]),
        (["rebuild-index", "--reembed", "--yes"], [True]),
        (["rebuild-index", "--yes", "--reembed"], [True]),
    ],
)
def test_rebuild_index(fake_rebuild, capsys, args, expected_result):
    cli.main(args)

    assert fake_rebuild == expected_result
    assert capsys.readouterr().out == (
        "Rebuilt chunks_x_uuid5: 2 chunks from 1 files (model)\n"
    )


def test_reembed_without_yes_only_prints_the_cost(fake_rebuild, monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_corpus", lambda: ([], [{"text": "x" * 8}]))
    monkeypatch.setattr(cli, "reembed_cost", lambda chunks: 0.25)

    cli.main(["rebuild-index", "--reembed"])

    assert fake_rebuild == []
    assert capsys.readouterr().out == (
        "Re-embedding 1 chunks costs about $0.25. "
        "Confirm with: python -m berlin_rag.cli rebuild-index --reembed --yes\n"
    )


@pytest.mark.parametrize(
    "args", [["rebuild-index", "--yes"], ["rebuild-index", "--reembed", "--now"]]
)
def test_rebuild_index_with_bad_options_prints_usage(fake_rebuild, args, capsys):
    with pytest.raises(SystemExit):
        cli.main(args)

    assert fake_rebuild == []
    assert capsys.readouterr().out == cli.USAGE + "\n"
