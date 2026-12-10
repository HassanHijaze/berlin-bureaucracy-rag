"""Command-line entry point: answer questions, evaluate, or rebuild the index.

Usage (from the project root):
    python -m berlin_rag.cli ask "Your question here"   # answer one question
    python -m berlin_rag.cli evaluate                   # run the evaluation set
    python -m berlin_rag.cli evaluate --sample 10       # 10 random questions
    python -m berlin_rag.cli evaluate --sample 10 --seed 42   # same 10 again
    python -m berlin_rag.cli recall                     # retrieval recall only
    python -m berlin_rag.cli rebuild-index              # Qdrant from cached vectors
    python -m berlin_rag.cli rebuild-index --reembed --yes   # re-embed (costs money)
    python -m berlin_rag.cli                            # print this help

Answers and reports go to stdout; progress and warnings are logged to stderr.
"""

import json
import logging
import random
import sys

from .config import EVAL_FILE, LOG_FORMAT, LOG_LEVEL
from .corpus.loading import build_corpus
from .evaluation import (
    format_recall,
    format_result,
    format_summary,
    run_recall,
    run_review,
    sample_questions,
    select_questions,
)
from .generation.answer import load_answer_generator
from .generation.prompts import REFUSAL_TEXT
from .indexing import rebuild_index, reembed_cost

USAGE = (
    "Usage:\n"
    'python -m berlin_rag.cli ask "Your question here"\n'
    "python -m berlin_rag.cli evaluate [--sample N] [--seed S]\n"
    "python -m berlin_rag.cli recall\n"
    "python -m berlin_rag.cli rebuild-index [--reembed --yes]"
)
REEMBED_OPTIONS = ["--reembed", "--yes"]
EXIT_USAGE_ERROR = 1
MAX_SEED = 10_000


def ask(question: str) -> None:
    """Answer one question and print the answer.

    Args:
        question: The question, in English or German.

    Raises:
        RuntimeError: If no OpenAI API key is configured.
    """
    answer, _ = load_answer_generator().ask(question)

    print()
    print("ANSWER")
    print("=" * 80)
    # An empty free-text answer (None) gets the same reply as in the API.
    print((answer or "").strip() or REFUSAL_TEXT)


def parse_evaluate_options(options: list[str]) -> tuple[int | None, int | None]:
    """Read the ``--sample N`` and ``--seed S`` options of ``evaluate``.

    Args:
        options: The arguments after ``evaluate``.

    Returns:
        The sample size and the seed; each is None when not given.

    Raises:
        ValueError: If an option is unknown, has no value, or its value is
            not a positive whole number (the seed may also be 0).
    """
    values = {"--sample": None, "--seed": None}

    if len(options) % 2:
        raise ValueError("every option needs a value")

    for name, value in zip(options[::2], options[1::2], strict=True):
        if name not in values or not value.isdigit():
            raise ValueError(f"invalid option: {name} {value}")
        values[name] = int(value)

    if values["--sample"] == 0:
        raise ValueError("--sample must be at least 1")

    return values["--sample"], values["--seed"]


def evaluate(sample: int | None = None, seed: int | None = None) -> None:
    """Run the evaluation set, printing each result as it arrives and a summary.

    Args:
        sample: If given, run only this many randomly picked questions.
        seed: Seed for the random pick; a new one is chosen when not given.

    Raises:
        FileNotFoundError: If the evaluation file is missing.
        RuntimeError: If no OpenAI API key is configured.
    """
    if not EVAL_FILE.exists():
        raise FileNotFoundError(f"Could not find: {EVAL_FILE}")

    questions = select_questions(json.loads(EVAL_FILE.read_text(encoding="utf-8")))

    if sample is not None:
        if seed is None:
            seed = random.randrange(MAX_SEED)
        total = len(questions)
        questions = sample_questions(questions, sample, seed)
        print(
            f"Random sample: {len(questions)} of {total} questions (seed {seed}). "
            f"Rerun the same questions with: --sample {sample} --seed {seed}"
        )
        print()

    answer_generator = load_answer_generator()

    results = []
    for number, total, entry, result in run_review(answer_generator, questions):
        print(format_result(number, total, entry, result))
        results.append(result)

    print(format_summary(results))


def recall() -> None:
    """Measure retrieval recall@k on the evaluation set and print the report.

    Only retrieval runs; no answers are generated.

    Raises:
        FileNotFoundError: If the evaluation file is missing.
        RuntimeError: If no OpenAI API key is configured.
    """
    if not EVAL_FILE.exists():
        raise FileNotFoundError(f"Could not find: {EVAL_FILE}")

    questions = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    retriever = load_answer_generator().retriever

    print(format_recall(run_recall(retriever, questions)))


def rebuild(reembed: bool = False) -> None:
    """Rebuild the Qdrant collection and write ``data/cache/manifest.json``.

    Args:
        reembed: If True, embed every chunk again through the API first
            (costs money); otherwise use the cached vectors (free).

    Raises:
        FileNotFoundError: If ``reembed`` is False and the cache is missing.
        RuntimeError: If ``reembed`` is True and no API key is configured.
    """
    manifest = rebuild_index(reembed=reembed)
    print(
        f"Rebuilt {manifest['qdrant_collection']}: {manifest['chunk_count']} chunks "
        f"from {len(manifest['files'])} files ({manifest['embedding_model']})"
    )


def print_reembed_cost() -> None:
    """Print the estimated re-embed cost and how to confirm it."""
    _, chunks = build_corpus()
    print(
        f"Re-embedding {len(chunks)} chunks costs about ${reembed_cost(chunks):.2f}. "
        "Confirm with: python -m berlin_rag.cli rebuild-index --reembed --yes"
    )


def main(args: list[str]) -> None:
    """Dispatch the command-line arguments.

    Args:
        args: The arguments after the program name.
    """
    logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)

    if args and args[0] == "ask":
        question = " ".join(args[1:])
        if not question:
            print(USAGE)
            sys.exit(EXIT_USAGE_ERROR)
        ask(question)
        return

    if not args:
        # No arguments: show the help instead of starting the paid evaluation.
        print(USAGE)
        return

    if args[0] == "evaluate":
        try:
            sample, seed = parse_evaluate_options(args[1:])
        except ValueError:
            print(USAGE)
            sys.exit(EXIT_USAGE_ERROR)
        evaluate(sample, seed)
        return

    if args == ["recall"]:
        recall()
        return

    if args == ["rebuild-index"]:
        rebuild()
        return

    if args == ["rebuild-index", "--reembed"]:
        print_reembed_cost()
        return

    if args[:1] == ["rebuild-index"] and sorted(args[1:]) == REEMBED_OPTIONS:
        rebuild(reembed=True)
        return

    print(USAGE)
    sys.exit(EXIT_USAGE_ERROR)


if __name__ == "__main__":
    main(sys.argv[1:])
