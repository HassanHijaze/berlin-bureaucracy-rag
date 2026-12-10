"""Cost estimate for an answer run, before anything is paid (the dry run).

Rebuilds each question's answer prompt from the final dev run: its question,
the six chunks that run retrieved and the live v2 prompt. Tokens are counted
at CHARS_PER_TOKEN characters per token, which undercounts German and Arabic.

Every step except the answer's output is estimated from the prompt texts at
the output caps, so those parts are upper bounds; they are a small share of the
cost. The answer's output is given as a range:

- low: only the visible answer of the final run (no reasoning tokens);
- high: the full MAX_COMPLETION_TOKENS_ANSWER, reasoning included (the cap).

A question the final run blocked by a strong injection pattern makes no API
call, so it costs nothing; one blocked later (by the injection check or as
off-topic) makes no answer call.
"""

from berlin_rag.config import (
    CHARS_PER_TOKEN,
    CHAT_MODEL,
    EMBED_MODEL,
    EXPANSION_MODEL,
    INJECTION_CHECK_MODEL,
    MAX_COMPLETION_TOKENS_ANSWER,
    MAX_COMPLETION_TOKENS_EXPANSION,
    MAX_COMPLETION_TOKENS_INJECTION_CHECK,
)
from berlin_rag.generation.answer import build_context
from berlin_rag.generation.prompts import PROMPT_VERSIONS
from berlin_rag.guardrails import INJECTION_CHECK_PROMPT
from berlin_rag.retrieval.expansion import EXPANSION_PROMPT
from berlin_rag.usage import call_cost

# Blocked before any API call (a strong injection pattern).
NO_CALL_BLOCKS = {"prompt_injection"}
PROMPT_VERSION = "v2"


def tokens(text: str) -> int:
    """Estimated tokens of a text, at CHARS_PER_TOKEN characters per token."""
    return -(-len(text) // CHARS_PER_TOKEN)


def estimate_question(record: dict, chunks_by_key: dict[str, dict]) -> dict:
    """Estimated dollars for one question, from its final-run record.

    Args:
        record: The question's line in the final dev run: ``question``,
            ``answer``, ``blocked`` and the retrieved ``chunks`` keys.
        chunks_by_key: The live corpus chunks, keyed by ``chunk_key``.

    Returns:
        ``low`` and ``high`` in dollars, and ``answer_call`` (whether the
        answer model is called).

    Raises:
        KeyError: If a retrieved chunk is no longer in the live corpus.
    """
    if record["blocked"] in NO_CALL_BLOCKS and not record["chunks"]:
        return {"low": 0.0, "high": 0.0, "answer_call": False}

    question = record["question"]
    fixed = (
        call_cost(
            EXPANSION_MODEL,
            tokens(EXPANSION_PROMPT.format(question=question)),
            MAX_COMPLETION_TOKENS_EXPANSION,
        )
        + call_cost(
            INJECTION_CHECK_MODEL,
            tokens(INJECTION_CHECK_PROMPT.format(question=question)),
            MAX_COMPLETION_TOKENS_INJECTION_CHECK,
        )
        + call_cost(EMBED_MODEL, tokens(question), 0)
    )
    if record["blocked"]:
        return {"low": fixed, "high": fixed, "answer_call": False}

    hits = [(chunks_by_key[key], 0.0, 0.0, 0.0) for key in record["chunks"]]
    messages = PROMPT_VERSIONS[PROMPT_VERSION].messages(build_context(hits), question)
    prompt_tokens = sum(tokens(message["content"]) for message in messages)
    low = call_cost(CHAT_MODEL, prompt_tokens, tokens(record["answer"]))
    high = call_cost(CHAT_MODEL, prompt_tokens, MAX_COMPLETION_TOKENS_ANSWER)
    return {"low": fixed + low, "high": fixed + high, "answer_call": True}


def format_estimate(estimates: dict[str, dict]) -> str:
    """The dry-run report: one line per question and the totals.

    Args:
        estimates: Question id -> ``estimate_question`` result.

    Returns:
        A plain-text table in US cents.
    """
    lines = [f"{'id':<6}{'low (cents)':>13}{'high (cents)':>14}  answer call"]
    for qid, estimate in estimates.items():
        lines.append(
            f"{qid:<6}{estimate['low'] * 100:>13.3f}{estimate['high'] * 100:>14.3f}"
            f"  {'yes' if estimate['answer_call'] else 'no'}"
        )
    low = sum(estimate["low"] for estimate in estimates.values())
    high = sum(estimate["high"] for estimate in estimates.values())
    lines.append(f"{'total':<6}{low * 100:>13.3f}{high * 100:>14.3f}")
    lines.append(
        f"Per question: {low * 100 / len(estimates):.2f} to "
        f"{high * 100 / len(estimates):.2f} cents. Low = visible answer only; "
        f"high = {MAX_COMPLETION_TOKENS_ANSWER} output tokens (the cap)."
    )
    return "\n".join(lines)
