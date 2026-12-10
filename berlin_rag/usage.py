"""Token usage and cost of every OpenAI call, per pipeline step.

Each call site passes its response to ``record_usage`` with the step name
(``expansion``, ``injection_check``, ``embedding``, ``answer``). The tokens
the API reports are logged with the cost from the prices in config.py and
added to per-step totals for this process. ``usage_totals`` is stored in
every result file through ``provenance.run_info``; ``usage_delta`` gives the
usage of one question in an answer run.
"""

import logging
import threading

from .config import CHAT_PRICES, EMBED_PRICES

logger = logging.getLogger(__name__)

TOKENS_PER_MILLION = 1_000_000
COST_DIGITS = 6

_lock = threading.Lock()
_totals: dict[str, dict] = {}


def call_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Dollars for one call at the prices in config.py.

    Args:
        model: The requested model name.
        input_tokens: Input (prompt) tokens.
        output_tokens: Output (completion) tokens; 0 for embeddings.

    Returns:
        The cost, or None if the model has no listed price.
    """
    if model in CHAT_PRICES:
        price = CHAT_PRICES[model]
        dollars = input_tokens * price["input"] + output_tokens * price["output"]
    elif model in EMBED_PRICES:
        dollars = input_tokens * EMBED_PRICES[model]
    else:
        return None
    return round(dollars / TOKENS_PER_MILLION, COST_DIGITS)


def _tokens(usage: object, *names: str) -> int:
    """The first of the named token counts that is an int, else 0."""
    for name in names:
        value = getattr(usage, name, None)
        if isinstance(value, int):
            return value
    return 0


def record_usage(step: str, model: str, response: object) -> dict | None:
    """Log and add up the token usage of one API response.

    Args:
        step: The pipeline step, e.g. ``"answer"``.
        model: The requested model name (prices are looked up by it).
        response: The API response; its ``usage`` field is read.

    Returns:
        ``model``, ``input_tokens``, ``output_tokens`` and ``cost_usd`` of
        the call, or None if the response reports no usage.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    input_tokens = _tokens(usage, "prompt_tokens", "input_tokens")
    output_tokens = _tokens(usage, "completion_tokens", "output_tokens")
    cost = call_cost(model, input_tokens, output_tokens)

    with _lock:
        total = _totals.setdefault(
            step,
            {
                "model": model,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            },
        )
        total["calls"] += 1
        total["input_tokens"] += input_tokens
        total["output_tokens"] += output_tokens
        if cost is None or total["cost_usd"] is None:
            total["cost_usd"] = None
        else:
            total["cost_usd"] = round(total["cost_usd"] + cost, COST_DIGITS)

    logger.info(
        "Usage %s (%s): %d input + %d output tokens, cost %s",
        step,
        model,
        input_tokens,
        output_tokens,
        "unknown" if cost is None else f"${cost:.6f}",
    )
    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost,
    }


def _with_total(steps: dict[str, dict]) -> dict:
    """Per-step usage plus the total cost (None if any step's cost is unknown)."""
    costs = [step["cost_usd"] for step in steps.values()]
    total = None if None in costs else round(sum(costs), COST_DIGITS)
    return {"steps": steps, "total_cost_usd": total}


def usage_totals() -> dict:
    """The usage of this process so far.

    Returns:
        ``steps`` (step -> model, calls, input and output tokens, cost) and
        ``total_cost_usd``; empty steps and a total of 0 if no call was made.
    """
    with _lock:
        steps = {name: dict(total) for name, total in sorted(_totals.items())}
    return _with_total(steps)


def usage_delta(before: dict, after: dict) -> dict:
    """The usage between two ``usage_totals`` snapshots, e.g. of one question.

    Args:
        before: The earlier snapshot.
        after: The later snapshot.

    Returns:
        The same shape as ``usage_totals``, with only the steps that had
        calls in between.
    """
    steps = {}
    for name, total in after["steps"].items():
        old = before["steps"].get(name, {})
        calls = total["calls"] - old.get("calls", 0)
        if not calls:
            continue
        cost = total["cost_usd"]
        if cost is not None and old.get("cost_usd", 0.0) is not None:
            cost = round(cost - old.get("cost_usd", 0.0), COST_DIGITS)
        else:
            cost = None
        steps[name] = {
            "model": total["model"],
            "calls": calls,
            "input_tokens": total["input_tokens"] - old.get("input_tokens", 0),
            "output_tokens": total["output_tokens"] - old.get("output_tokens", 0),
            "cost_usd": cost,
        }
    return _with_total(steps)


def reset_usage() -> None:
    """Forget all recorded usage (for tests)."""
    with _lock:
        _totals.clear()
