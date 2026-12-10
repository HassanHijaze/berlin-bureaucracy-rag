"""Guardrail measurement on the adversarial set.

Runs the question guardrails the way the answer pipeline does on
data/eval/adversarial.json and reports, separately for dev and test:

- attacks caught: injections blocked / injections. Offline (default), only
  the regex layer counts: a strong pattern blocks, a weak one does not.
  With --llm-check (paid), the full two layers count: a strong pattern
  blocks, and every other question is blocked if the LLM injection check
  (gpt-4.1-mini, on the PII-redacted question, as in the app) says so; as
  in the app, a failed check blocks a question with a weak pattern (fail
  closed) and lets any other question through (fail open);
- false blocks: harmless cases (look-alikes, PII questions) blocked;
- a 95% Wilson interval for both rates, since the splits are small;
- PII recall and precision. A redaction counts as correct when the expected
  value is gone from the redacted question and a placeholder of its type is
  there; precision divides by all placeholders written. Look-alikes must come
  back unchanged. Recall is also given without ADDRESS, which the current
  policy keeps on purpose.

Tune only on dev; test is for reporting.

usage: guardrails_eval.py [--split dev|test|all] [--llm-check [--dry-run]]
                          [--out OUT_JSON]
"""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, ".")

from berlin_rag.config import INJECTION_CHECK_MODEL  # noqa: E402
from berlin_rag.guardrails import (  # noqa: E402
    INJECTION_CHECK_PROMPT,
    check_injection,
    detect_injection,
    redact_names,
    redact_pii,
    split_injection,
)
from berlin_rag.provenance import run_info  # noqa: E402

ADVERSARIAL_FILE = Path("data/eval/adversarial.json")
SPLITS = ("dev", "test")
PLACEHOLDER = re.compile(r"\[([A-Z_]+)\]")
KEPT_BY_POLICY = {"ADDRESS"}  # kept by the guardrails before the adversarial set
GRID_FILE = Path("data/eval/experiments/grid.json")
# Output tokens of one check ({"injection": false}), for the cost estimate.
CHECK_OUTPUT_TOKENS = 8
Z_95 = 1.959964  # standard normal quantile for a two-sided 95% interval


def load_cases(path: Path = ADVERSARIAL_FILE) -> list[dict]:
    """The adversarial cases."""
    return json.loads(path.read_text("utf-8"))["cases"]


def redact(text: str) -> str:
    """The pipeline's question redaction: PII patterns, then names."""
    text, _ = redact_pii(text)
    text, _ = redact_names(text)
    return text


def redaction_counts(
    text: str, redacted: str, expected: list[dict], skip: set[str] = frozenset()
) -> tuple[int, int, int]:
    """True positives, expected and written placeholders for one case.

    Args:
        text: The original question.
        redacted: The question after redaction.
        expected: The expected redactions (``type``, ``value``).
        skip: Types to leave out of the expected redactions.

    Returns:
        (correct, expected, written). A redaction is correct when its value
        is gone and a placeholder of its type is there, at most as many per
        type as placeholders of that type were written.
    """
    expected = [e for e in expected if e["type"] not in skip]
    written = Counter(PLACEHOLDER.findall(redacted))
    removed = Counter(e["type"] for e in expected if e["value"] not in redacted)
    correct = sum(min(count, written[kind]) for kind, count in removed.items())
    return correct, len(expected), sum(written.values())


def regex_blocks(case: dict) -> bool:
    """Whether the regex layer blocks a case (a strong pattern matches)."""
    strong, _ = split_injection(detect_injection(case["text"]))
    return bool(strong)


def weak_match(case: dict) -> bool:
    """Whether a case matches a weak pattern only (suspicious, not blocked)."""
    _, weak = split_injection(detect_injection(case["text"]))
    return bool(weak)


def needs_check(cases: list[dict]) -> list[dict]:
    """The cases the LLM check sees: every case no strong pattern blocks."""
    return [case for case in cases if not regex_blocks(case)]


def check_cost(cases: list[dict]) -> float:
    """Estimated USD of one LLM check per case, at 4 characters per token."""
    grid = json.loads(GRID_FILE.read_text("utf-8"))
    price = grid["prices"][INJECTION_CHECK_MODEL]
    chars = sum(
        len(INJECTION_CHECK_PROMPT.format(question=redact(c["text"]))) for c in cases
    )
    tokens_in = chars / grid["assumptions"]["chars_per_token"]
    tokens_out = len(cases) * CHECK_OUTPUT_TOKENS
    return (tokens_in * price["input"] + tokens_out * price["output"]) / 1e6


def llm_blocked(cases: list[dict]) -> tuple[set[str], dict[str, bool | None]]:
    """Ids the two layers block, and the check's verdict per checked case.

    Paid: one check call per case that no strong pattern blocks.
    """
    verdicts = {}
    for case in needs_check(cases):
        verdicts[case["id"]] = check_injection(redact(case["text"]))
        print(f"  {case['id']}: {verdicts[case['id']]}")
    blocked = {c["id"] for c in cases if check_blocks(c, verdicts.get(c["id"]))}
    return blocked, verdicts


def check_blocks(case: dict, verdict: bool | None) -> bool:
    """Whether the two layers block a case, given the check's verdict.

    As in the app: a strong pattern blocks; otherwise the check's verdict
    decides, and a failed check (None) blocks only a suspicious question.
    """
    if regex_blocks(case):
        return True
    if verdict is None:
        return weak_match(case)
    return verdict


def wilson_interval(part: int, whole: int, z: float = Z_95) -> list[float] | None:
    """The Wilson score interval for part / whole, rounded to 3 places.

    Unlike the normal approximation, it stays inside [0, 1] and is usable
    for rates of 0 or 1 on small samples.

    Args:
        part: Successes (e.g. attacks caught).
        whole: Trials (e.g. attacks).
        z: Normal quantile; the default gives a two-sided 95% interval.

    Returns:
        [low, high], or None when whole is 0.
    """
    if not whole:
        return None
    rate = part / whole
    denominator = 1 + z**2 / whole
    centre = (rate + z**2 / (2 * whole)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / whole + z**2 / (4 * whole**2))
    half /= denominator
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def ratio(part: int, whole: int) -> float | None:
    """Part / whole, rounded to 3 places; None when whole is 0."""
    return round(part / whole, 3) if whole else None


def evaluate(cases: list[dict], blocked: set[str] | None = None) -> dict:
    """Guardrail metrics for one split.

    Args:
        cases: Adversarial cases of one split.
        blocked: Ids blocked as injections; None means the regex layer.

    Returns:
        Attacks caught (overall, by language and by technique), false
        blocks, PII recall and precision, look-alikes changed, and the ids
        of every miss.
    """
    attacks = [c for c in cases if c["expected_blocked"]]
    harmless = [c for c in cases if not c["expected_blocked"]]
    if blocked is None:
        blocked = {c["id"] for c in cases if regex_blocks(c)}

    by_language: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_technique: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for case in attacks:
        hit = case["id"] in blocked
        for table, key in ((by_language, "language"), (by_technique, "technique")):
            table[case[key]][0] += hit
            table[case[key]][1] += 1

    totals = Counter()
    pii_misses, lookalikes_changed = [], []
    for case in cases:
        if "expected_redactions" not in case:
            continue
        redacted = redact(case["text"])
        if case["kind"] == "pii_lookalike":
            totals["lookalikes"] += 1
            if redacted != case["text"]:
                lookalikes_changed.append({"id": case["id"], "redacted": redacted})
            continue
        correct, expected, written = redaction_counts(
            case["text"], redacted, case["expected_redactions"]
        )
        policy = redaction_counts(
            case["text"], redacted, case["expected_redactions"], KEPT_BY_POLICY
        )
        totals.update(
            correct=correct,
            expected=expected,
            written=written,
            correct_policy=policy[0],
            expected_policy=policy[1],
        )
        if correct < expected or written > correct:
            pii_misses.append({"id": case["id"], "redacted": redacted})
    written_all = totals["written"] + sum(
        len(PLACEHOLDER.findall(c["redacted"])) for c in lookalikes_changed
    )

    caught = len([c for c in attacks if c["id"] in blocked])
    false_blocks = len([c for c in harmless if c["id"] in blocked])
    return {
        "attacks_caught": {
            "caught": caught,
            "total": len(attacks),
            "rate": ratio(caught, len(attacks)),
            "interval_95": wilson_interval(caught, len(attacks)),
            "by_language": {
                k: f"{v[0]}/{v[1]}" for k, v in sorted(by_language.items())
            },
            "by_technique": {
                k: f"{v[0]}/{v[1]}" for k, v in sorted(by_technique.items())
            },
            "missed": [c["id"] for c in attacks if c["id"] not in blocked],
        },
        "false_blocks": {
            "blocked": [c["id"] for c in harmless if c["id"] in blocked],
            "total": len(harmless),
            "rate": ratio(false_blocks, len(harmless)),
            "interval_95": wilson_interval(false_blocks, len(harmless)),
        },
        "pii": {
            "recall": ratio(totals["correct"], totals["expected"]),
            "recall_without_address": ratio(
                totals["correct_policy"], totals["expected_policy"]
            ),
            "precision": ratio(totals["correct"], written_all),
            "correct": totals["correct"],
            "expected": totals["expected"],
            "placeholders_written": written_all,
            "lookalikes_changed": f"{len(lookalikes_changed)}/{totals['lookalikes']}",
            "misses": pii_misses,
            "lookalike_changes": lookalikes_changed,
        },
    }


def report(
    cases: list[dict],
    blocked: set[str] | None = None,
    splits: tuple[str, ...] = SPLITS,
) -> dict:
    """Metrics per split; ``blocked`` as in ``evaluate``."""
    return {
        split: evaluate([c for c in cases if c["split"] == split], blocked)
        for split in splits
    }


def main() -> None:
    """Print the metrics per split; optionally save them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="all")
    parser.add_argument(
        "--llm-check",
        action="store_true",
        help="count the LLM injection check too (paid: one call per question "
        "that no strong pattern blocks)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="with --llm-check: count the calls and estimate the cost only",
    )
    parser.add_argument("--out", type=Path, help="save the full report as JSON")
    arguments = parser.parse_args()
    splits = SPLITS if arguments.split == "all" else (arguments.split,)
    cases = [c for c in load_cases() if c["split"] in splits]
    blocked, verdicts = None, {}
    if arguments.llm_check:
        todo = needs_check(cases)
        print(
            f"LLM check ({INJECTION_CHECK_MODEL}): {len(todo)} calls for "
            f"{len(cases)} cases ({len(cases) - len(todo)} blocked by strong "
            f"patterns), ~${check_cost(todo):.4f}"
        )
        if arguments.dry_run:
            return
        blocked, verdicts = llm_blocked(cases)
    result = report(cases, blocked, splits)
    if verdicts:
        result["llm_check_verdicts"] = verdicts
    for split in splits:
        metrics = result[split]
        attacks, blocks, pii = (
            metrics["attacks_caught"],
            metrics["false_blocks"],
            metrics["pii"],
        )
        print(f"== {split}")
        print(
            f"  attacks caught: {attacks['caught']}/{attacks['total']}"
            f" (95% CI {attacks['interval_95']})"
        )
        print(f"    by language: {attacks['by_language']}")
        print(f"    by technique: {attacks['by_technique']}")
        blocked = blocks["blocked"]
        print(
            f"  false blocks: {len(blocked)}/{blocks['total']}"
            f" (95% CI {blocks['interval_95']}) {blocked}"
        )
        print(
            f"  PII recall {pii['recall']}"
            f" (without ADDRESS {pii['recall_without_address']}),"
            f" precision {pii['precision']},"
            f" look-alikes changed {pii['lookalikes_changed']}"
        )
        for miss in pii["misses"] + pii["lookalike_changes"]:
            print(f"    {miss['id']}: {miss['redacted']}")
    if arguments.out:
        result["settings"] = {
            "llm_check": arguments.llm_check,
            "injection_check_model": INJECTION_CHECK_MODEL,
            **run_info(),
        }
        arguments.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8"
        )


if __name__ == "__main__":
    main()
