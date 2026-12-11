"""Latency report: per-question seconds of answer runs, and per-stage timings.

Answer runs (.jsonl) give the end-to-end seconds per question (retrieval and
answer, as the run scripts measure them). Run logs (.txt/.log) written after
the stage timings were added hold lines "Timing <stage>: <seconds> s"; for
those, average, P50 and P95 are reported per stage. Questions blocked by the
guardrails take no API call and are reported separately; "warm" leaves out
the first question of each run, which also loads the reranker model. A file
can hold several runs appended to each other (e.g. held-out h01-h40 and
h41-h80); a new run starts where the settings change or the cumulative token
count starts again.

usage: latency.py OUT_JSON FILE [FILE ...]
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from berlin_rag.provenance import run_info  # noqa: E402

# Settings that change from question to question within one run.
VARYING_SETTINGS = ("token_usage", "served_models")
TIMING_LINE = re.compile(r"Timing (?P<stage>[\w -]+): (?P<seconds>[\d.]+) s")


def stats(values: list[float]) -> dict:
    """Count, average, P50, P95 and maximum, in seconds."""
    array = np.array(values)
    return {
        "n": len(values),
        "mean": round(float(array.mean()), 2),
        "p50": round(float(np.percentile(array, 50)), 2),
        "p95": round(float(np.percentile(array, 95)), 2),
        "max": round(float(array.max()), 2),
    }


def answer_calls(record: dict) -> int:
    """Answer calls counted so far in the run (0 if the run logged no tokens)."""
    steps = record.get("settings", {}).get("token_usage", {}).get("steps", {})
    return steps.get("answer", {}).get("calls", 0)


def run_starts(records: list[dict]) -> list[int]:
    """Indexes of the first record of each run in an answer file."""
    starts = [0]
    for i in range(1, len(records)):
        before, now = records[i - 1]["settings"], records[i]["settings"]
        fixed_before = {k: v for k, v in before.items() if k not in VARYING_SETTINGS}
        fixed_now = {k: v for k, v in now.items() if k not in VARYING_SETTINGS}
        restarted = 0 < answer_calls(records[i]) < answer_calls(records[i - 1])
        if fixed_now != fixed_before or restarted:
            starts.append(i)
    return starts


def run_latency(path: Path) -> dict:
    """End-to-end latency of one answer file; blocked questions apart."""
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    answered = [r["seconds"] for r in records if not r.get("blocked")]
    blocked = [r["id"] for r in records if r.get("blocked")]
    # The first question of a run also loads the reranker model (cold start).
    starts = run_starts(records)
    warm = [
        r["seconds"]
        for i, r in enumerate(records)
        if i not in starts and not r.get("blocked")
    ]
    return {
        "answered": stats(answered),
        "answered_warm": stats(warm),
        "first_question": {records[i]["id"]: records[i]["seconds"] for i in starts},
        "blocked": blocked,
    }


def stage_latency(path: Path) -> dict:
    """Per-stage latency from the timing lines of a run log."""
    stages: dict[str, list[float]] = {}
    for match in TIMING_LINE.finditer(path.read_text(encoding="utf-8")):
        stages.setdefault(match["stage"], []).append(float(match["seconds"]))
    return {stage: stats(values) for stage, values in stages.items()}


report = {}
for name in sys.argv[2:]:
    path = Path(name)
    if path.suffix == ".jsonl":
        report[name] = run_latency(path)
    else:
        report[name] = stage_latency(path) or "no timing lines (run predates them)"
    print(name, json.dumps(report[name]))

report["settings"] = run_info()
Path(sys.argv[1]).write_text(
    json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
)
