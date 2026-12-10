"""Latency report: per-question seconds of answer runs, and per-stage timings.

Answer runs (.jsonl) give the end-to-end seconds per question (retrieval and
answer, as the run scripts measure them). Run logs (.txt/.log) written after
the stage timings were added hold lines "Timing <stage>: <seconds> s"; for
those, average, P50 and P95 are reported per stage. Questions blocked by the
guardrails take no API call and are reported separately; "warm" leaves out
the first question, which also loads the reranker model.

usage: latency.py OUT_JSON FILE [FILE ...]
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from berlin_rag.provenance import run_info  # noqa: E402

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


def run_latency(path: Path) -> dict:
    """End-to-end latency of one answer run; blocked questions apart."""
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    answered = [r["seconds"] for r in records if not r.get("blocked")]
    blocked = [r["id"] for r in records if r.get("blocked")]
    # The first question of a run also loads the reranker model (cold start).
    warm = [r["seconds"] for r in records[1:] if not r.get("blocked")]
    return {
        "answered": stats(answered),
        "answered_warm": stats(warm),
        "first_question": {records[0]["id"]: records[0]["seconds"]},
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
