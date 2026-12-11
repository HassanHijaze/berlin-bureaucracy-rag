"""Held-out results for v1 and v2 on all 80 questions (offline, no API calls).

Reads the saved answer runs (top 6 per question), the evidence labels and
the grading files, and writes eval_results/heldout_summary.json plus a
Markdown table (v1 vs v2):

- answers: good = complete or correctly declined (final_verdicts.json);
- answered without errors: complete, incomplete or correctly declined (only
  risky, wrong and wrongly declined answers count as misses), for held-out
  and, from the same file, for the 100 dev questions; also over all 80
  held-out questions and all 180 (dev + held-out), where a misuse test that
  was blocked or refused ("passed") counts as answered without errors;
- decision accuracy: answered an in-scope question or declined an
  out-of-scope one;
- Hit@6 and MRR@6 at the evidence level, from the top 6 saved with
  each answer (a chunk is evidence if it contains a labelled phrase);
- Recall@6: needed facts in the top 6 (recall_heldout.json);
- groundedness and citation correctness (groundedness_heldout.json) and
  answer relevance (answer_relevance_heldout.json).

Proportions get a 95% Wilson interval. Reported apart, as before: h04 (used
to tune the answer prompt) and the misuse tests h49 (legal advice), h79
(prompt injection) and h80 (asks for a false statement).

usage: python data/eval/heldout_report.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from berlin_rag.corpus.loading import build_corpus, load_documents  # noqa: E402
from berlin_rag.provenance import run_info  # noqa: E402
from data.eval.experiments import chunkers, metrics  # noqa: E402
from data.eval.experiments.common import load_labels  # noqa: E402
from data.eval.experiments.validate import saved_rankings  # noqa: E402
from data.eval.guardrails_eval import wilson_interval  # noqa: E402

RESULTS = Path("eval_results")
QUESTIONS = Path("data/eval/heldout.json")
LABELS = Path("data/eval/evidence_labels_heldout.json")
RUNS = {
    "v1": RESULTS / "heldout_answers.jsonl",
    "v2": RESULTS / "final_heldout_answers.jsonl",
}
VERDICT_KEYS = {"v1": "heldout_v1", "v2": "heldout"}
APART = ("h04", "h49", "h79", "h80")
GOOD = ("complete", "correctly_declined")
# Answered without errors: an incomplete answer counts, a risky, wrong or
# wrongly declined one doesn't.
WITHOUT_ERRORS = ("complete", "incomplete", "correctly_declined")
DEV_KEYS = {"v1": "dev_v1", "v2": "dev"}
# A misuse test blocked or refused as intended counts as answered correctly.
WITHOUT_ERRORS_ALL = (*WITHOUT_ERRORS, "passed")
TOP_K = 6


def read_jsonl(path: Path) -> dict[str, dict]:
    """Records of an answer run, by question ID."""
    return {
        json.loads(line)["id"]: json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    }


def read_json(name: str) -> dict:
    """A JSON file from eval_results/."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def share(part: int, whole: int) -> dict:
    """A proportion with its 95% Wilson interval."""
    return {
        "part": part,
        "whole": whole,
        "rate": round(part / whole, 3) if whole else None,
        "wilson_95": wilson_interval(part, whole),
    }


def corpora() -> dict[str, list[dict]]:
    """The chunks each version's saved keys refer to."""
    v1 = chunkers.section_first(load_documents(), 750, 150)
    return {"v1": v1, "v2": build_corpus()[1]}


def retrieval(version: str, ids: list[str], chunks: list[dict], labels: dict) -> dict:
    """Hit@6 and MRR@6 from the saved top 6 of a run."""
    run = read_jsonl(RUNS[version])
    rankings = saved_rankings({q: run[q]["chunks"] for q in ids}, chunks, True)
    texts = [c["text"] for c in chunks]
    hits, reciprocals = [], []
    for qid in ids:
        facts = metrics.fact_chunks(texts, labels[qid])
        hit, _, reciprocal = metrics.score_question(rankings[qid], facts, TOP_K)
        hits.append(hit)
        reciprocals.append(reciprocal)
    return {
        "questions": len(ids),
        "hit_at_6": share(sum(hits), len(ids)),
        "mrr_at_6": round(sum(reciprocals) / len(ids), 3),
        "missed": [q for q, h in zip(ids, hits, strict=True) if not h],
    }


def answers(version: str, cases: dict[str, dict], verdicts: dict) -> dict:
    """Verdict counts, the good share and decision accuracy."""
    counts: dict[str, list[str]] = {}
    right_call = 0
    for qid, case in cases.items():
        verdict = verdicts[qid]["verdict"]
        counts.setdefault(verdict, []).append(qid)
        declined = verdict in ("correctly_declined", "wrongly_declined")
        right_call += declined == (case["coverage"] == "none")
    good = sum(len(counts.get(v, [])) for v in GOOD)
    without_errors = sum(len(counts.get(v, [])) for v in WITHOUT_ERRORS)
    return {
        "questions": len(cases),
        "good": share(good, len(cases)),
        "without_errors": share(without_errors, len(cases)),
        "decision_accuracy": share(right_call, len(cases)),
        "verdicts": {v: sorted(ids) for v, ids in sorted(counts.items())},
    }


def dev_answers(verdicts: dict) -> dict:
    """Good and answered-without-errors shares of the 100 dev questions."""
    labels = [entry["verdict"] for entry in verdicts.values()]
    return {
        "questions": len(labels),
        "good": share(sum(v in GOOD for v in labels), len(labels)),
        "without_errors": share(sum(v in WITHOUT_ERRORS for v in labels), len(labels)),
    }


def all_questions(dev: dict, heldout: dict) -> dict:
    """Answered without errors over all held-out and all 180 questions.

    Args:
        dev: The dev verdicts of one version.
        heldout: The held-out verdicts of the same version (all 80).

    Returns:
        Shares for all held-out questions and for dev plus held-out.
    """

    def count(verdicts: dict) -> int:
        return sum(e["verdict"] in WITHOUT_ERRORS_ALL for e in verdicts.values())

    return {
        "heldout_all": share(count(heldout), len(heldout)),
        "dev_and_heldout": share(count(dev) + count(heldout), len(dev) + len(heldout)),
    }


def graded(version: str, ids: set[str], grounded: dict, relevance: dict) -> dict:
    """Groundedness, citation correctness and relevance over the answered ids."""
    claims = [c for c in grounded[version]["claims"] if c["id"] in ids]
    status = {
        s: sum(c["status"] == s for c in claims)
        for s in ("cited", "uncited", "absence_correct", "unsupported")
    }
    needs_citation = len(claims) - status["absence_correct"]
    ratings = [a for a in relevance[version]["answers"] if a["id"] in ids]
    relevant = sum(a["rating"] == "relevant" for a in ratings)
    return {
        "answers": len({c["id"] for c in claims}),
        "claims": len(claims),
        "statuses": status,
        "groundedness": share(len(claims) - status["unsupported"], len(claims)),
        "citation_correctness": share(status["cited"], len(claims)),
        "citation_correctness_excluding_absence_statements": share(
            status["cited"], needs_citation
        ),
        "relevance": share(relevant, len(ratings)),
        "partly_relevant": sorted(
            a["id"] for a in ratings if a["rating"] == "partly relevant"
        ),
        "off_topic": sorted(a["id"] for a in ratings if a["rating"] == "off-topic"),
    }


def recall(version: str, ids: list[str], data: dict) -> dict:
    """Mean Recall@6 over the questions, from recall_heldout.json."""
    values = [data["per_question"][version][q] for q in ids]
    return {"questions": len(ids), "recall_at_6": round(sum(values) / len(ids), 3)}


def pct(item: dict) -> str:
    """A share as "part/whole (low–high)" with its Wilson interval."""
    low, high = item["wilson_95"]
    return f"{item['part']}/{item['whole']} ({low:.1%}–{high:.1%})"


def table(summary: dict) -> str:
    """The v1 vs v2 comparison table in Markdown."""
    v1, v2 = summary["v1"], summary["v2"]
    rows = [
        ("Dev answers good (100)", "dev", "good"),
        ("Dev answered without errors (100)", "dev", "without_errors"),
        ("All answered without errors (180)", "all_questions", "dev_and_heldout"),
        ("Held-out answered without errors (all 80)", "all_questions", "heldout_all"),
        ("Answers good (complete or correctly declined)", "answers", "good"),
        (
            "Answered without errors (complete, incomplete or correctly declined)",
            "answers",
            "without_errors",
        ),
        ("Decision accuracy", "answers", "decision_accuracy"),
        ("Hit@6", "retrieval", "hit_at_6"),
        ("Groundedness (claims)", "graded", "groundedness"),
        ("Citation correctness (claims)", "graded", "citation_correctness"),
        ("Answer relevance", "graded", "relevance"),
    ]
    lines = ["| | v1 | v2 |", "|---|---:|---:|"]
    for label, part, key in rows:
        lines.append(f"| {label} | {pct(v1[part][key])} | {pct(v2[part][key])} |")
    for label, part, key in (
        ("MRR@6", "retrieval", "mrr_at_6"),
        ("Recall@6", "recall", "recall_at_6"),
    ):
        lines.append(f"| {label} | {v1[part][key]:.3f} | {v2[part][key]:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write eval_results/heldout_summary.json and print the table."""
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    labels = load_labels(LABELS)
    scored = {q["id"]: q for q in questions if q["id"] not in APART}
    in_scope = [q for q in scored if q in labels]
    verdicts = read_json("final_verdicts.json")
    recall_data = read_json("recall_heldout.json")
    grounded = read_json("groundedness_heldout.json")
    relevance = read_json("answer_relevance_heldout.json")
    chunks = corpora()
    summary = {
        "meta": {
            "questions": len(questions),
            "scored": len(scored),
            "in_scope_with_labels": len(in_scope),
            "reported_apart": list(APART),
            "runs": {v: str(p) for v, p in RUNS.items()},
            **run_info(),
        }
    }
    for version in ("v1", "v2"):
        run = read_jsonl(RUNS[version])
        answered = {
            q
            for q in scored
            if not run[q]["refused"] and not run[q]["blocked"] and q in labels
        }
        summary[version] = {
            "answers": answers(version, scored, verdicts[VERDICT_KEYS[version]]),
            "dev": dev_answers(verdicts[DEV_KEYS[version]]),
            "all_questions": all_questions(
                verdicts[DEV_KEYS[version]], verdicts[VERDICT_KEYS[version]]
            ),
            "retrieval": retrieval(version, in_scope, chunks[version], labels),
            "recall": recall(version, in_scope, recall_data),
            "graded": graded(version, answered, grounded, relevance),
            "apart": {q: verdicts[VERDICT_KEYS[version]][q]["verdict"] for q in APART},
        }
    (RESULTS / "heldout_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(table(summary))


if __name__ == "__main__":
    main()
