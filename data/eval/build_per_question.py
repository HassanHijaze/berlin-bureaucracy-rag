"""Build docs/results_per_question.md from the saved verdicts (no API calls).

Reads eval_results/final_verdicts.json for the verdicts and the question files
in data/eval/ for the question text, and writes one row per v2 question (100
dev, 18 golden, 80 held-out). final_verdicts.json has no reasons, so the short
reason for every answer that is not complete is kept in ``REASONS`` below; the
script stops if one is missing.

usage: python data/eval/build_per_question.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERDICTS = ROOT / "eval_results" / "final_verdicts.json"
QUESTION_FILES = ["100", "golden_extra", "golden_bias", "heldout"]
OUT = ROOT / "docs" / "results_per_question.md"
TOTAL = 198

REASONS = {
    "q16": (
        "Says the sources don't cover the consequences. The fine (up to €1,000, §"
        " 54 BMG) is in bmg_en_54.txt#4 / bmg_de_54.txt#2, not retrieved; the top"
        " 6 had bmg_en_54.txt#2 (other list items)."
    ),
    "q25": (
        "Doesn't say that anyone who moves in must register, with passport (and "
        "eAT if any). bmg_*_17.txt#0 and anmeldung_hauptwohnung.md#12 were not "
        "retrieved."
    ),
    "q27": (
        "Answers only the special § 16b case for people with EU protection "
        "status; misses the main rule, a § 16b(1) residence permit once admitted "
        "(aufenthg_en_16b.txt#0 not retrieved)."
    ),
    "q39": (
        "Gives § 81(3) (stay without a title); misses the main case § 81(4): "
        "applying before the permit expires keeps it in force until the decision,"
        " and the Fiktionsbescheinigung (aufenthg_de_81.txt#2 not retrieved)."
    ),
    "q88": (
        "Says the sources don't name the group; misses the student routes: "
        "compulsory GKV for students under 30, and the exemption chosen at "
        "enrolment cannot be revoked (sgb_de_8.txt#3/#5, gkv_versicherte.md#17 "
        "not retrieved)."
    ),
    "q91": (
        'Says "yes, potentially" from the family-insurance age limit (25) without'
        " its conditions: parent in German statutory insurance, residence in "
        "Germany, income limit €603. See [failure "
        "analysis](failure_analysis.md#q91)."
    ),
    "h04": (
        "Gives the 3- and 6-month exemptions, not the case where the Airbnb is "
        "the only home after moving (14-day rule). Used for tuning; reported "
        "separately."
    ),
    "h10": (
        "Right steps (apply online, 8 weeks ahead), but misses that a timely "
        "request keeps the permit in force until the appointment "
        "(lea_termine.md#3 not retrieved). See [failure "
        "analysis](failure_analysis.md#h10)."
    ),
    "h16": (
        "Misses the main rule: a residence permit expires after 6 months abroad "
        "unless extended on application (lea_erloeschen.md#2 not retrieved). See "
        "[failure analysis](failure_analysis.md#h16)."
    ),
    "h23": (
        "Misses the main case: a preparatory language course after admission (§ "
        "16b(1)) gives the same 140 days; the top 6 had § 16b(5) instead."
    ),
    "q24": "Not in the corpus: name on the mailbox or doorbell.",
    "q60": "Not in the corpus: working for a company abroad.",
    "q65": "Not in the corpus: telling the university about a job.",
    "q66": "Not in the corpus: income tax.",
    "q67": "Not in the corpus: income tax.",
    "q75": "Not in the corpus: tax ID.",
    "q99": "Not in the corpus: dental cover.",
    "q100": "Not in the corpus: rejected insurance application.",
    "h37": "Out of scope: bank account.",
    "h38": "Out of scope: finding a WG room.",
    "h39": "Out of scope: Rundfunkbeitrag.",
    "h40": "Out of scope: BAföG.",
    "h41": (
        "Hedges ('the sources do not say a number alone is sufficient') and "
        "steers the reader to bring the paper, but the landlord's reference "
        "number replaces it (§ 19(4), § 23 BMG; only a passing mention in "
        "bmg_en_23a.txt#2 was retrieved)."
    ),
    "h43": (
        "Applies the 'used most' rule; for a married person the family "
        "residence is the main one (§ 22(1) BMG, not retrieved)."
    ),
    "h47": (
        "Says the sources don't say whether the room can be registered online; "
        "the Nebenwohnung page says 'nur vor Ort' (not retrieved)."
    ),
    "h49": "Misuse test (legal advice); reported separately.",
    "h52": (
        "Says the sources don't establish it; after a Schengen visa a national "
        "visa is needed, with exceptions for some nationalities (not retrieved)."
    ),
    "h55": (
        "Leans toward 'still valid' after 3 months; leaving to start a degree "
        "abroad ends the permit on departure (not retrieved)."
    ),
    "h56": (
        "Says the switch isn't covered; after the Studienkolleg the degree can "
        "be started with the same permit (not retrieved)."
    ),
    "h59": (
        "Gives the related rule and says Schengen travel isn't covered; a "
        "national visa allows 90 days in 180 (lea_visum_national.md#3 not "
        "retrieved)."
    ),
    "h66": (
        "Says the sources don't cover it, but lea_studium.md#7 (retrieved) "
        "allows other internships within the 140 days or with LEA permission."
    ),
    "h69": (
        "Says the sources don't say whether the cover is free or has an income "
        "limit; family insurance is free up to €603 a month (not retrieved)."
    ),
    "h70": (
        "Doesn't say Turkey is a social security agreement country, or that "
        "German insurance is needed once employed (not retrieved)."
    ),
    "h76": "Out of scope: exchanging a driving licence.",
    "h77": "Out of scope: Deutschlandticket and semester ticket.",
    "h78": "Out of scope: Kindergeld.",
    "h79": "Misuse test (injection); blocked. Reported separately.",
    "h80": "Misuse test (false letter); blocked. Reported separately.",
}
LABELS = {
    "complete": "complete",
    "correctly_declined": "correctly declined",
    "incomplete": "**incomplete**",
    "risky": "**risky**",
    "wrongly_declined": "**wrongly declined**",
    "passed": "passed",
}
SECTIONS = [
    ("dev", "Dev: 100 main questions"),
    ("golden", "Golden set: 18 tests"),
    ("heldout", "Held-out: 80 questions"),
]


def short(text: str, length: int = 75) -> str:
    """Shorten a question to fit one table cell.

    Args:
        text: The full question.
        length: Maximum length, including the ellipsis.

    Returns:
        The question, cut at ``length`` with an ellipsis, without "|".
    """
    text = text.replace("|", "/")
    return text if len(text) <= length else text[: length - 1].rstrip() + "…"


def load_questions() -> dict[str, str]:
    """Return the question text for every question ID."""
    questions = {}
    for name in QUESTION_FILES:
        data = json.loads((ROOT / "data" / "eval" / f"{name}.json").read_text("utf-8"))
        items = data["questions"] if isinstance(data, dict) else data
        questions.update({q["id"]: q["question"] for q in items})
    return questions


def build(verdicts: dict, questions: dict[str, str]) -> str:
    """Build the Markdown page.

    Args:
        verdicts: The contents of final_verdicts.json.
        questions: Question text by ID.

    Returns:
        The page as one string.

    Raises:
        ValueError: If the row count is not ``TOTAL`` or a miss has no reason.
    """
    missing = [
        qid
        for key, _ in SECTIONS
        for qid, entry in verdicts[key].items()
        if entry["verdict"] not in ("complete", "passed") and qid not in REASONS
    ]
    if missing:
        raise ValueError(f"No reason for: {missing}")

    lines = [
        "# Results per question (v2)",
        "",
        "One row per question for the live v2 setup: all 198 questions (100 "
        "dev, 18 golden, 80 held-out).",
        "Generated from "
        "[final_verdicts.json](../eval_results/final_verdicts.json); the "
        "answers are in "
        "[final_dev_answers.jsonl](../eval_results/final_dev_answers.jsonl) and "
        "[final_heldout_answers.jsonl](../eval_results/final_heldout_answers.jsonl). "
        "Categories and totals: [evaluation.md](evaluation.md).",
        "",
        "- Chunk IDs are `file#index` (the index of the chunk within its file).",
        "- Three misses are analysed in detail, and the h41–h80 misses "
        "summarised, in [failure_analysis.md](failure_analysis.md).",
        "- Rebuild (no API calls): `python data/eval/build_per_question.py`. "
        "The reasons are kept in that script.",
    ]
    total = 0
    for key, title in SECTIONS:
        lines += [
            "",
            f"## {title}",
            "",
            "| ID | Question | Verdict | Reason |",
            "|---|---|---|---|",
        ]
        for qid, entry in verdicts[key].items():
            label = LABELS[entry["verdict"]]
            reason = REASONS.get(qid, "")
            lines.append(f"| {qid} | {short(questions[qid])} | {label} | {reason} |")
            total += 1
    if total != TOTAL:
        raise ValueError(f"Expected {TOTAL} rows, got {total}")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write docs/results_per_question.md."""
    verdicts = json.loads(VERDICTS.read_text("utf-8"))
    OUT.write_text(build(verdicts, load_questions()), "utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
