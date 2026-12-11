"""Answer metrics of the held-out report: strict good vs answered without errors."""

from data.eval.heldout_report import answers, dev_answers

VERDICTS = {
    "a": "complete",
    "b": "incomplete",
    "c": "correctly_declined",
    "d": "risky",
    "e": "wrongly_declined",
    "f": "wrong",
}


def test_without_errors_counts_incomplete_answers_but_good_does_not():
    verdicts = {qid: {"verdict": v} for qid, v in VERDICTS.items()}
    cases = {
        qid: {"coverage": "none" if v.endswith("declined") and v[0] == "c" else "full"}
        for qid, v in VERDICTS.items()
    }

    result = answers("v2", cases, verdicts)

    assert (result["good"]["part"], result["good"]["whole"]) == (2, 6)
    assert result["without_errors"]["part"] == 3
    low, high = result["without_errors"]["wilson_95"]
    assert low < 0.5 < high


def test_dev_answers_uses_the_same_two_cuts():
    result = dev_answers({qid: {"verdict": v} for qid, v in VERDICTS.items()})

    assert result["questions"] == 6
    assert result["good"]["part"] == 2
    assert result["without_errors"]["part"] == 3
