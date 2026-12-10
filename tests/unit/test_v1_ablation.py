import json

from data.eval.experiments.common import load_labels
from data.eval.experiments.v1_ablation import METHODS, ablation_table
from data.eval.experiments.validate import DEV_V1_RUN


def test_table_has_one_row_per_method_in_order():
    scores = {method: {"hit": 0.5, "mrr": 0.25, "n": 106} for method in METHODS}

    lines = ablation_table(scores).splitlines()

    assert len(lines) == 2 + len(METHODS)
    assert [line.split(" | ")[0].lstrip("| ") for line in lines[2:]] == list(
        METHODS.values()
    )
    assert lines[2] == "| BM25 only | 106 | 50.0% | 0.250 |"


def test_saved_run_has_every_ranking_for_every_labelled_question():
    run = json.loads(DEV_V1_RUN.read_text(encoding="utf-8"))["questions"]
    labelled = set(load_labels())

    assert labelled <= set(run)
    for qid in labelled:
        assert set(run[qid]["top6"]) == set(METHODS)
        assert all(len(run[qid]["top6"][method]) <= 6 for method in METHODS)
