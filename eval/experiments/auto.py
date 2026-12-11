"""Run every stage in order and pick each step's winner automatically.

``python -m eval.experiments.run --stage all --auto --yes``

Order: import the saved expansions (free) -> stage 1 -> stage 1 rerank
(top 5, marks the best 2) -> descriptions for the best 2 -> stage 2 on the
best of the 4 candidates (best 2, with and without descriptions, all
scored like stage 1: m3 on the top 20, top 6, cap 2) -> stage 3 on the
stage-2 winner -> stage 3b on the best stage-3 setting.

Rule at every step (``metrics.QUALITY`` and ``metrics.COST``): highest
Hit@6, then MRR@6; differences under 2 points are a tie, then fewer
context tokens. Stage 3 first picks fusion, pool, cap and twins at k = 6,
then the smallest k whose Hit@k is within 2 points of the best Hit@k for
that setting. Picks and reasons go to the scoreboard.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import chunkers, metrics, stages
from .cache import load_json, save_json
from .common import INDEX_DIR, PROJECT_ROOT

ABLATION_EXPANSIONS = PROJECT_ROOT / "eval_results" / "archive" / "ablation_all118.json"
SELECTION_K = 6
SETTING = ("fusion", "rerank", "cap", "twins")


# ================================================================
# SELECTION RULE
# ================================================================


def quality(row: dict[str, Any]) -> str:
    """A row's scores in a few words."""
    return (
        f"Hit {row['hit']:.1%}, MRR {row['mrr']:.3f}, "
        f"{row.get('context_tokens')} tokens (Coverage {row['coverage']:.1%})"
    )


def label(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    """The settings of a row that a step chooses between."""
    return ", ".join(f"{key}={row[key]}" for key in keys)


def winner(
    rows: list[dict[str, Any]], tie: float, keys: tuple[str, ...]
) -> tuple[dict[str, Any], str]:
    """The best row by the tie rule, and why it won.

    Args:
        rows: Candidate rows.
        tie: Differences smaller than this (a share, 0.02) are a tie.
        keys: The settings the step chooses between (for the reason).

    Returns:
        The winning row and a one-line reason.
    """
    ordered = metrics.pick_best(rows, tie=tie)
    best = ordered[0]
    if len(ordered) == 1:
        return best, f"only candidate: {quality(best)}"
    runner = ordered[1]
    group = metrics.leading_group(rows, tie=tie)
    if len(group) == 1:
        return best, (
            f"best quality: {quality(best)}; next best: {label(runner, keys)} "
            f"with {quality(runner)}"
        )
    tied = f"{len(group)} of {len(rows)} candidates tie within {tie * 100:g} points"
    if best.get("context_tokens") != runner.get("context_tokens"):
        reason = (
            f"fewest context tokens ({best.get('context_tokens')} vs "
            f"{runner.get('context_tokens')} for {label(runner, keys)})"
        )
    else:
        reason = f"same cost as {label(runner, keys)}, slightly higher quality"
    return best, f"{tied}; {quality(best)}; picked for {reason}"


def choose_k(
    rows: list[dict[str, Any]], setting: dict[str, Any], tie: float
) -> tuple[int, str, list[dict[str, Any]]]:
    """The smallest k whose Hit@k is within ``tie`` of the best, for a setting.

    Uses the first metric of the selection rule (``metrics.QUALITY``).

    Args:
        rows: Stage-3 rows (all k values).
        setting: The winning fusion, rerank, cap and twins.
        tie: Differences smaller than this are a tie.

    Returns:
        The chosen k, the reason, and per k its Coverage, Hit, MRR and
        context tokens.
    """
    candidates = sorted(
        (r for r in rows if all(r[key] == setting[key] for key in SETTING)),
        key=lambda r: r["top_k"],
    )
    metric = metrics.QUALITY[0]
    name = {"hit": "Hit", "mrr": "MRR", "coverage": "Coverage"}[metric]
    best = max(r[metric] for r in candidates)
    chosen = next(r for r in candidates if r[metric] >= best - tie + 1e-12)
    why = (
        f"Smallest k whose {name}@k is within {tie * 100:g} points of the best "
        f"{name}@k ({best:.1%}): k = {chosen['top_k']} with {chosen[metric]:.1%}."
    )
    table = [
        {
            "k": r["top_k"],
            "coverage": r["coverage"],
            "hit": r["hit"],
            "mrr": r["mrr"],
            "context_tokens": r.get("context_tokens"),
        }
        for r in candidates
    ]
    return chosen["top_k"], why, table


def stage3_pick(
    rows: list[dict[str, Any]], tie: float
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Stage 3 in two steps: the setting at k = 6, then k for that setting.

    Args:
        rows: All stage-3 rows.
        tie: Differences smaller than this are a tie.

    Returns:
        The full setting (with ``top_k``), the reason for the setting, and
        the k choice (setting label, k, reason, table) for the scoreboard.
    """
    at_k = [r for r in rows if r["top_k"] == SELECTION_K]
    best, why = winner(at_k, tie, SETTING)
    setting = {key: best[key] for key in SETTING}
    k, k_why, table = choose_k(rows, setting, tie)
    choice = {"setting": label(best, SETTING), "k": k, "why": k_why, "table": table}
    return {**setting, "top_k": k}, why, choice


# ================================================================
# PICKS FILE (read by the scoreboard)
# ================================================================


class Picks:
    """The automatic picks, saved for the scoreboard after every step."""

    def __init__(self, env: stages.Env, resume: bool, dry_run: bool) -> None:
        """Open the picks file; a fresh (non-resumed) run starts empty.

        Args:
            env: The environment.
            resume: Keep the picks of an earlier run.
            dry_run: Never write anything.
        """
        self._env = env
        self._dry_run = dry_run
        self.path = env.results_dir / stages.AUTO_PICKS
        self.data: dict[str, Any] = (
            load_json(self.path, {}) if (resume or dry_run) else {}
        )
        self.data.setdefault("steps", [])
        if not resume and not dry_run and self.path.exists():
            self.path.unlink()

    def record(self, step: str, picked: str, why: str) -> None:
        """Save a step's pick (replacing an earlier one) and refresh the scoreboard.

        Args:
            step: The step name.
            picked: The chosen setting.
            why: The reason.
        """
        print(f">> pick for {step}: {picked}\n   why: {why}")
        self.data["steps"] = [p for p in self.data["steps"] if p["step"] != step]
        self.data["steps"].append({"step": step, "picked": picked, "why": why})
        self._save()

    def record_k(self, choice: dict[str, Any]) -> None:
        """Save the stage-3 choice of k (with its table)."""
        print(f">> stage 3 k: {choice['k']}\n   why: {choice['why']}")
        self.data["k_choice"] = choice
        self._save()

    def _save(self) -> None:
        """Write the file and the scoreboard (not in a dry run)."""
        if not self._dry_run:
            save_json(self.path, self.data)
            stages.write_scoreboard(self._env)


# ================================================================
# STEPS (replaceable in tests)
# ================================================================


def _check_faiss() -> None:
    """Stop at the start, not after hours, if stage 3b cannot run."""
    from .ivf import _faiss

    _faiss()


def describe_stand_ins(env: stages.Env, count: int) -> list[str]:
    """Chunkings to plan descriptions for before stage 1 has picked any.

    Takes the ones with the most chunks still to describe, so the plan is
    an upper bound.

    Args:
        env: The environment.
        count: How many.

    Returns:
        Index ids.
    """
    from .describe import missing

    todo = {}
    for run in stages.stage1_runs(env):
        name = run["index"]
        strategy, size, _, _ = chunkers.parse_index_id(name)
        if strategy == "semantic" and not (INDEX_DIR / f"{name}.json").exists():
            todo[name] = int(stages.estimate_chunk_chars(name, env) / size) + 1
        else:
            todo[name] = len(missing(stages.index_chunks(name, env)))
    return sorted(todo, key=lambda name: todo[name], reverse=True)[:count]


@dataclass
class Steps:
    """The functions ``run_all`` calls, in order (tests pass fakes)."""

    import_expansions: Callable = stages.import_expansions
    stage1: Callable = stages.stage1
    stage1_rerank: Callable = stages.stage1_rerank
    stage1_describe: Callable = stages.stage1_describe
    stage2: Callable = stages.stage2
    stage3: Callable = stages.stage3
    stage3b: Callable = stages.stage3b
    check_faiss: Callable = _check_faiss
    describe_stand_ins: Callable = describe_stand_ins


def stored_rows(env: stages.Env, key: str) -> list[dict] | None:
    """The rows of an earlier run of a stage, if any (best first)."""
    data = load_json(env.results_dir / f"{stages.STAGE_FILES[key]}.json", None)
    return data["rows"] if data and data["rows"] else None


# ================================================================
# RUN ALL
# ================================================================


def run_all(
    env: stages.Env,
    dry_run: bool,
    resume: bool,
    yes: bool,
    steps: Steps | None = None,
    expansions_file: Path | None = None,
) -> None:
    """Run every stage in order, picking each winner automatically.

    Args:
        env: The environment.
        dry_run: Print the whole plan with the total cost and time; no calls.
            Steps whose input is not known yet are planned with stand-ins.
        resume: Continue after a failed or stopped run (finished runs and
            earlier picks are kept).
        yes: Allow paid steps; without it the first paid step stops the run.
        steps: The stage functions (tests pass fakes).
        expansions_file: Saved expansions to import first (free).

    Raises:
        Exception: Whatever a step raised, after saying how to resume.
    """
    steps = steps or Steps()
    expansions_file = expansions_file or ABLATION_EXPANSIONS
    tie = env.grid["tie_points"] / 100
    flags = {"dry_run": dry_run, "resume": resume, "yes": yes}
    picks = Picks(env, resume, dry_run)
    bills: list[stages.Bill] = []
    stand_ins: list[str] = []  # planned inputs; picks stop once one is used

    if dry_run:
        try:
            steps.check_faiss()
        except SystemExit as error:
            print(f"WARNING: {error}")
    else:
        steps.check_faiss()

    def step(name: str, key: str, function: Callable, *args: object) -> list | None:
        print(f"\n######## {name}")
        try:
            result = function(env, *args, **flags)
        except stages.NeedsApproval:
            raise
        except Exception:
            print(
                f"\nStep '{name}' failed. Fix the cause, then continue from this "
                "step with: python -m eval.experiments.run --stage all "
                "--auto --yes --resume"
            )
            raise
        if isinstance(result, stages.Bill):
            bills.append(result)
        return result if isinstance(result, list) else stored_rows(env, key)

    # 0. Expansions: reuse the ablation's (free); missing ones are generated once.
    print("######## 0: expansions")
    if expansions_file.exists():
        count = steps.import_expansions(expansions_file, env)
        print(f"imported {count} expansions from {expansions_file} (free)")
    else:
        print(f"{expansions_file} not found: expansions will be generated (paid)")

    # 1. Chunking.
    stage1_rows = rows = step("1: chunking", "1", steps.stage1)
    if rows:
        best, why = winner(rows, tie, ("index",))
        picks.record("1: chunking", best["index"], why)

    # 1 rerank: top 5 with the reranker; the best 2 are marked as selected.
    rerank_rows = step("1 rerank: top chunkings", "1-rerank", steps.stage1_rerank)
    count = env.grid["stage1"]["rerank_select"]
    selected = [r for r in rerank_rows or [] if r.get("selected")]
    if selected:
        names = [r["index"] for r in selected]
        picks.record(
            f"1 rerank: best {count}",
            ", ".join(names),
            f"top {count} of {len(rerank_rows)} by the rule: "
            + "; ".join(f"{r['index']} ({quality(r)})" for r in selected),
        )
    else:
        names = steps.describe_stand_ins(env, count)
        stand_ins.append(
            f"descriptions for {names} (the chunkings with the most chunks to "
            "describe: an upper bound)"
        )

    # 1 describe: the best 2 with descriptions.
    describe_rows = step(
        "1 describe: best chunkings", "1-describe", steps.stage1_describe, names
    )

    # 2. Index: the best 2 with and without descriptions, all scored like stage 1.
    retrieval = env.grid["stage1"]["retrieval"]
    candidates = stages.describe_candidates(
        stage1_rows or [],
        describe_rows or [],
        names,
        {
            "model": env.grid["stage1"]["embedding_model"],
            "query_form": env.grid["stage1"]["query_form"],
            **retrieval,
        },
    )
    if not stand_ins and describe_rows:
        best, why = winner(candidates, tie, ("index",))
        index = best["index"]
        picks.record(
            f"2: index ({len(candidates)} candidates, pool {retrieval['rerank']})",
            index,
            why,
        )
    else:
        index = f"{names[0]}-desc"
        stand_ins.append(f"stage 2 index {index}")

    # 2. Embedding model and query form.
    rows = step("2: embedding models", "2", steps.stage2, [index])
    if rows and not stand_ins:
        best, why = winner(rows, tie, ("model", "query_form"))
        model, form = best["model"], best["query_form"]
        picks.record("2: model and query form", f"{model}, {form}", why)
    else:
        models = env.grid["stage2"]["models"]
        model = max(models, key=lambda m: float(env.grid["prices"].get(m, 0.0)))
        form = "english"
        stand_ins.append(f"stage 3/3b model {model} (the most expensive), {form}")

    # 3. Retrieval grid: setting at k = 6, then k.
    rows = step("3: retrieval grid", "3", steps.stage3, index, model, form)
    if rows and not stand_ins:
        setting, why, choice = stage3_pick(rows, tie)
        picks.record(f"3: setting at k = {SELECTION_K}", choice["setting"], why)
        picks.record_k(choice)
    else:
        setting = dict(env.grid["stage1"]["retrieval"])
        stand_ins.append(f"stage 3b setting {setting}")

    # 3b. IVF for the winning setting.
    rows = step("3b: IVF", "3b", steps.stage3b, index, model, form, setting)
    if rows and not stand_ins:
        best, why = winner(rows, tie, ("nlist", "nprobe"))
        picks.record("3b: dense search", label(best, ("nlist", "nprobe")), why)

    if dry_run:
        total = stages.Bill.combine(bills)
        print("\n######## Whole plan (--stage all): shared work counted once")
        print(total.report())
        if stand_ins:
            print("Planned with stand-ins (the real picks are made while it runs):")
            for note in stand_ins:
                print(f"  - {note}")
    else:
        print(f"\nDone. Picks and reasons: {env.results_dir / 'scoreboard.md'}")
