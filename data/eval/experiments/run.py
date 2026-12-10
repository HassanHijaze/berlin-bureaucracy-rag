"""Command line for the retrieval experiments.

The exact commands, in order, are in README.md in this folder. Every stage
supports ``--dry-run`` (plan, cost and time only) and ``--resume`` (skip
finished runs); paid steps need ``--yes``.
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from .auto import run_all
from .stages import (
    Env,
    NeedsApproval,
    import_expansions,
    make_env,
    smoke,
    stage1,
    stage1_describe,
    stage1_rerank,
    stage2,
    stage3,
    stage3b,
)
from .validate import validate

STAGES = ("smoke", "expansions", "1", "2", "3", "3b", "all", "validate")


def parse(args: list[str]) -> argparse.Namespace:
    """Parse the command line.

    Args:
        args: The arguments without the program name.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(prog="python -m data.eval.experiments.run")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument(
        "--dry-run", action="store_true", help="plan, cost, time; no calls"
    )
    parser.add_argument("--resume", action="store_true", help="skip finished runs")
    parser.add_argument("--yes", action="store_true", help="allow paid API steps")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="cache only: no API calls; a missing value stops the run",
    )
    parser.add_argument(
        "--auto", action="store_true", help="--stage all: pick each winner itself"
    )
    parser.add_argument(
        "--rerank", action="store_true", help="stage 1: rerank the top 5"
    )
    parser.add_argument(
        "--describe", nargs="+", default=[], help="stage 1: add descriptions"
    )
    parser.add_argument("--index", nargs="+", default=[], help="index id(s)")
    parser.add_argument("--model")
    parser.add_argument("--query-form", choices=("english", "original"))
    parser.add_argument("--fusion")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--cap", type=int)
    parser.add_argument("--twins", choices=("keep", "one"))
    parser.add_argument(
        "--pool", type=int, help="stage 3b: reranker pool (0 = none; default stage 1's)"
    )
    parser.add_argument("--import-expansions", type=Path, help="free: reuse saved ones")
    return parser.parse_args(args)


def _need(options: argparse.Namespace, *names: str) -> None:
    """Stop with a message if required options are missing."""
    missing = [n for n in names if getattr(options, n.replace("-", "_")) in (None, [])]
    if missing:
        raise SystemExit(
            f"--stage {options.stage} needs: " + ", ".join(f"--{n}" for n in missing)
        )


def main(args: list[str], env_factory: Callable[[bool], Env] = make_env) -> int:
    """Run one stage.

    Args:
        args: Command-line arguments.
        env_factory: Builds the environment (tests pass fakes).

    Returns:
        0 on success, 2 if paid steps need --yes.
    """
    options = parse(args)
    env = env_factory(options.stage == "smoke" or options.offline)
    flags = {"dry_run": options.dry_run, "resume": options.resume, "yes": options.yes}
    try:
        if options.stage == "all":
            if not options.auto:
                raise SystemExit("--stage all needs --auto (it picks every winner).")
            run_all(env, **flags)
        elif options.stage == "validate":
            validate(env, options.dry_run, options.yes)
        elif options.stage == "smoke":
            smoke(env, options.dry_run)
        elif options.stage == "expansions":
            _need(options, "import-expansions")
            count = import_expansions(options.import_expansions, env)
            print(f"imported {count} expansions")
        elif options.stage == "1" and options.describe:
            stage1_describe(
                env,
                options.describe,
                **flags,
                model=options.model,
                form=options.query_form,
            )
        elif options.stage == "1" and options.rerank:
            stage1_rerank(env, **flags)
        elif options.stage == "1":
            stage1(env, **flags)
        elif options.stage == "2":
            _need(options, "index")
            stage2(env, options.index, **flags)
        elif options.stage == "3":
            _need(options, "index", "model", "query-form")
            stage3(env, options.index[0], options.model, options.query_form, **flags)
        else:
            _need(options, "index", "model", "query-form")
            # Defaults: the stage-1 scoring (hybrid 70/30, m3 on the top 20,
            # top 6, cap 2); pass the stage-3 winner's values to override.
            default = env.grid["stage1"]["retrieval"]
            setting = {
                "fusion": options.fusion or default["fusion"],
                "rerank": default["rerank"] if options.pool is None else options.pool,
                "top_k": options.top_k or default["top_k"],
                "cap": options.cap or default["cap"],
                "twins": options.twins or default["twins"],
            }
            stage3b(
                env,
                options.index[0],
                options.model,
                options.query_form,
                setting,
                **flags,
            )
    except NeedsApproval as error:
        print(f"\nSTOPPED: {error}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
