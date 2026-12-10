"""What produced a result: the code version and the models the API served.

Result files store ``run_info()`` in their settings, so a number can be traced
back to a commit and to the exact model snapshots that answered. The OpenAI
API resolves a model alias (e.g. ``gpt-4.1-mini``) to a dated snapshot and
returns its name in every response; call sites report it with
``record_served_model``.
"""

import subprocess
from functools import lru_cache
from pathlib import Path

from .usage import usage_totals

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_served: dict[str, set[str]] = {}


@lru_cache(maxsize=1)
def code_version() -> dict[str, str | bool | None]:
    """The git commit of the working tree and whether it has changes.

    Computed once per process, at the first call, so a run records the code
    it started with.

    Returns:
        ``git_commit`` (the full HEAD hash) and ``git_dirty`` (True if there
        are uncommitted changes, untracked files included). Both are None
        when git or the repository is not available (e.g. in the Docker
        image).
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": bool(status.strip())}


def record_served_model(requested: str, served: object) -> None:
    """Remember which model the API actually used for a requested model.

    Args:
        requested: The model name sent in the request.
        served: The ``model`` field of the response; ignored unless a
            non-empty string.
    """
    if isinstance(served, str) and served:
        _served.setdefault(requested, set()).add(served)


def served_models() -> dict[str, list[str]]:
    """The served model names seen so far in this process, by requested name."""
    return {name: sorted(served) for name, served in sorted(_served.items())}


def run_info() -> dict:
    """The provenance block for a result file's settings.

    Returns:
        ``git_commit``, ``git_dirty``, ``served_models`` (requested model →
        the snapshot names the API returned; empty if no API call was made)
        and ``token_usage`` (tokens and cost per step so far, from
        ``usage.usage_totals``).
    """
    return {
        **code_version(),
        "served_models": served_models(),
        "token_usage": usage_totals(),
    }
