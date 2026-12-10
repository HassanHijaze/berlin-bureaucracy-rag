"""Read statutes and Berlin pages from the corpus folder and turn them into chunks."""

import logging
import re
from pathlib import Path

from ..config import (
    CHUNK_DESCRIPTIONS,
    CHUNK_DESCRIPTIONS_FILE,
    CORPUS_DIR,
    LEGAL_DIRECTORIES,
)
from .chunking import add_headings, chunk_berlin, chunk_legal, chunk_vab, merge_small
from .descriptions import add_search_text, load_descriptions

logger = logging.getLogger(__name__)


def document_paths(
    corpus_dir: Path = CORPUS_DIR,
    legal_directories: list[str] = LEGAL_DIRECTORIES,
) -> list[Path]:
    """The corpus source files, in load order.

    Args:
        corpus_dir: Folder with the Berlin .md pages and the statute subfolders.
        legal_directories: Names of the subfolders that hold statute .txt files.

    Returns:
        Statute .txt files first, in folder order, then Berlin .md pages,
        each group sorted by name. A missing statute folder is skipped with
        a warning.
    """
    paths = []

    for directory_name in legal_directories:
        directory = corpus_dir / directory_name
        if not directory.exists():
            logger.warning("Directory not found: %s", directory)
            continue
        paths.extend(sorted(directory.glob("*.txt")))

    paths.extend(sorted(corpus_dir.glob("*.md")))
    return paths


def load_documents(
    corpus_dir: Path = CORPUS_DIR,
    legal_directories: list[str] = LEGAL_DIRECTORIES,
) -> list[dict]:
    """Load statute .txt files and Berlin .md pages from the corpus folder.

    Args:
        corpus_dir: Folder with the Berlin .md pages and the statute subfolders.
        legal_directories: Names of the subfolders that hold statute .txt files.

    Returns:
        Documents with ``name`` (the filename) and ``text`` fields: statutes
        first, in folder order, then Berlin pages, each group sorted by name.
        A missing statute folder is skipped with a warning.
    """
    return [
        {"name": path.name, "text": path.read_text(encoding="utf-8")}
        for path in document_paths(corpus_dir, legal_directories)
    ]


def build_corpus(
    corpus_dir: Path = CORPUS_DIR,
    descriptions_file: Path | None = (
        CHUNK_DESCRIPTIONS_FILE if CHUNK_DESCRIPTIONS else None
    ),
) -> tuple[list[dict], list[dict]]:
    """Load all documents and split them into source-aware chunks.

    Berlin pages (.md) are split at their section headings, VAB files at
    their numbered headings, statutes (.txt) at their paragraph markers.
    Each chunk starts with its filename in brackets so the model can cite it,
    then its heading (document and section title) in brackets.
    Chunks with a stored context description also get a ``search_text``
    (description + text), which retrieval uses instead of ``text``.

    Args:
        corpus_dir: Folder with the Berlin .md pages and the statute subfolders.
        descriptions_file: JSON file with the chunk descriptions, or None for
            no descriptions (the default when ``CHUNK_DESCRIPTIONS`` is off).

    Returns:
        The loaded documents and the chunks, each chunk with ``text``,
        ``source`` and ``index`` fields, and ``search_text`` when described.
    """
    documents = load_documents(corpus_dir)
    chunks = []

    for document in documents:
        name = document["name"]
        text = document["text"]

        vab = re.match(r"vab_a(\d+)", name)
        if name.endswith(".md"):
            parts = chunk_berlin(text)
        elif vab:
            parts = chunk_vab(text, section_number=vab.group(1))
        else:
            parts = chunk_legal(text)

        for index, part in enumerate(parts):
            chunks.append({"text": f"[{name}]\n{part}", "source": name, "index": index})

    chunks = add_headings(merge_small(chunks), documents)
    if descriptions_file is None:
        return documents, chunks
    return documents, add_search_text(chunks, load_descriptions(descriptions_file))
