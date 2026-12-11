"""Chunking strategies for stage 1: section-first (live), fixed-size, semantic.

Every strategy returns chunks like the live corpus: ``text`` starts with
``[filename]`` and ``[heading]`` lines (headings on), plus ``source`` and
``index``. ``size`` and ``overlap`` count characters of the chunk body, as
in the live chunker; the two heading lines come on top.
"""

import re
from collections.abc import Callable

import numpy as np

from berlin_rag.config import MIN_CHUNK
from berlin_rag.corpus.chunking import (
    BLANK_LINE,
    BLANK_LINE_OR_NOTE,
    LINE_BREAK,
    LIST_ITEM_OR_BLANK_LINE,
    MARKDOWN_OR_BERLIN_HEADING,
    PARAGRAPH_MARKER,
    SENTENCE_END,
    SENTENCE_IN_LINE,
    WORD_GAP,
    add_headings,
    chunk_sections,
    cut_at,
    overlap_tail,
    split_to_size,
)

STRATEGIES = ("section", "fixed", "semantic")


def index_id(strategy: str, size: int, overlap: int, descriptions: bool = False) -> str:
    """Name of a chunking, e.g. ``section-750-150`` or ``section-750-150-desc``.

    Args:
        strategy: One of ``STRATEGIES``.
        size: Maximum body size in characters.
        overlap: Overlap in characters.
        descriptions: Whether chunks carry contextual descriptions.

    Returns:
        The index id.
    """
    return f"{strategy}-{size}-{overlap}" + ("-desc" if descriptions else "")


def parse_index_id(name: str) -> tuple[str, int, int, bool]:
    """Split an index id into its settings.

    Args:
        name: E.g. ``fixed-1000-150-desc``.

    Returns:
        (strategy, size, overlap, descriptions).
    """
    parts = name.split("-")
    return parts[0], int(parts[1]), int(parts[2]), parts[-1] == "desc"


def _finish(pieces: list[tuple[str, str]], documents: list[dict], size: int) -> list:
    """Merge tiny pieces into their neighbour, number them and add headings.

    Args:
        pieces: (source, body) in corpus order.
        documents: The corpus documents (for the heading lines).
        size: Maximum body size; a merge must stay within it.

    Returns:
        The chunks.
    """
    chunks: list[dict] = []
    for source, body in pieces:
        text = f"[{source}]\n{body}"
        can_merge = (
            chunks
            and len(text) < MIN_CHUNK
            and chunks[-1]["source"] == source
            and len(chunks[-1]["text"]) + 1 + len(text) <= size
        )
        if can_merge:
            chunks[-1]["text"] += "\n" + text
        else:
            chunks.append({"text": text, "source": source})
    counts: dict[str, int] = {}
    for chunk in chunks:
        chunk["index"] = counts.get(chunk["source"], 0)
        counts[chunk["source"]] = chunk["index"] + 1
    return add_headings(chunks, documents)


def section_first(documents: list[dict], size: int, overlap: int) -> list[dict]:
    """The live chunker with a free size and overlap.

    Statutes split at paragraph markers, VAB files at their numbered
    headings, Berlin pages at their section headings; long sections are
    split at finer boundaries with a sentence overlap.

    Args:
        documents: Corpus documents with ``name`` and ``text``.
        size: Maximum chunk size in characters.
        overlap: Maximum overlap between consecutive chunks of a section.

    Returns:
        The chunks.
    """
    pieces = []
    for document in documents:
        name, text = document["name"], document["text"]
        vab = re.match(r"vab_a(\d+)", name)
        if name.endswith(".md"):
            sections = [(p, None) for p in cut_at(text, MARKDOWN_OR_BERLIN_HEADING)]
            levels = [BLANK_LINE, SENTENCE_END, SENTENCE_IN_LINE, LINE_BREAK, WORD_GAP]
            parts = chunk_sections(sections, levels, size, overlap) or [text]
        elif vab:
            number = vab.group(1)
            heading = re.compile(rf"\n(?={number}[a-z]?\.(?:\s?\d|\s|$))")
            sections = []
            for part in cut_at(text, heading):
                first_line = part.strip().split("\n", 1)[0]
                is_heading = re.match(rf"{number}[a-z]?\.", first_line)
                sections.append((part, first_line if is_heading else None))
            levels = [
                BLANK_LINE_OR_NOTE,
                SENTENCE_END,
                SENTENCE_IN_LINE,
                LINE_BREAK,
                WORD_GAP,
            ]
            parts = chunk_sections(sections, levels, size, overlap)
        else:
            levels = [
                PARAGRAPH_MARKER,
                LIST_ITEM_OR_BLANK_LINE,
                SENTENCE_END,
                SENTENCE_IN_LINE,
                LINE_BREAK,
                WORD_GAP,
            ]
            header = text.split("\n", 1)[0]
            parts = chunk_sections([(text, header)], levels, size, overlap)
        pieces.extend((name, part) for part in parts)
    return _finish(pieces, documents, size)


def fixed_size(documents: list[dict], size: int, overlap: int) -> list[dict]:
    """Fixed-size character windows, the classic baseline.

    Windows start every ``size - overlap`` characters and may cut words
    and sentences; that is the point of the baseline.

    Args:
        documents: Corpus documents.
        size: Window size in characters.
        overlap: Characters shared by consecutive windows.

    Returns:
        The chunks.
    """
    step = max(1, size - overlap)
    pieces = []
    for document in documents:
        text = document["text"]
        for start in range(0, len(text), step):
            window = text[start : start + size]
            if window.strip():
                pieces.append((document["name"], window.strip()))
            if start + size >= len(text):
                break
    return _finish(pieces, documents, size)


def sentences(text: str, size: int) -> list[str]:
    """Split a document into sentence-like units for semantic chunking.

    Args:
        text: The document text.
        size: Units longer than this are split further at lines and words.

    Returns:
        Non-empty units in order.
    """
    units = [text]
    for pattern in (BLANK_LINE, SENTENCE_END, SENTENCE_IN_LINE):
        units = [piece for unit in units for piece in cut_at(unit, pattern)]
    output = []
    for unit in units:
        for piece in split_to_size(unit, [LINE_BREAK, WORD_GAP], size):
            if piece.strip():
                output.append(piece.strip())
    return output


def semantic(
    documents: list[dict],
    size: int,
    overlap: int,
    embed: Callable[[list[str]], np.ndarray],
    percentile: float = 25,
) -> list[dict]:
    """Semantic chunking: cut where neighbouring sentences drift apart.

    Sentences are embedded; a chunk ends where the similarity to the next
    sentence falls below the document's ``percentile`` of neighbour
    similarities (once the chunk has a third of ``size``), or when the next
    sentence would not fit. Consecutive chunks share up to ``overlap``
    characters of trailing sentences.

    Args:
        documents: Corpus documents.
        size: Maximum chunk size in characters.
        overlap: Overlap in characters.
        embed: Sentence embedding function (cached).
        percentile: Breakpoint percentile of neighbour similarities.

    Returns:
        The chunks.
    """
    budget = max(1, size - overlap)
    pieces = []
    for document in documents:
        units = sentences(document["text"], budget)
        if not units:
            continue
        vectors = np.asarray(embed(units), dtype=float)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
        similarity = np.sum(vectors[:-1] * vectors[1:], axis=1)
        threshold = np.percentile(similarity, percentile) if len(similarity) else 0
        current = units[0]
        bodies = []
        for i, unit in enumerate(units[1:]):
            drift = similarity[i] < threshold and len(current) >= size / 3
            if len(current) + 1 + len(unit) > budget or drift:
                bodies.append(current)
                current = unit
            else:
                current += "\n" + unit
        bodies.append(current)
        for i, body in enumerate(bodies):
            tail = overlap_tail(bodies[i - 1], overlap) if i and overlap else ""
            pieces.append((document["name"], f"{tail}\n{body}" if tail else body))
    return _finish(pieces, documents, size)


def semantic_units(documents: list[dict], size: int, overlap: int) -> list[str]:
    """All sentence units semantic chunking would embed (for cost estimates).

    Args:
        documents: Corpus documents.
        size: Maximum chunk size.
        overlap: Overlap in characters.

    Returns:
        The units.
    """
    budget = max(1, size - overlap)
    return [unit for d in documents for unit in sentences(d["text"], budget)]
