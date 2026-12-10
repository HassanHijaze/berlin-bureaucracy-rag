"""Source-aware chunking for German statutes and Berlin administrative pages."""

import re

from ..config import CHUNK_OVERLAP, LAW_NAMES, MAX_CHUNK, MIN_CHUNK, PAGE_TITLES

BERLIN_HEADINGS = [
    "Verfahrensablauf",
    "Voraussetzungen",
    "Erforderliche Unterlagen",
    "Formulare",
    "Gebühren",
    "Rechtsgrundlagen",
    "Durchschnittliche Bearbeitungszeit",
    "Weiterführende Informationen",
]

# Split points, from coarse to fine. Each pattern's match end is a cut position.
PARAGRAPH_MARKER = re.compile(r"\n(?=\(\d+[a-z]?\))")
LIST_ITEM_OR_BLANK_LINE = re.compile(r"\n(?=\d+[a-z]?\.\s)|\n[ \t]*\n")
BLANK_LINE_OR_NOTE = re.compile(r"\n[ \t]*\n|\n(?=(?:Merke|Beachte):)")
BLANK_LINE = re.compile(r"\n[ \t]*\n")
SENTENCE_END = re.compile(r"[.:;][ \t]*\n")
# A sentence end inside a line: lowercase letter or ")" before the period and
# an uppercase start after it, so "Abs. 1" or "z.B. anhand" are not split.
SENTENCE_IN_LINE = re.compile(r"(?<=[a-zäöüß)])[.!?] +(?=[A-ZÄÖÜ„\"(])")
LINE_BREAK = re.compile(r"\n")
WORD_GAP = re.compile(r" +")

MARKDOWN_OR_BERLIN_HEADING = re.compile(
    r"\n(?=#{1,6} |(?:"
    + "|".join(re.escape(heading) for heading in BERLIN_HEADINGS)
    + r"))"
)

MAX_HEADING_PREFIX = 80

# Chunk headings: statute titles, paragraph list intros, VAB and page sections.
GERMAN_SECTION_TITLE = re.compile(r"(§\s*\d+[a-z]?)\s+(.+)")
ENGLISH_SECTION_NUMBER = re.compile(r"Section\s+\d+[a-z]?$")
PARAGRAPH_START = re.compile(r"^\(\d+[a-z]?\)", re.MULTILINE)
LIST_ITEM_START = re.compile(r"^\d+[a-z]?\.(?:\s|$)", re.MULTILINE)
MARKDOWN_HEADING_LINE = re.compile(r"^#{1,6} +(.+)$", re.MULTILINE)
BERLIN_HEADING_LINE = re.compile(
    r"^(" + "|".join(re.escape(heading) for heading in BERLIN_HEADINGS) + r")\b.*$",
    re.MULTILINE,
)
OLD_HEADING_PREFIX = re.compile(r"\[[^\]\n]*\]\n")
MAX_LEAD_IN = 80
PROBE_WORDS = 12


def cut_at(text: str, pattern: re.Pattern) -> list[str]:
    """Cut text at every match end of a pattern, losing no characters.

    Args:
        text: The text to cut.
        pattern: Split points; each match end becomes a cut position.

    Returns:
        The consecutive pieces; joined, they give back the text.
    """
    cuts = [match.end() for match in pattern.finditer(text)]
    bounds = [0, *[cut for cut in cuts if 0 < cut < len(text)], len(text)]
    return [
        text[start:end]
        for start, end in zip(bounds, bounds[1:], strict=False)
        if start < end
    ]


def split_to_size(text: str, levels: list[re.Pattern], max_size: int) -> list[str]:
    """Split text at the coarsest boundary that keeps pieces within ``max_size``.

    Pieces from the first level are packed together while they fit; a piece
    that is still too long is split at the next, finer level. Only when no
    level is left is a piece cut by characters (a single word longer than
    ``max_size``).

    Args:
        text: The text to split.
        levels: Split patterns, coarse to fine.
        max_size: Maximum length of each piece, in characters.

    Returns:
        The pieces in order, with their original whitespace.
    """
    if len(text) <= max_size:
        return [text]
    if not levels:
        return [
            text[start : start + max_size] for start in range(0, len(text), max_size)
        ]

    pieces = []
    current = ""

    for part in cut_at(text, levels[0]):
        if len(current) + len(part) <= max_size:
            current += part
            continue
        if len(part) > max_size and len(current.strip()) < MIN_CHUNK:
            # Keep a short lead-in (e.g. a title line) with the text it introduces.
            part, current = current + part, ""
        if current:
            pieces.append(current)
        if len(part) <= max_size:
            current = part
        else:
            sub_pieces = split_to_size(part, levels[1:], max_size)
            pieces.extend(sub_pieces[:-1])
            current = sub_pieces[-1]

    if current:
        pieces.append(current)

    return pieces


def overlap_tail(text: str, size: int = CHUNK_OVERLAP) -> str:
    """Return the end of a chunk to repeat at the start of the next one.

    The tail starts at a sentence end (at a line end or inside a line) if
    possible, otherwise at a line break, so it never begins mid-word.

    Args:
        text: The previous chunk.
        size: Maximum length of the tail, in characters.

    Returns:
        The last complete sentences (or lines) of at most ``size``
        characters, or an empty string if none fit.
    """
    text = text.strip()

    for patterns in ((SENTENCE_END, SENTENCE_IN_LINE), (LINE_BREAK,)):
        starts = [
            match.end()
            for pattern in patterns
            for match in pattern.finditer(text)
            if len(text) - match.end() <= size
        ]
        if starts:
            return text[min(starts) :].strip()

    return ""


def heading_prefix(heading: str | None) -> str:
    r"""Format a section heading as a bracketed first line for later chunks.

    Args:
        heading: The section heading, or None for no prefix.

    Returns:
        ``"[heading]\\n"``, shortened at a word boundary if the heading is
        long, or an empty string.
    """
    if not heading:
        return ""

    heading = heading.strip()
    if len(heading) > MAX_HEADING_PREFIX:
        heading = heading[:MAX_HEADING_PREFIX].rsplit(" ", 1)[0] + " …"

    return f"[{heading}]\n"


def chunk_sections(
    sections: list[tuple[str, str | None]],
    levels: list[re.Pattern],
    max_size: int = MAX_CHUNK,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Turn sections into chunks: pack small sections, split long ones.

    Whole sections are packed together while they fit. A section longer
    than ``max_size`` is split with ``split_to_size``; every chunk after its
    first starts with the section heading in brackets and the last
    sentences of the previous chunk. There is no overlap across sections.

    Args:
        sections: ``(text, heading)`` pairs in order; heading may be None.
        levels: Split patterns used inside a long section, coarse to fine.
        max_size: Maximum chunk length, including prefix and overlap.
        overlap: Maximum overlap between consecutive chunks of a section.

    Returns:
        The chunk texts in order, without surrounding whitespace.
    """
    chunks = []
    current = ""

    for text, heading in sections:
        if len(current) + len(text) <= max_size:
            current += text
            continue
        if current.strip():
            chunks.append(current.strip())
        current = ""

        if len(text) <= max_size:
            current = text
            continue

        prefix = heading_prefix(heading)
        budget = max_size - len(prefix) - overlap - 1
        pieces = [
            piece.strip()
            for piece in split_to_size(text, levels, budget)
            if piece.strip()
        ]
        chunks.append(pieces[0])
        for previous, piece in zip(pieces, pieces[1:], strict=False):
            tail = overlap_tail(previous, overlap)
            chunks.append(prefix + (f"{tail}\n" if tail else "") + piece)

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_legal(text: str, max_size: int = MAX_CHUNK) -> list[str]:
    """Split a statute at paragraph markers like (1), (2), keeping the header.

    Paragraphs are packed while they fit; longer paragraphs are split at
    list items, sentence ends, line breaks and finally words. Every chunk
    after the first starts with the statute's first line in brackets, so a
    chunk still says which section it belongs to, and repeats the last
    sentences of the previous chunk.

    Args:
        text: The statute section, with its title on the first line.
        max_size: Maximum length of each chunk, in characters.

    Returns:
        The chunks in order.
    """
    header = text.split("\n", 1)[0]
    levels = [
        PARAGRAPH_MARKER,
        LIST_ITEM_OR_BLANK_LINE,
        SENTENCE_END,
        SENTENCE_IN_LINE,
        LINE_BREAK,
        WORD_GAP,
    ]
    return chunk_sections([(text, header)], levels, max_size=max_size)


def chunk_vab(text: str, section_number: str, max_size: int = MAX_CHUNK) -> list[str]:
    """Split a VAB section file at its numbered headings like ``16b.4.1.4``.

    Inside a long section the text is split at blank lines and "Merke:" or
    "Beachte:" notes, then sentence ends, line breaks and words. Later
    chunks of a section start with its heading in brackets.

    Args:
        text: The VAB file content.
        section_number: The number of the commented section, e.g. "16" for
            ``vab_a16b.txt``; heading lines start with it (``16b.2.1.``).
        max_size: Maximum length of each chunk, in characters.

    Returns:
        The chunks in order.
    """
    heading = re.compile(rf"\n(?={section_number}[a-z]?\.(?:\s?\d|\s|$))")
    sections = []
    for part in cut_at(text, heading):
        first_line = part.strip().split("\n", 1)[0]
        is_heading = re.match(rf"{section_number}[a-z]?\.", first_line)
        sections.append((part, first_line if is_heading else None))

    levels = [BLANK_LINE_OR_NOTE, SENTENCE_END, SENTENCE_IN_LINE, LINE_BREAK, WORD_GAP]
    return chunk_sections(sections, levels, max_size=max_size)


def chunk_berlin(text: str, max_size: int = MAX_CHUNK) -> list[str]:
    """Split a Berlin page at its section headings (Markdown or ServicePortal).

    Sections are packed while they fit; longer sections are split at blank
    lines, sentence ends, line breaks and finally words, with overlap.

    Args:
        text: The page content.
        max_size: Maximum length of each chunk, in characters.

    Returns:
        The chunks in order.
    """
    sections = [(part, None) for part in cut_at(text, MARKDOWN_OR_BERLIN_HEADING)]
    levels = [BLANK_LINE, SENTENCE_END, SENTENCE_IN_LINE, LINE_BREAK, WORD_GAP]
    return chunk_sections(sections, levels, max_size=max_size) or [text]


def shorten(text: str, max_length: int = MAX_LEAD_IN) -> str:
    """Collapse whitespace and cut at a word boundary if longer than max_length.

    Args:
        text: The text to shorten.
        max_length: Maximum length before " …" is added.

    Returns:
        The single-line, possibly shortened text.
    """
    text = " ".join(text.split())
    if len(text) > max_length:
        text = text[:max_length].rsplit(" ", 1)[0] + " …"
    return text


def statute_title(name: str, text: str) -> str:
    """Build a statute's title with its law name.

    E.g. "§ 6 SGB V Versicherungsfreiheit" for ``sgb_de_6.txt``.

    Args:
        name: The filename, e.g. ``sgb_de_6.txt``; its prefix gives the law.
        text: The statute text; its first lines hold the section title.

    Returns:
        The title, or the first non-empty line if it has an unknown form.
    """
    law = LAW_NAMES.get(name.split("_", 1)[0], "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return name

    german = GERMAN_SECTION_TITLE.match(lines[0])
    if german:
        return " ".join(
            part for part in (german.group(1), law, german.group(2)) if part
        )
    if ENGLISH_SECTION_NUMBER.match(lines[0]) and len(lines) > 1:
        return " ".join(part for part in (lines[0], law) if part) + f" – {lines[1]}"
    return lines[0]


def list_lead_in(text: str, offset: int) -> str:
    """The intro of the numbered list a chunk starts in.

    E.g. "(1) Versicherungsfrei sind:" for a chunk inside that list.

    Args:
        text: The statute text.
        offset: Where the chunk starts in the text.

    Returns:
        The paragraph's text before its first list item, shortened, if the
        chunk starts after that list item; otherwise an empty string.
    """
    paragraph_starts = [
        m.start() for m in PARAGRAPH_START.finditer(text) if m.start() <= offset
    ]
    start = paragraph_starts[-1] if paragraph_starts else 0
    if start == offset:
        return ""

    first_item = LIST_ITEM_START.search(text, start)
    # Only a chunk that starts at or after the first list item needs the intro.
    if not first_item or not start < first_item.start() <= offset:
        return ""

    intro = text[start : first_item.start()].strip()
    if not paragraph_starts:
        # No paragraph markers: the intro follows the title lines.
        intro = intro.split("\n")[-1].strip()
    if not intro or len(intro) > 2 * MAX_LEAD_IN:
        return ""
    intro = shorten(intro)
    return intro if intro.endswith((":", "…")) else f"{intro}:"


def last_heading_line(pattern: re.Pattern, text: str, offset: int) -> str:
    """The last heading line matching a pattern that starts at or before offset.

    Args:
        pattern: Heading-line pattern; group 1 (if any) is the heading text.
        text: The document text.
        offset: Where the chunk starts in the text.

    Returns:
        The heading, shortened, or an empty string if there is none.
    """
    matches = list(pattern.finditer(text, 0, len(text)))
    before = [match for match in matches if match.start() <= offset]
    if not before:
        return ""
    match = before[-1]
    return shorten(match.group(1) if pattern.groups else match.group(0))


def chunk_heading(name: str, text: str, offset: int) -> str:
    """The heading line for a chunk: document title and section title.

    Args:
        name: The document's filename.
        text: The document text.
        offset: Where the chunk starts in the text.

    Returns:
        E.g. "§ 6 SGB V Versicherungsfreiheit – (1) Versicherungsfrei sind:",
        "VAB A.16b (§ 16b AufenthG) – 16b.0.1. örtliche Zuständigkeit" or
        "LEA Berlin: Studium – Voraussetzungen".
    """
    vab = re.match(r"vab_a(\d+[a-z]?)", name)
    if name.endswith(".md"):
        title = PAGE_TITLES.get(name, name.removesuffix(".md"))
        section = last_heading_line(
            MARKDOWN_HEADING_LINE, text, offset
        ) or last_heading_line(BERLIN_HEADING_LINE, text, offset)
        if section and section != title:
            return f"{title} – {section}"
        return title
    if vab:
        number = re.match(r"\d+", vab.group(1)).group(0)
        heading = re.compile(rf"^{number}[a-z]?\.(?:\s?\d|\s|$).*$", re.MULTILINE)
        section = last_heading_line(heading, text, offset)
        title = f"VAB A.{vab.group(1)} (§ {vab.group(1)} AufenthG)"
        return f"{title} – {section}" if section else title

    title = statute_title(name, text)
    lead_in = list_lead_in(text, offset)
    return f"{title} – {lead_in}" if lead_in else title


def body_offset(text: str, body: str, start: int) -> int:
    """Find where a chunk's body starts in its document, searching from start.

    The first words are matched with any whitespace between them, because a
    chunk's overlap and its new text are joined with a line break.

    Args:
        text: The document text.
        body: The chunk text without its filename and heading lines.
        start: Search start (the previous chunk's offset).

    Returns:
        The offset, or ``start`` if the words are not found.
    """
    words = body.split()[:PROBE_WORDS]
    if not words:
        return start
    probe = re.compile(r"\s+".join(re.escape(word) for word in words))
    match = probe.search(text, start)
    return match.start() if match else start


def add_headings(chunks: list[dict], documents: list[dict]) -> list[dict]:
    r"""Start every chunk with a heading line after its filename line.

    Chunk boundaries do not change. The bracketed heading that later chunks
    of a long statute or VAB section already had is replaced.

    Args:
        chunks: Chunks whose text starts with ``[filename]``, in corpus order.
        documents: The documents, with ``name`` and ``text`` fields.

    Returns:
        New chunk dicts; the text becomes ``[filename]\\n[heading]\\n...``.
    """
    texts = {document["name"]: document["text"] for document in documents}
    output = []
    previous_offset = {}

    for chunk in chunks:
        name = chunk["source"]
        body = chunk["text"].split("\n", 1)[1] if "\n" in chunk["text"] else ""
        old_prefix = OLD_HEADING_PREFIX.match(body)
        if old_prefix and not name.endswith(".md"):
            body = body[old_prefix.end() :]

        offset = body_offset(texts[name], body, previous_offset.get(name, 0))
        previous_offset[name] = offset
        heading = chunk_heading(name, texts[name], offset)
        output.append({**chunk, "text": f"[{name}]\n[{heading}]\n{body}"})

    return output


def merge_small(chunks: list[dict], min_size: int = MIN_CHUNK) -> list[dict]:
    """Merge tiny chunks into the previous chunk from the same source.

    A chunk like "Gebühren / keine" (a heading and one word) is too short to
    be found by search on its own, so it is appended to its neighbour when
    the result still fits.

    Args:
        chunks: Chunks with ``text``, ``source`` and ``index`` fields.
        min_size: Chunks shorter than this are merged when possible.

    Returns:
        New chunk dicts with indices renumbered per source. The input is
        not modified.
    """
    output = []

    for chunk in chunks:
        can_merge = (
            output
            and len(chunk["text"]) < min_size
            and output[-1]["source"] == chunk["source"]
            and len(output[-1]["text"]) + 1 + len(chunk["text"]) <= MAX_CHUNK
        )
        if can_merge:
            output[-1]["text"] += "\n" + chunk["text"]
        else:
            output.append(dict(chunk))

    # Renumber chunk indices per source after merging.
    counts = {}
    for chunk in output:
        index = counts.get(chunk["source"], 0)
        chunk["index"] = index
        counts[chunk["source"]] = index + 1

    return output
