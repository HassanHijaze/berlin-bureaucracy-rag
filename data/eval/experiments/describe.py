"""Contextual descriptions for experiment chunkings (the stage 1 describe step).

The prompt is the v4 prompt of the live descriptions (see the meta of
data/cache/chunk_descriptions.json), in one pass without the manual fixes.
A chunk whose text equals a live chunk reuses its stored description for
free; only the rest is generated with gpt-4.1-mini (paid).
"""

import hashlib
import json
import re
from collections.abc import Callable

from berlin_rag.config import CACHE_DIR as LIVE_CACHE_DIR
from berlin_rag.config import EXPANSION_MODEL, RETRIEVAL_SETUPS

from .cache import load_json, save_json
from .common import CACHE_DIR

DESCRIPTIONS_CACHE = CACHE_DIR / "descriptions.json"
# The original live descriptions (setup v1), reused for identical chunks.
# Fixed to v1 so the experiments do not change with the active setup.
CHUNK_DESCRIPTIONS_FILE = LIVE_CACHE_DIR / RETRIEVAL_SETUPS["v1"]["descriptions_file"]

STATUTES = {
    "bmg": ("BMG", "Bundesmeldegesetz, Federal Registration Act"),
    "aufenthg": ("AufenthG", "Aufenthaltsgesetz, Residence Act"),
    "aufenthv": ("AufenthV", "Aufenthaltsverordnung, Residence Ordinance"),
    "sgb": ("SGB V", "Sozialgesetzbuch V, statutory health insurance"),
}
PAGES = {
    "lea_aufenthaltserlaubnis_studium.md": (
        "web copy of the statute text of § 16b AufenthG"
    ),
    "gkv_versicherte.md": (
        "web page of the Federal Ministry of Health on statutory health insurance"
    ),
    "tk_studenten_ausland.md": (
        "web page of the Techniker Krankenkasse (a statutory health insurer)"
    ),
    "visum_studium.md": "official information page on the student visa",
}
GLOSSARY = (
    "Glossary (use only to translate words in the description): "
    "Ausländerbehörde = local immigration office (in Berlin: LEA); "
    "Auslandsvertretung = German embassy or consulate abroad; "
    "Meldebehörde = registration office."
)
PROMPT = """You write short context descriptions that help a search engine find this chunk.
The chunk comes from: {label}
{glossary}

Write ONE line in exactly this format:
<description> Terms: <terms>

Rules for <description>:
- At most 45 words, in English.
- {start_rule}
- Say what this chunk rules or explains, with its key numbers, amounts or deadlines.
- Describe only what this chunk says. Do not add facts, and do not call a web page a law.

Rules for <terms>:
- 3 to 6 German words or phrases, comma-separated.
- {terms_rule}
- No section numbers, no file names, no English words.
- Do not add glossary words to Terms unless they appear in the chunk text or its heading.
{reference}
CHUNK:
{text}"""  # noqa: E501
TERMS_IN_CHUNK = (
    "Each term must appear in the chunk text or its heading, spelled as there."
)
TERMS_IN_GERMAN = (
    "The chunk is an English translation. Take each term from the GERMAN ORIGINAL "
    "PASSAGE below (the same subsections), spelled as there. Use that passage only "
    "for the terms; describe only what the CHUNK says. The passage may cover more "
    "than the chunk: ignore anything the chunk itself does not contain."
)
SUBSECTION = re.compile(r"\n\((\d+[a-z]?)\)")
MAX_COMPLETION_TOKENS = 150


def description_key(text: str) -> str:
    """Key of a chunk text, the same hash the live descriptions use.

    Args:
        text: The chunk text.

    Returns:
        The first 16 hex characters of its SHA-256.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _source_label(source: str, document: str) -> tuple[str, str | None]:
    """Describe a chunk's source for the prompt, and its expected prefix."""
    stem = source.split("_")[0]
    if stem in STATUTES:
        short, long = STATUTES[stem]
        title = next(line.strip() for line in document.splitlines() if line.strip())
        found = re.search(r"(§\s*\d+[a-z]?|Section\s+\d+[a-z]?)", title)
        number = re.sub(r"\D*(\d+[a-z]?).*", r"\1", found.group(1)) if found else ""
        language = "English translation" if "_en_" in source else "German original"
        return (
            f"statute {short} ({long}), § {number}, {language}; title line: {title}",
            f"{short} § {number}",
        )
    vab = re.match(r"vab_a(\d+[a-z]?)", source)
    if vab:
        return (
            "VAB, the procedural guidance of the Berlin immigration office, "
            f"on § {vab.group(1)} AufenthG",
            f"VAB {vab.group(1)}",
        )
    if source in PAGES:
        return PAGES[source], None
    if source.startswith("lea_"):
        return (
            "web page of the Berlin immigration office (Landesamt für "
            "Einwanderung, LEA)",
            None,
        )
    if source.startswith("anmeldung_"):
        easy = ", easy-language version" if "leicht" in source else ""
        return f"Berlin service portal page on address registration{easy}", None
    return "official web page", None


def _german_passage(chunk: dict, documents: dict[str, str]) -> str | None:
    """The German original's subsections covered by an English statute chunk."""
    source = chunk["source"]
    german = documents.get(source.replace("_en_", "_de_")) if "_en_" in source else None
    if not german:
        return None
    if not SUBSECTION.search(german):
        return german
    english = documents[source]
    body = re.sub(r"^\[[^\]\n]*\]\n", "", chunk["text"].split("\n", 1)[1])
    lines = [line.strip() for line in body.splitlines() if len(line.strip()) >= 12]
    if not lines:
        return german
    start = english.find(lines[0])
    end = english.find(lines[-1], max(start, 0))
    if start < 0 or end < 0:
        return german
    markers = [(m.start(), m.group(1)) for m in SUBSECTION.finditer(english)]
    before = [n for position, n in markers if position <= start]
    inside = [n for position, n in markers if start < position < end + len(lines[-1])]
    numbers = ([before[-1]] if before else []) + inside or ["1"]
    parts = re.split(r"\n(?=\(\d+[a-z]?\))", german)
    picked = [
        part
        for part in parts
        if (match := re.match(r"\((\d+[a-z]?)\)", part)) and match.group(1) in numbers
    ]
    return "\n".join(picked) or german


def build_prompt(chunk: dict, documents: dict[str, str]) -> str:
    """The v4 description prompt for one chunk.

    Args:
        chunk: The chunk (``text`` with filename and heading lines, ``source``).
        documents: File name -> document text.

    Returns:
        The prompt.
    """
    label, short = _source_label(chunk["source"], documents[chunk["source"]])
    start_rule = (
        f'Start with "{short} –".'
        if short
        else 'Start by naming the source in a few words (for example "Berlin '
        'immigration office page –").'
    )
    german = _german_passage(chunk, documents)
    terms_rule, reference = (
        (TERMS_IN_GERMAN, f"\nGERMAN ORIGINAL PASSAGE (same subsections):\n{german}\n")
        if german
        else (TERMS_IN_CHUNK, "")
    )
    return PROMPT.format(
        label=label,
        glossary=GLOSSARY,
        start_rule=start_rule,
        terms_rule=terms_rule,
        reference=reference,
        text=chunk["text"].split("\n", 1)[1],
    )


def known_descriptions() -> dict[str, str]:
    """Descriptions already available for free: live ones and earlier runs.

    Returns:
        Text hash -> description.
    """
    known = {}
    if CHUNK_DESCRIPTIONS_FILE.exists():
        entries = json.loads(CHUNK_DESCRIPTIONS_FILE.read_text("utf-8"))
        for key, entry in entries["descriptions"].items():
            known[key.rsplit("#", 1)[1]] = entry["description"]
    known.update(load_json(DESCRIPTIONS_CACHE, {}))
    return known


def missing(chunks: list[dict]) -> list[dict]:
    """Chunks that have no description yet (would cost a call each).

    Args:
        chunks: Chunks of a chunking.

    Returns:
        The chunks without a known description.
    """
    known = known_descriptions()
    return [c for c in chunks if description_key(c["text"]) not in known]


def describe(
    chunks: list[dict],
    documents: dict[str, str],
    complete: Callable[[str], str] | None = None,
) -> list[dict]:
    """Attach ``search_text`` (description + text) to every chunk.

    Missing descriptions are generated one call per chunk and saved after
    each call, so an interrupted run loses nothing.

    Args:
        chunks: Chunks of a chunking.
        documents: File name -> document text.
        complete: Prompt -> model reply (tests pass a fake); defaults to
            gpt-4.1-mini at temperature 0.

    Returns:
        New chunk dicts with ``search_text``.
    """
    if complete is None:

        def complete(prompt: str) -> str:
            from berlin_rag.openai_client import get_client

            response = get_client().chat.completions.create(
                model=EXPANSION_MODEL,
                temperature=0,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
            return (response.choices[0].message.content or "").strip()

    known = known_descriptions()
    generated = load_json(DESCRIPTIONS_CACHE, {})
    output = []
    for chunk in chunks:
        key = description_key(chunk["text"])
        if key not in known:
            known[key] = generated[key] = complete(build_prompt(chunk, documents))
            save_json(DESCRIPTIONS_CACHE, generated)
        output.append({**chunk, "search_text": f"{known[key]}\n{chunk['text']}"})
    return output
