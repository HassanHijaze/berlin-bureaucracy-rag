"""Query expansion: an English version of the question plus German keywords.

Students often ask in English, other languages or everyday words, while the
statutes use German legal terms. The English version makes the semantic
search independent of the question's language; the German keywords let
keyword search find the statutory terms.
"""

import logging
import time
from dataclasses import dataclass

from ..config import (
    EXPANSION_MODEL,
    MAX_COMPLETION_TOKENS_EXPANSION,
    TIMING_MESSAGE,
)
from ..openai_client import get_client
from ..provenance import record_served_model
from ..usage import record_usage

logger = logging.getLogger(__name__)

ENGLISH_LABEL = "English:"
GERMAN_LABEL = "German:"

EXPANSION_PROMPT = (
    "Prepare the following user question for searching German statutes and "
    "Berlin administration pages.\n"
    "The user is an international student in Berlin.\n\n"
    "Write exactly two lines:\n"
    f"{ENGLISH_LABEL} <the question in clear English; if it is already in "
    "English, repeat it unchanged>\n"
    f"{GERMAN_LABEL} <space-separated German administrative and legal search "
    "keywords>\n\n"
    "Rules for the German keywords:\n"
    "- Stay on the topic of the question. Do not add laws, statutory "
    "sections or topics the question does not ask about.\n"
    "- Include German legal terms, statutory sections and administrative "
    "terminology only when they belong to that topic.\n\n"
    "Examples:\n"
    "- cost/fee -> Gebühren kostenfrei\n"
    "- lost paper/proof -> Meldebescheinigung Meldebestätigung\n"
    "- fine/penalty -> Ordnungswidrigkeit Bußgeld § 54\n"
    "- hotel/hostel -> Beherbergungsstätte § 29\n"
    "- move/change address -> Anmeldung Ummeldung § 17 § 21\n\n"
    "Question: {question}"
)


@dataclass(frozen=True)
class QueryExpansion:
    """The question rewritten for search.

    Attributes:
        english: The question in English (the original if no translation).
        keywords: Space-separated German search keywords; empty if none.
    """

    english: str
    keywords: str


def parse_expansion(text: str, question: str) -> QueryExpansion:
    """Read the two labelled lines of the model's reply.

    Args:
        text: The model's reply.
        question: The original question, used if the English line is missing.

    Returns:
        The English version and the German keywords.
    """
    english, keywords = "", ""
    for line in text.splitlines():
        line = line.strip()
        if line.lower().startswith(ENGLISH_LABEL.lower()):
            english = line[len(ENGLISH_LABEL) :].strip()
        elif line.lower().startswith(GERMAN_LABEL.lower()):
            keywords = line[len(GERMAN_LABEL) :].strip()
    return QueryExpansion(english=english or question, keywords=keywords)


def expand_query(question: str) -> QueryExpansion:
    """Rewrite a question into an English version and German keywords.

    Expansion is optional: if the model call fails for any reason, search
    continues with the original question only.

    Args:
        question: The user's question, in any language.

    Returns:
        The expansion; on failure the original question and no keywords.
    """
    start = time.perf_counter()
    try:
        response = get_client().chat.completions.create(
            model=EXPANSION_MODEL,
            max_completion_tokens=MAX_COMPLETION_TOKENS_EXPANSION,
            messages=[
                {
                    "role": "user",
                    "content": EXPANSION_PROMPT.format(question=question),
                }
            ],
        )
        record_served_model(EXPANSION_MODEL, getattr(response, "model", None))
        record_usage("expansion", EXPANSION_MODEL, response)
        return parse_expansion(response.choices[0].message.content or "", question)

    # Expansion is optional: any failure falls back to the original question.
    except Exception as exc:  # noqa: BLE001
        logger.warning("Query expansion failed: %s", exc)
        return QueryExpansion(english=question, keywords="")

    finally:
        logger.info(TIMING_MESSAGE, "expansion", time.perf_counter() - start)
