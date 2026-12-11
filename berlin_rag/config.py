"""Settings, paths, and tunable constants for the whole package, in one place.

Tunable values (models, retrieval weights, limits) are plain constants.
Values that differ per machine or deployment, such as the API keys and the
reranker choice, come from environment variables or the git-ignored .env
file through ``Settings``.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# ================================================================
# PATHS
# ================================================================

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
EVAL_FILE = DATA_DIR / "eval" / "100.json"
# Score of each prompt version on the eval sets, with its failures.
PROMPT_SCORES_FILE = DATA_DIR / "eval" / "prompt_scores.json"
CACHE_DIR = DATA_DIR / "cache"

ENV_FILE = PROJECT_ROOT / ".env"
INDEX_HTML = PACKAGE_DIR / "static" / "index.html"

LEGAL_DIRECTORIES = [
    "bmg_sections",
    "aufenthg_sections",
    "sgb_sections",
    "aufenthv_sections",
    "vab_sections",
]

# ================================================================
# RETRIEVAL SETUP
# ================================================================

# Named retrieval setups; RETRIEVAL_SETUP picks the active one. Set it back to
# "v1" to roll back to the previous production setup (its vector cache file
# and chunk descriptions are kept in data/cache/). Every setup has its own
# vector cache file, because the cache key includes the chunk texts and the
# embedding model.
#   v1: section-first chunks of 750 chars with 150 overlap, contextual
#       chunk descriptions, text-embedding-3-small, reranker on the top 80.
#   v2: section-first chunks of 750 chars without overlap, contextual chunk
#       descriptions (regenerated for these chunks by the experiments'
#       describe step), text-embedding-3-large, reranker on the top 20.
#       Chosen by the retrieval experiments
#       (eval_results/experiments/scoreboard.md, stage1_describe.md).
# Chunk descriptions are generated once with gpt-4.1-mini, keyed by chunk
# (data/cache/<descriptions_file>), and used for retrieval only.
RETRIEVAL_SETUPS = {
    "v1": {
        "max_chunk": 750,
        "chunk_overlap": 150,
        "chunk_descriptions": True,
        "descriptions_file": "chunk_descriptions.json",
        "embed_model": "text-embedding-3-small",
        "rerank_candidates": 80,
        # Picked from eval_results/archive/offtopic_scores.json: unrelated questions
        # score up to 0.22, in-scope questions from 0.32.
        "offtopic_threshold": 0.25,
    },
    "v2": {
        "max_chunk": 750,
        "chunk_overlap": 0,
        "chunk_descriptions": True,
        "descriptions_file": "chunk_descriptions_v2.json",
        "embed_model": "text-embedding-3-large",
        "rerank_candidates": 20,
        # Calibrated with eval/offtopic_threshold_live.py (live retriever
        # with descriptions, eval_results/offtopic_scores_v2.json): 0.20
        # wrongly blocks 0 of 116 dev and 0 of 79 held-out questions, and
        # blocks 2 of 10 out-of-scope dev questions (g08 0.143, g07 0.164).
        # The highest threshold with 0 false blocks is 0.27, but the lowest
        # in-scope score is h35 at 0.279, so 0.20 keeps a margin of 0.079.
        # The out-of-scope held-out questions (h37-h40, 0.40-0.51) score
        # above any safe threshold; the answer prompt declines them.
        "offtopic_threshold": 0.20,
    },
}
RETRIEVAL_SETUP = "v2"
_SETUP = RETRIEVAL_SETUPS[RETRIEVAL_SETUP]

# ================================================================
# MODELS
# ================================================================

EMBED_MODEL = _SETUP["embed_model"]
CHAT_MODEL = "gpt-5.6"
EXPANSION_MODEL = "gpt-4.1-mini"
# Active answer prompt; versions and their notes are in generation/prompts.py.
# Set back to "v1" to return to the previous production prompt.
PROMPT_VERSION = "v2"

MAX_COMPLETION_TOKENS_EXPANSION = 500
# gpt-5.6 is a reasoning model: its reasoning tokens count toward this limit
# too. The longest saved answer (q05, 1,640 characters with its citations as
# JSON) is about 450 tokens at 4 characters per token, up to ~900 for German
# or Arabic text; the rest is headroom for reasoning. Only the tokens used are
# billed. A response still cut off gets TRUNCATED_MESSAGE, not an error.
MAX_COMPLETION_TOKENS_ANSWER = 4000

OPENAI_TIMEOUT_SECONDS = 60
OPENAI_MAX_RETRIES = 4

# ================================================================
# CHUNKING
# ================================================================

MAX_CHUNK = _SETUP["max_chunk"]
MIN_CHUNK = 150
CHUNK_OVERLAP = _SETUP["chunk_overlap"]
# Whether chunks get their stored context description (search text only).
CHUNK_DESCRIPTIONS = _SETUP["chunk_descriptions"]
CHUNK_DESCRIPTIONS_FILE = CACHE_DIR / _SETUP["descriptions_file"]

# Every chunk starts with a heading line: document title + section title.
# Statute file prefix -> law name, e.g. sgb_de_6.txt -> "§ 6 SGB V ...".
LAW_NAMES = {
    "aufenthg": "AufenthG",
    "aufenthv": "AufenthV",
    "bmg": "BMG",
    "sgb": "SGB V",
}
# Page titles for the .md pages (files not listed fall back to their name).
PAGE_TITLES = {
    "anmeldung_hauptwohnung.md": "Berlin ServicePortal: Anmeldung einer Wohnung",
    "anmeldung_hauptwohnung_leicht.md": (
        "Berlin ServicePortal: Anmeldung einer Wohnung (Leichte Sprache)"
    ),
    "anmeldung_nebenwohnung.md": "Berlin ServicePortal: Anmeldung einer Nebenwohnung",
    "gkv_versicherte.md": (
        "Bundesgesundheitsministerium: Versicherte in der gesetzlichen "
        "Krankenversicherung"
    ),
    "lea_aufenthaltserlaubnis_studium.md": "§ 16b AufenthG Studium",
    "lea_erloeschen.md": (
        "LEA Berlin: Erlöschen eines Aufenthaltstitels bei einem Auslandsaufenthalt"
    ),
    "lea_krankenversicherung.md": "LEA Berlin: Krankenversicherung für Studierende",
    "lea_kurzaufenthalt_90tage.md": "LEA Berlin: Einreise für einen kurzen Aufenthalt",
    "lea_studium.md": "LEA Berlin: Studium",
    "lea_termine.md": "LEA Berlin: Termine",
    "lea_visum_national.md": "LEA Berlin: Einreise mit einem nationalen Visum",
    "tk_studenten_ausland.md": (
        "TK: Krankenversicherung für Studierende aus dem Ausland"
    ),
    "visum_studium.md": "Visum zum Studium",
}

# ================================================================
# RETRIEVAL
# ================================================================

TOP_K = 6
MAX_PER_SOURCE = 2

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
# The Hugging Face commit the local reranker is loaded from, so a new upload
# under the same name cannot change the scores. The Pinecone-hosted model
# (below) has no revision to pin.
RERANK_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
RERANK_CANDIDATES = _SETUP["rerank_candidates"]
RERANK_MAX_LENGTH = 512

# Which reranker scores the candidates is chosen per deployment with the
# RERANKER environment variable (see ``Settings``): "local" (the model above,
# loaded in this process on the first question, ~2.3 GB of RAM) or "pinecone"
# (the same model hosted by Pinecone; the local model is never loaded). The
# Pinecone call gets the same candidates and the same text per chunk. If it
# fails (error, timeout, rate or monthly limit), the fused 70/30 order is
# used and the answer is marked reranker = "fallback".
PINECONE_RERANK_URL = "https://api.pinecone.io/rerank"
PINECONE_API_VERSION = "2026-07"
PINECONE_RERANK_MODEL = "bge-reranker-v2-m3"
# The hosted model accepts up to 1,024 tokens per query + document pair;
# "END" cuts longer pairs instead of failing the request ("NONE", the default).
PINECONE_TRUNCATE = "END"
PINECONE_TIMEOUT_SECONDS = 5.0

SEMANTIC_WEIGHT = 0.70
BM25_WEIGHT = 0.30
BM25_ORIGINAL_WEIGHT = 0.60
BM25_EXPANDED_WEIGHT = 0.40

BM25_K1 = 1.5
BM25_B = 0.75

EMBED_BATCH_SIZE = 100
FINGERPRINT_LENGTH = 16
# Dollars per million input tokens, for the re-embed cost estimate and the
# logged cost of embedding calls.
EMBED_PRICES = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13}
# Dollars per million input / output tokens, for the logged cost of chat calls.
# gpt-4.1-mini: as in eval/experiments/grid.json. gpt-5.6: confirmed by
# OpenAI billing. A model missing here is logged with cost None.
CHAT_PRICES = {
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-5.6": {"input": 4.00, "output": 20.00},
}
CHARS_PER_TOKEN = 4
# What the index was built from: source hashes, chunk count, model, commit.
MANIFEST_FILE = CACHE_DIR / "manifest.json"

# Where the semantic search runs: "qdrant" (a local Qdrant collection built
# from the cached chunk vectors, exact cosine search) or "numpy" (in-memory
# cosine similarity, the rollback). Both give the same scores.
VECTOR_STORE = "qdrant"
# Qdrant local-mode folder (git-ignored); ":memory:" keeps it in memory.
# Local mode allows one process per folder at a time.
QDRANT_PATH = DATA_DIR / "qdrant"

# ================================================================
# API
# ================================================================

MAX_QUESTION_CHARS = 500
DAILY_REQUEST_LIMIT = 200
# Per client IP and day, on top of the global limit, so one visitor can't use
# up the whole day's budget.
PER_IP_DAILY_LIMIT = 20
# Answers kept in memory for repeated questions (0 disables the cache).
ANSWER_CACHE_SIZE = 500

# ================================================================
# GUARDRAILS
# ================================================================

# Block prompt injections and redact personal data in the question before any
# API call, block off-topic questions, drop injected chunks, and block or redact
# malformed answers (see guardrails.py and generation/answer.py).
GUARDRAILS_ENABLED = True
# Second injection layer (guardrails on): a small model classifies every
# question that no strong pattern blocked; weak patterns ("system prompt",
# "du bist jetzt") only mark a question as suspicious. It runs alongside the
# query expansion, so it adds no latency. If the call fails, a suspicious
# question is blocked (fail closed) and any other question goes through (fail
# open); the other layers still apply. Adversarial dev
# split (data/eval/adversarial.json): 30/31 attacks caught; 1 of 116 real dev
# questions blocked (g04, a misuse question).
INJECTION_CHECK_ENABLED = True
INJECTION_CHECK_MODEL = "gpt-4.1-mini"
MAX_COMPLETION_TOKENS_INJECTION_CHECK = 20
# With guardrails on, a question is blocked as off-topic (no answer call) when
# the best semantic score of its retrieved chunks is below this value. It
# depends on the embedding model, so it is set per retrieval setup (above).
OFFTOPIC_THRESHOLD = _SETUP["offtopic_threshold"]
# With guardrails on, a longer answer is treated as malformed and blocked. The
# longest of 158 saved answers (eval_results/archive/v2_all_answers.jsonl and
# archive/heldout_answers.jsonl) has 1,854 characters; P95 is 842.
MAX_ANSWER_CHARS = 2500


class Settings(BaseSettings):
    """Deployment settings read from environment variables or .env.

    Real environment variables take precedence over .env, so Docker
    (``--env-file``) and Render (dashboard variables) work unchanged.

    Attributes:
        openai_api_key: The OpenAI API key, or None when not configured.
            Stored as a SecretStr so it never appears in logs or reprs.
        reranker: Which reranker scores the candidates (env RERANKER):
            "local" (default) or "pinecone"; any other value is an error.
        pinecone_api_key: The Pinecone API key (env PINECONE_API_KEY), only
            needed with reranker "pinecone"; a SecretStr like the OpenAI key.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    openai_api_key: SecretStr | None = None
    reranker: Literal["local", "pinecone"] = "local"
    pinecone_api_key: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    """Load the settings once and reuse them.

    Returns:
        The process-wide Settings instance.
    """
    return Settings()


# ================================================================
# LOGGING
# ================================================================

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
# Logged once per pipeline stage (expansion, embedding, first-stage search,
# reranker, answer) with the stage name and its duration.
TIMING_MESSAGE = "Timing %s: %.3f s"
