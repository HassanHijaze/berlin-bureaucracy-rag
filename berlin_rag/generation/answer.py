"""Answer generation: retrieve chunks and ask the language model for a cited answer."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from openai import LengthFinishReasonError
from pydantic import BaseModel, Field

from ..citations import cited_files
from ..config import (
    BM25_EXPANDED_WEIGHT,
    BM25_ORIGINAL_WEIGHT,
    BM25_WEIGHT,
    CHAT_MODEL,
    GUARDRAILS_ENABLED,
    INJECTION_CHECK_ENABLED,
    MAX_ANSWER_CHARS,
    MAX_COMPLETION_TOKENS_ANSWER,
    MAX_PER_SOURCE,
    OFFTOPIC_THRESHOLD,
    PROMPT_VERSION,
    RERANK_CANDIDATES,
    RERANK_MODEL,
    SEMANTIC_WEIGHT,
    TIMING_MESSAGE,
    TOP_K,
    get_settings,
)
from ..corpus.loading import build_corpus
from ..guardrails import (
    BLOCKED_MESSAGE,
    QUESTION_ONLY_PATTERNS,
    check_injection,
    detect_api_keys,
    detect_injection,
    detect_prompt_leak,
    redact_names,
    redact_pii,
    split_injection,
)
from ..openai_client import get_client
from ..provenance import record_served_model
from ..retrieval.embeddings import cached_vectors
from ..retrieval.hybrid import Hit, Retriever
from ..retrieval.rerank import FALLBACK, RerankingRetriever, build_scorer
from ..retrieval.vector_store import build_vector_store
from ..usage import record_usage
from .cache import AnswerCache
from .prompts import REFUSAL_TEXT, get_prompt, is_refusal

logger = logging.getLogger(__name__)

RERANKER_MESSAGES = {
    "pinecone": (
        "Active reranker: pinecone (hosted API; the local model is never loaded)"
    ),
    "local": (
        "Active reranker: local (bge-reranker-v2-m3 loads on the first question, "
        "~2.3 GB of memory)"
    ),
}


def build_context(hits: list[Hit]) -> str:
    """Format retrieved chunks as the SOURCES section of the answer prompt.

    Args:
        hits: Search results, best first.

    Returns:
        The chunks numbered from 1, each headed by its source filename.
    """
    return "\n".join(
        f"\n--- CHUNK {index + 1} [{chunk['source']}] ---\n{chunk['text']}\n"
        for index, (chunk, _, _, _) in enumerate(hits)
    )


class StructuredAnswer(BaseModel):
    """The response_format of structured prompt versions (v2 and later)."""

    answer: str = Field(description="The answer text with inline [filename] citations.")
    citations: list[str] = Field(description="Every source filename cited.")
    refused: bool = Field(description="True only if no source answers any part.")


def malformed_reason(text: str) -> str | None:
    """Say why an answer looks malformed, for the output guardrail.

    Args:
        text: The model's answer.

    Returns:
        "api key: <key types>" if it contains an API-key-like string (the key
        itself is never included); "prompt leak: <phrases>" if it mentions the
        system prompt, developer message or hidden instructions; "too long:
        <n> characters" if it is longer than ``MAX_ANSWER_CHARS``; otherwise
        None.
    """
    keys = detect_api_keys(text)
    if keys:
        return f"api key: {keys}"
    leaks = detect_prompt_leak(text)
    if leaks:
        return f"prompt leak: {leaks}"
    if len(text) > MAX_ANSWER_CHARS:
        return f"too long: {len(text)} characters"
    return None


TRUNCATED = "truncated"
TRUNCATED_MESSAGE = (
    "This answer got too long and was cut off, so it is not shown. Please ask "
    "a narrower question, for example about one step or one permit."
)


def truncated_answer(hits: list[Hit]) -> "GeneratedAnswer":
    """The honest reply when the model hit the completion-token limit.

    Args:
        hits: The chunks the model was given.

    Returns:
        ``TRUNCATED_MESSAGE``, not refused (the sources may well cover the
        question), with no citations and ``blocked="truncated"``.
    """
    logger.warning(
        "The answer hit the %d-token limit and was cut off",
        MAX_COMPLETION_TOKENS_ANSWER,
    )
    return GeneratedAnswer(TRUNCATED_MESSAGE, hits, False, [], blocked=TRUNCATED)


def free_text_answer(text: str | None, hits: list[Hit]) -> "GeneratedAnswer":
    """Wrap a free-text (v1 prompt) answer, keeping only retrieved citations.

    Args:
        text: The model's answer; None if it returned no content.
        hits: The chunks the model was given.

    Returns:
        The answer. Cited files that were not retrieved are dropped from
        ``citations``, listed in ``citation_errors`` and logged, as for the
        structured prompt versions.
    """
    allowed = {chunk["source"] for chunk, *_ in hits}
    cited = cited_files(text or "")
    errors = sorted(cited - allowed)
    if errors:
        logger.warning("Answer cites files that were not retrieved: %s", errors)
    return GeneratedAnswer(
        text=text,
        hits=hits,
        refused=is_refusal(text or ""),
        citations=sorted(cited & allowed),
        citation_errors=errors,
    )


class StructuredOutputError(RuntimeError):
    """The model returned neither a parsed answer nor a refusal."""


@dataclass
class GeneratedAnswer:
    """One answer with what callers need to display and evaluate it.

    Attributes:
        text: The answer (with inline citations), or the refusal sentence.
            None if a free-text model call returned no content.
        hits: The chunks the model was given.
        refused: Whether the answer is a refusal.
        citations: The cited source filenames that were among the hits.
        citation_errors: Cited filenames that were not among the hits; they
            are dropped from ``citations``.
        blocked: Why the question was blocked instead of answered:
            "prompt_injection" (a strong pattern, before any API call, or the
            LLM injection check, before the answer call), "off_topic" (after
            retrieval, before the answer call), "malformed_output" (the
            answer mentions the prompt or is too long), "truncated" (the
            model hit ``MAX_COMPLETION_TOKENS_ANSWER``; the text is
            ``TRUNCATED_MESSAGE``), or None.
        reranker: Which reranker ordered the hits: "local", "pinecone", or
            "fallback" (the hosted reranker failed; fused hybrid order). None
            when no reranking retrieval ran (blocked before retrieval, or a
            retriever without reranking).
    """

    text: str | None
    hits: list[Hit]
    refused: bool
    citations: list[str]
    citation_errors: list[str] = field(default_factory=list)
    blocked: str | None = None
    reranker: str | None = None


def invalid_citations(answer: StructuredAnswer, allowed: set[str]) -> list[str]:
    """Return cited filenames that were not among the retrieved sources.

    Both the ``citations`` field and the inline ``[filename]`` markers in the
    answer text are checked.

    Args:
        answer: A structured answer.
        allowed: Filenames of the retrieved chunks.

    Returns:
        The invalid filenames, sorted; empty if all citations are valid.
    """
    cited = set(answer.citations) | cited_files(answer.answer)
    return sorted(cited - allowed)


class AnswerGenerator:
    """Answers questions from retrieved sources, with citations or a refusal."""

    def __init__(
        self,
        retriever: Retriever | RerankingRetriever,
        cache: AnswerCache | None = None,
        prompt_version: str | None = None,
        guardrails: bool | None = None,
        injection_check: bool | None = None,
    ) -> None:
        """Use the given retriever to find the sources for every answer.

        Args:
            retriever: The search over the corpus (hybrid, optionally reranked).
            cache: Stores answers so repeated questions skip all model calls;
                None disables caching.
            prompt_version: The prompt version to use; None means the active
                ``PROMPT_VERSION``.
            guardrails: Block prompt injections and redact personal data in
                the question before any API call; None means
                ``GUARDRAILS_ENABLED``.
            injection_check: With guardrails on, also ask a small model
                whether each question is a prompt injection, alongside
                retrieval; None means ``INJECTION_CHECK_ENABLED``.
        """
        self.retriever = retriever
        self.cache = cache
        self.prompt = get_prompt(prompt_version or PROMPT_VERSION)
        self.guardrails = GUARDRAILS_ENABLED if guardrails is None else guardrails
        self.injection_check = (
            INJECTION_CHECK_ENABLED if injection_check is None else injection_check
        )

    def ask(self, question: str, k: int = TOP_K) -> tuple[str | None, list[Hit]]:
        """Retrieve chunks and generate a cited answer.

        Args:
            question: The user's question, in English or German.
            k: Number of chunks to give the model as sources.

        Returns:
            The answer text (see ``generate``) and the hits it was given.

        Raises:
            RuntimeError: If no OpenAI API key is configured.
        """
        result = self.generate(question, k)
        return result.text, result.hits

    def generate(self, question: str, k: int = TOP_K) -> GeneratedAnswer:
        """Retrieve chunks and generate a cited answer, with refusal and citations.

        A question already in the cache (same wording, ignoring case,
        spacing and trailing punctuation) is answered from the cache
        without any API call. With guardrails on, a question matching a strong
        injection pattern gets ``BLOCKED_MESSAGE`` without any API call, and personal
        data (including names introduced by a cue such as "my name is", and street
        + house number; postcode, district and city are kept) is replaced by
        placeholders before the question is used anywhere.
        A small model then checks the question for an injection while the chunks
        are retrieved (weak patterns only mark it as suspicious); if it says
        injection, the question gets ``BLOCKED_MESSAGE`` without the answer call.
        If the check fails, a question with weak patterns is blocked the same
        way (fail closed) and any other question goes through (fail open). A
        question whose best retrieved semantic score is below
        ``OFFTOPIC_THRESHOLD`` also gets ``BLOCKED_MESSAGE``, without the answer
        call. Retrieved chunks containing a prompt injection are dropped before
        the prompt is built. An answer that mentions the system prompt or is
        longer than ``MAX_ANSWER_CHARS`` is replaced by ``BLOCKED_MESSAGE``;
        personal data in the answer is replaced by placeholders (only the
        types found are logged).

        Args:
            question: The user's question, in English or German.
            k: Number of chunks to give the model as sources.

        Returns:
            The answer, the hits, whether it is a refusal, and its citations.

        Raises:
            RuntimeError: If no OpenAI API key is configured.
            StructuredOutputError: If a structured version gets no parsed
                answer and no refusal.
        """
        question, suspicious, blocked = self._screen_question(question)
        if blocked is not None:
            return blocked

        if self.cache is not None:
            cached = self.cache.get(question, k)
            if cached is not None:
                return cached

        hits, reranker, blocked = self._retrieve_and_check(question, k, suspicious)
        if blocked is not None:
            return blocked

        hits, blocked = self._screen_hits(hits, reranker)
        if blocked is not None:
            return blocked

        result = self._answer(question, hits)
        result.reranker = reranker
        blocked = self._screen_answer(result, hits, reranker)
        if blocked is not None:
            return blocked

        self._store(question, k, result, reranker)
        return result

    def _screen_question(
        self, question: str
    ) -> tuple[str, list[str], GeneratedAnswer | None]:
        """Step 1: block strong injection patterns and redact personal data.

        Args:
            question: The user's question.

        Returns:
            The (redacted) question, the weak patterns found, and the blocked
            reply if a strong pattern matched (else None). Without guardrails,
            the question unchanged, no patterns and None.
        """
        if not self.guardrails:
            return question, [], None
        strong, suspicious = split_injection(detect_injection(question))
        if strong:
            logger.warning("Blocked a prompt injection: %s", strong)
            blocked = GeneratedAnswer(
                BLOCKED_MESSAGE, [], True, [], blocked="prompt_injection"
            )
            return question, suspicious, blocked
        question, redacted = redact_pii(question)
        question, names = redact_names(question)
        redacted += names
        if redacted:
            logger.info("Redacted personal data from the question: %s", redacted)
        return question, suspicious, None

    def _retrieve_and_check(
        self, question: str, k: int, suspicious: list[str]
    ) -> tuple[list[Hit], str | None, GeneratedAnswer | None]:
        """Step 2: retrieve the chunks while the LLM injection check runs.

        The check runs alongside retrieval (query expansion, embedding,
        search), so it adds no latency. If it fails, a question with weak
        patterns is blocked (fail closed) and any other goes through (fail
        open).

        Args:
            question: The (redacted) question.
            k: Number of chunks to retrieve.
            suspicious: Weak injection patterns found in step 1.

        Returns:
            The hits, the reranker used, and the blocked reply if the
            question is treated as an injection (else None).
        """
        with ThreadPoolExecutor(max_workers=1) as pool:
            check = (
                pool.submit(check_injection, question)
                if self.guardrails and self.injection_check
                else None
            )
            hits, reranker = self._retrieve(question, k)
            injection = check.result() if check else None
        failed = check is not None and injection is None
        if failed and suspicious:
            logger.warning(
                "Injection check failed on a question with weak patterns %s; "
                "blocking it (fail closed)",
                suspicious,
            )
        elif failed:
            logger.warning(
                "Injection check failed on a question with no pattern match; "
                "letting it through (fail open)"
            )
        elif injection:
            logger.warning(
                "Blocked a prompt injection (LLM check); weak patterns: %s",
                suspicious,
            )
        if injection or (failed and suspicious):
            blocked = GeneratedAnswer(
                BLOCKED_MESSAGE,
                [],
                True,
                [],
                blocked="prompt_injection",
                reranker=reranker,
            )
            return hits, reranker, blocked
        if suspicious:
            logger.info(
                "Let a suspicious question through (weak patterns %s, check %s)",
                suspicious,
                "off" if check is None else "passed",
            )
        return hits, reranker, None

    def _screen_hits(
        self, hits: list[Hit], reranker: str | None
    ) -> tuple[list[Hit], GeneratedAnswer | None]:
        """Step 3: drop injected chunks and block off-topic questions.

        Args:
            hits: The retrieved chunks.
            reranker: The reranker that ordered them.

        Returns:
            The hits to answer from, and the blocked reply if the best
            semantic score is below ``OFFTOPIC_THRESHOLD`` (else None).
            Without guardrails, the hits unchanged and None.
        """
        if not self.guardrails:
            return hits, None
        hits = self._drop_injected_chunks(hits)
        best = max((semantic for _, _, semantic, _ in hits), default=0.0)
        if best < OFFTOPIC_THRESHOLD:
            logger.warning("Blocked an off-topic question: best score %.3f", best)
            blocked = GeneratedAnswer(
                BLOCKED_MESSAGE,
                hits,
                True,
                [],
                blocked="off_topic",
                reranker=reranker,
            )
            return hits, blocked
        return hits, None

    def _answer(self, question: str, hits: list[Hit]) -> GeneratedAnswer:
        """Step 4: build the prompt and make the answer call.

        Args:
            question: The (redacted) question.
            hits: The chunks to answer from.

        Returns:
            The answer (structured or free text); a cut-off answer is
            replaced by the truncation reply.
        """
        messages = self.prompt.messages(build_context(hits), question)
        start = time.perf_counter()
        if self.prompt.structured:
            result = self._generate_structured(messages, hits)
        else:
            response = get_client().chat.completions.create(
                model=CHAT_MODEL,
                max_completion_tokens=MAX_COMPLETION_TOKENS_ANSWER,
                messages=messages,
            )
            record_served_model(CHAT_MODEL, getattr(response, "model", None))
            record_usage("answer", CHAT_MODEL, response)
            if getattr(response.choices[0], "finish_reason", None) == "length":
                result = truncated_answer(hits)
            else:
                result = free_text_answer(response.choices[0].message.content, hits)
        logger.info(TIMING_MESSAGE, "answer", time.perf_counter() - start)
        return result

    def _screen_answer(
        self, result: GeneratedAnswer, hits: list[Hit], reranker: str | None
    ) -> GeneratedAnswer | None:
        """Step 5: block malformed answers and redact personal data in them.

        Personal data in ``result.text`` is replaced in place.

        Args:
            result: The answer from step 4.
            hits: The chunks it was given.
            reranker: The reranker that ordered them.

        Returns:
            The blocked reply if the answer mentions the system prompt,
            contains an API key or is too long (it is not cached); else None.
        """
        if not (self.guardrails and result.text):
            return None
        problem = malformed_reason(result.text)
        if problem:
            logger.warning("Blocked a malformed answer: %s", problem)
            return GeneratedAnswer(
                BLOCKED_MESSAGE,
                hits,
                True,
                [],
                blocked="malformed_output",
                reranker=reranker,
            )
        result.text, redacted = redact_pii(result.text)
        if redacted:
            logger.warning("Redacted personal data from the answer: %s", redacted)
        return None

    def _store(
        self, question: str, k: int, result: GeneratedAnswer, reranker: str | None
    ) -> None:
        """Step 6: cache the answer for repeated questions.

        Empty and cut-off answers and answers from a failed reranker (fused
        order) are not stored, so the next ask tries again.

        Args:
            question: The (redacted) question.
            k: Number of chunks.
            result: The final answer.
            reranker: The reranker that ordered the hits.
        """
        if (
            self.cache is not None
            and result.text
            and result.text.strip()
            and result.blocked != TRUNCATED
            and reranker != FALLBACK
        ):
            self.cache.put(question, k, result)

    def _retrieve(self, question: str, k: int) -> tuple[list[Hit], str | None]:
        """Search the corpus, and say which reranker ordered the hits.

        Args:
            question: The (redacted) question.
            k: Number of chunks to retrieve.

        Returns:
            The hits and the reranker used ("local", "pinecone" or
            "fallback"), or None for a retriever without reranking.
        """
        if isinstance(self.retriever, RerankingRetriever):
            return self.retriever.search_with_status(question, k=k)
        return self.retriever.search(question, k=k), None

    @staticmethod
    def _drop_injected_chunks(hits: list[Hit]) -> list[Hit]:
        """Remove retrieved chunks whose text contains a prompt injection.

        Args:
            hits: The retrieved chunks.

        Returns:
            The hits without flagged chunks, in the same order. Dropped
            chunks are not replaced, so fewer than ``k`` may remain.
        """
        kept = []
        for hit in hits:
            chunk = hit[0]
            patterns = [
                name
                for name in detect_injection(chunk["text"])
                if name not in QUESTION_ONLY_PATTERNS
            ]
            if patterns:
                logger.warning(
                    "Dropped a retrieved chunk with a prompt injection: %s#%s %s",
                    chunk["source"],
                    chunk.get("index"),
                    patterns,
                )
            else:
                kept.append(hit)
        return kept

    def _generate_structured(
        self, messages: list[dict], hits: list[Hit]
    ) -> GeneratedAnswer:
        """Ask for a structured answer and check its citations.

        Args:
            messages: The chat messages for the question.
            hits: The chunks the model was given.

        Returns:
            The answer. Cited files that were not retrieved are dropped from
            ``citations``, listed in ``citation_errors`` and logged.
        """
        allowed = {chunk["source"] for chunk, *_ in hits}
        try:
            answer = self._parse(messages)
        except LengthFinishReasonError as exc:
            # .parse() raises before returning, so record the usage here.
            record_usage("answer", CHAT_MODEL, exc.completion)
            return truncated_answer(hits)

        errors = self._citation_errors(answer, allowed)
        if errors:
            logger.warning("Answer cites files that were not retrieved: %s", errors)

        if answer is None or answer.refused:
            return GeneratedAnswer(REFUSAL_TEXT, hits, refused=True, citations=[])

        cited = (set(answer.citations) | cited_files(answer.answer)) - set(errors)
        return GeneratedAnswer(
            answer.answer,
            hits,
            refused=False,
            citations=sorted(cited),
            citation_errors=errors,
        )

    @staticmethod
    def _citation_errors(
        answer: StructuredAnswer | None, allowed: set[str]
    ) -> list[str]:
        """Invalid citations of an answer; refusals are not checked.

        Args:
            answer: The parsed answer, or None for a model refusal.
            allowed: Filenames of the retrieved chunks.

        Returns:
            The cited filenames that were not retrieved.
        """
        if answer is None or answer.refused:
            return []
        return invalid_citations(answer, allowed)

    def _parse(self, messages: list[dict]) -> StructuredAnswer | None:
        """Make one structured-output call.

        Args:
            messages: The chat messages to send.

        Returns:
            The parsed answer, or None if the model refused (``message.refusal``).

        Raises:
            LengthFinishReasonError: If the answer hit
                ``MAX_COMPLETION_TOKENS_ANSWER`` (raised by the OpenAI SDK;
                the caller returns ``TRUNCATED_MESSAGE``).
            StructuredOutputError: If there is neither a parsed answer nor a
                refusal for another reason.
        """
        completion = get_client().chat.completions.parse(
            model=CHAT_MODEL,
            max_completion_tokens=MAX_COMPLETION_TOKENS_ANSWER,
            messages=messages,
            response_format=StructuredAnswer,
        )
        record_served_model(CHAT_MODEL, getattr(completion, "model", None))
        record_usage("answer", CHAT_MODEL, completion)
        message = completion.choices[0].message

        if message.refusal:
            logger.warning("The model refused: %s", message.refusal)
            return None
        if message.parsed is None:
            raise StructuredOutputError(
                "No parsed answer (finish reason: "
                f"{completion.choices[0].finish_reason})"
            )
        return message.parsed


def load_answer_generator(verbose: bool = False) -> AnswerGenerator:
    """Load the corpus and cached vectors, and wire up retrieval and generation.

    The reranker is the one set in ``Settings.reranker`` (env RERANKER):
    with "pinecone", the local cross-encoder (and torch) is never loaded.
    The active reranker is always logged. With Qdrant, the retriever's own
    copy of the vectors is kept as float32: Qdrant does the search, and its
    scores are identical for float32 and float64 input.

    Args:
        verbose: Log corpus statistics and retrieval settings.

    Returns:
        A ready-to-use AnswerGenerator.

    Raises:
        RuntimeError: If the vector cache is missing and no OpenAI API key
            is configured to rebuild it.
    """
    documents, chunks = build_corpus()
    vectors = cached_vectors(chunks)
    settings = get_settings()
    key = settings.pinecone_api_key

    if verbose:
        logger.info("%s", describe_index(documents, chunks, vectors, settings.reranker))
    logger.info(RERANKER_MESSAGES[settings.reranker])

    store = build_vector_store(chunks, vectors)
    if store is not None:
        # Halves the copy (15.5 -> 7.8 MB); the numpy fallback keeps float64.
        vectors = vectors.astype(np.float32)

    return AnswerGenerator(
        RerankingRetriever(
            Retriever(chunks, vectors, store=store),
            scorer=build_scorer(
                settings.reranker, key.get_secret_value() if key else None
            ),
        ),
        cache=AnswerCache(),
    )


def describe_index(
    documents: list[dict],
    chunks: list[dict],
    vectors: np.ndarray,
    reranker: str = "local",
) -> str:
    """Summarise the corpus statistics and retrieval settings.

    Args:
        documents: The loaded documents.
        chunks: The chunks built from them.
        vectors: The chunk embeddings.
        reranker: Where the reranker runs ("local" or "pinecone").

    Returns:
        A multi-line description for the startup log.
    """
    sizes = [len(chunk["text"]) for chunk in chunks]

    lines = [
        f"{len(documents)} documents -> {len(chunks)} chunks",
        f"embedding index: {vectors.shape}",
        f"chunk size: min={min(sizes)}, "
        f"median={int(np.median(sizes))}, max={max(sizes)}",
        "RETRIEVAL SETTINGS",
        f"semantic weight: {SEMANTIC_WEIGHT:.0%}",
        f"BM25 weight: {BM25_WEIGHT:.0%}",
        f"BM25 original weight: {BM25_ORIGINAL_WEIGHT:.0%}",
        f"BM25 expanded weight: {BM25_EXPANDED_WEIGHT:.0%}",
        f"rerank: {RERANK_CANDIDATES} candidates -> {RERANK_MODEL} ({reranker})",
        f"K: {TOP_K}",
        f"MAX_PER_SOURCE: {MAX_PER_SOURCE}",
    ]
    return "\n".join(lines)
