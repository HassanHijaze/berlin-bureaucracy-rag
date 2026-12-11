"""Load test of the real app with stubbed OpenAI and Pinecone: no paid calls.

Starts the FastAPI app in this process (real corpus, BM25, Qdrant local mode,
guardrails, routes), with every external call replaced by a fake that sleeps
for a realistic time and returns a fixed response:

- query expansion and the injection check (gpt-4.1-mini), the answer
  (gpt-5.6, structured), the query embedding: a fake OpenAI client;
- the reranker: a fake Pinecone scorer (or, with --reranker local, the real
  cross-encoder on this machine's CPU; free, but loads a 2.3 GB model).

A real OpenAI client can't be created while the test runs, and the API keys
are overridden with invalid ones, so even a missed call could not be billed.
The answer cache is off and both daily request limits (global and per IP) are
lifted, so every request goes through the whole pipeline.

Then it sends increasing numbers of concurrent requests and reports requests
per second, P50 / P95 latency and errors per level.

Usage (from the project root; stop the running app first, because Qdrant's
local mode allows one process per folder):
    python scripts/load_test.py
    python scripts/load_test.py --levels 1,5,10,20 --requests-per-worker 3
    python scripts/load_test.py --reranker local --out eval_results/load_test_local.json
"""

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openai.types.chat import ChatCompletion, ParsedChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.parsed_chat_completion import (
    ParsedChatCompletionMessage,
    ParsedChoice,
)
from openai.types.completion_usage import CompletionUsage
from openai.types.create_embedding_response import CreateEmbeddingResponse
from openai.types.create_embedding_response import Usage as EmbeddingUsage
from openai.types.embedding import Embedding
from pydantic import BaseModel

INVALID_KEY = "load-test-invalid-key"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_LEVELS = "1,5,10,20"
DEFAULT_OUT = Path("eval_results/load_test.json")
PORT = 8765
# Seconds per stubbed call, close to the live app's logged timings.
DELAYS = {
    "expansion": 0.6,
    "injection_check": 0.4,
    "embedding": 0.15,
    "rerank": 0.3,
    "answer": 4.0,
}
# A spread of real dev questions (all four topics, English, German, Arabic).
QUESTIONS = [
    "How long do I have to complete my Anmeldung after moving in?",
    "How do I apply for a student residence permit?",
    "What documents are required for a student residence permit?",
    "How many days am I allowed to work as an international student?",
    "Which health insurance options are available to international students?",
    "What documents do I need to enroll in health insurance?",
    "Wie viele Tage darf ich als Student im Jahr arbeiten?",
    "كم من الوقت لدي لتسجيل عنواني بعد الانتقال إلى برلين؟",
]
CHUNK_HEADER = re.compile(r"--- CHUNK 1 \[([^\]]+)\] ---")
QUESTION_LINE = "Question: "
HTTP_OK = 200
PERCENTILES = (50, 95)


# Zero tokens: real responses always carry usage, and a fake call costs nothing.
ZERO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def chat_completion(model: str, content: str) -> ChatCompletion:
    """A real SDK ChatCompletion with one choice, as ``create`` returns."""
    message = ChatCompletionMessage(role="assistant", content=content)
    choice = Choice(index=0, finish_reason="stop", logprobs=None, message=message)
    return ChatCompletion(
        id="load-test",
        created=int(time.time()),
        model=model,
        object="chat.completion",
        choices=[choice],
        usage=CompletionUsage(**ZERO_USAGE),
    )


def parsed_completion(model: str, parsed: BaseModel) -> ParsedChatCompletion:
    """A real SDK ParsedChatCompletion, as ``parse`` returns (no refusal)."""
    kind = type(parsed)
    message = ParsedChatCompletionMessage[kind](
        role="assistant",
        content=parsed.model_dump_json(),
        refusal=None,
        parsed=parsed,
    )
    choice = ParsedChoice[kind](
        index=0, finish_reason="stop", logprobs=None, message=message
    )
    return ParsedChatCompletion[kind](
        id="load-test",
        created=int(time.time()),
        model=model,
        object="chat.completion",
        choices=[choice],
        usage=CompletionUsage(**ZERO_USAGE),
    )


class FakeOpenAI:
    """Stands in for the OpenAI client: sleeps, then returns a fixed reply.

    Replies are the OpenAI SDK's own response types (with ``refusal``,
    ``parsed``, ``finish_reason``, ``usage`` and ``model``), so the app reads
    them exactly as it reads real responses; usage is zero tokens. Embeddings
    return the cached vector of a corpus chunk (picked by a hash of the text),
    so semantic search and the off-topic check behave as with real vectors.
    """

    def __init__(self, vectors: np.ndarray, delays: dict[str, float]) -> None:
        """Keep the chunk vectors and the delay per step."""
        self._vectors = vectors
        self._delays = delays
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create, parse=self._parse)
        )
        self.embeddings = SimpleNamespace(create=self._embed)

    def _create(self, model: str, messages: list[dict], **_: object) -> ChatCompletion:
        """Query expansion: the question unchanged plus German keywords."""
        time.sleep(self._delays["expansion"])
        prompt = messages[-1]["content"]
        question = prompt.rsplit(QUESTION_LINE, 1)[-1].strip()
        return chat_completion(
            model, f"English: {question}\nGerman: Anmeldung Aufenthaltstitel"
        )

    def _parse(
        self,
        model: str,
        messages: list[dict],
        response_format: type[BaseModel],
        **_: object,
    ) -> ParsedChatCompletion:
        """The injection check (never an injection) or a cited answer."""
        if response_format.__name__ == "InjectionCheck":
            time.sleep(self._delays["injection_check"])
            return parsed_completion(model, response_format(injection=False))
        time.sleep(self._delays["answer"])
        match = CHUNK_HEADER.search(messages[-1]["content"])
        source = match.group(1) if match else "unknown.md"
        answer = response_format(
            answer=f"Stub answer from the load test [{source}].",
            citations=[source],
            refused=False,
        )
        return parsed_completion(model, answer)

    def _embed(
        self, model: str, input: list[str], **_: object  # noqa: A002
    ) -> CreateEmbeddingResponse:
        """One cached chunk vector per text."""
        time.sleep(self._delays["embedding"])
        data = []
        for index, text in enumerate(input):
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            row = int.from_bytes(digest[:4], "big") % len(self._vectors)
            data.append(
                Embedding(
                    embedding=self._vectors[row].tolist(),
                    index=index,
                    object="embedding",
                )
            )
        return CreateEmbeddingResponse(
            data=data,
            model=model,
            object="list",
            usage=EmbeddingUsage(prompt_tokens=0, total_tokens=0),
        )


class FakePineconeScorer:
    """Stands in for the Pinecone reranker: sleeps, keeps the fused order."""

    name = "pinecone"

    def __init__(self, delay: float) -> None:
        """Keep the delay per rerank call."""
        self._delay = delay

    def score(self, question: str, texts: list[str]) -> list[float]:
        """Descending scores, so the first-stage order is kept."""
        time.sleep(self._delay)
        return [1.0 - index / len(texts) for index in range(len(texts))]


def block_real_openai(*_: object, **__: object) -> None:
    """Replaces the OpenAI constructor during the test."""
    raise RuntimeError("The load test must not create a real OpenAI client")


def percentile(values: list[float], share: int) -> float | None:
    """The given percentile (numpy's linear interpolation), or None."""
    return round(float(np.percentile(values, share)), 3) if values else None


def summarize(concurrency: int, results: list[tuple[float, bool]], wall: float) -> dict:
    """One level's numbers.

    Args:
        concurrency: Concurrent workers of the level.
        results: ``(seconds, ok)`` per request.
        wall: Seconds from the first request to the last reply.

    Returns:
        ``concurrency``, ``requests``, ``errors``, ``requests_per_second``,
        ``p50_seconds``, ``p95_seconds`` (over successful requests).
    """
    ok_seconds = [seconds for seconds, ok in results if ok]
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "errors": sum(not ok for _, ok in results),
        "requests_per_second": round(len(ok_seconds) / wall, 2) if wall else None,
        "p50_seconds": percentile(ok_seconds, PERCENTILES[0]),
        "p95_seconds": percentile(ok_seconds, PERCENTILES[1]),
    }


def run_level(send: Callable[[str], bool], concurrency: int, requests: int) -> dict:
    """Send ``requests`` requests with ``concurrency`` workers.

    Args:
        send: Sends one question; returns True on success.
        concurrency: Concurrent workers.
        requests: Total requests of the level.

    Returns:
        The ``summarize`` result.
    """

    def timed(number: int) -> tuple[float, bool]:
        start = time.perf_counter()
        try:
            ok = send(QUESTIONS[number % len(QUESTIONS)])
        except Exception:  # noqa: BLE001
            ok = False
        return time.perf_counter() - start, ok

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(timed, range(requests)))
    return summarize(concurrency, results, time.perf_counter() - start)


def format_table(levels: list[dict]) -> str:
    """The results as a plain-text table."""
    lines = ["concurrency  requests  errors  req/s   P50 s   P95 s"]
    for level in levels:
        rps, p50, p95 = (
            str(level[key])
            for key in ("requests_per_second", "p50_seconds", "p95_seconds")
        )
        lines.append(
            f"{level['concurrency']:>11}  {level['requests']:>8}  {level['errors']:>6}"
            f"  {rps:>5}  {p50:>6}  {p95:>6}"
        )
    return "\n".join(lines)


class PermanentPatch:
    """Applies patches for the rest of the process (the script's own run).

    Tests pass pytest's ``monkeypatch`` instead, which undoes them.
    """

    @staticmethod
    def setattr(target: object, name: str, value: object) -> None:
        """Set an attribute."""
        setattr(target, name, value)

    @staticmethod
    def setenv(name: str, value: str) -> None:
        """Set an environment variable."""
        os.environ[name] = value


def install_stubs(
    reranker: str, delays: dict[str, float], patch: object = PermanentPatch
) -> None:
    """Replace every external call and key before the app starts.

    Args:
        reranker: "stub" (fake Pinecone) or "local" (the real cross-encoder).
        delays: Seconds per stubbed call, keyed like ``DELAYS``.
        patch: Applies the changes: ``PermanentPatch`` or pytest's
            ``monkeypatch`` (anything with ``setattr`` and ``setenv``).

    Raises:
        SystemExit: If the vector cache is missing (it would need embedding).
    """
    import berlin_rag.api.main as app_main
    import berlin_rag.generation.answer as answer
    import berlin_rag.openai_client as openai_client
    from berlin_rag.api.rate_limit import DailyRequestLimiter
    from berlin_rag.config import CACHE_DIR, get_settings
    from berlin_rag.corpus.loading import build_corpus
    from berlin_rag.retrieval.embeddings import cached_vectors, corpus_fingerprint

    # Invalid keys: environment variables win over .env, so no real key is
    # available to this process; the cached settings are read again.
    patch.setenv("OPENAI_API_KEY", INVALID_KEY)
    patch.setenv("PINECONE_API_KEY", INVALID_KEY)
    patch.setenv("RERANKER", "pinecone" if reranker == "stub" else "local")
    get_settings.cache_clear()

    _, chunks = build_corpus()
    if not (CACHE_DIR / f"vectors_{corpus_fingerprint(chunks)}.npy").exists():
        raise SystemExit("No vector cache; run rebuild-index first (free).")
    patch.setattr(openai_client, "OpenAI", block_real_openai)
    patch.setattr(
        openai_client,
        "_client",
        # float32: the fake's own copy adds less to measured memory.
        FakeOpenAI(cached_vectors(chunks).astype(np.float32), delays),
    )
    if reranker == "stub":
        fake_scorer = FakePineconeScorer(delays["rerank"])
        patch.setattr(answer, "build_scorer", lambda *_: fake_scorer)
    else:
        real_build_scorer = answer.build_scorer
        patch.setattr(answer, "build_scorer", lambda *_: real_build_scorer("local"))
    patch.setattr(answer, "AnswerCache", lambda: None)
    patch.setattr(
        app_main,
        "DailyRequestLimiter",
        lambda: DailyRequestLimiter(limit=10**9, per_client_limit=10**9),
    )


def start_server(port: int) -> tuple[object, threading.Thread]:
    """Start the app with uvicorn in a background thread and wait for it."""
    import httpx
    import uvicorn

    from berlin_rag.api.main import create_app

    config = uvicorn.Config(
        create_app(), host="127.0.0.1", port=port, log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 300
    while time.time() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health").status_code == HTTP_OK:
                return server, thread
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise SystemExit("The app did not start within 300 s.")


def main(argv: list[str]) -> None:
    """Run the load test and save the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--levels", default=DEFAULT_LEVELS)
    parser.add_argument("--requests-per-worker", type=int, default=3)
    parser.add_argument("--reranker", choices=["stub", "local"], default="stub")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    levels = [int(level) for level in args.levels.split(",")]

    import logging

    import httpx

    from berlin_rag.provenance import run_info

    install_stubs(args.reranker, DELAYS)
    server, thread = start_server(args.port)
    logging.getLogger("berlin_rag").setLevel(logging.WARNING)
    url = f"http://127.0.0.1:{args.port}/ask"

    with httpx.Client(timeout=120, limits=httpx.Limits(max_connections=200)) as client:

        def send(question: str) -> bool:
            return client.post(url, json={"question": question}).status_code == HTTP_OK

        send(QUESTIONS[0])  # warm-up, not measured
        results = []
        for concurrency in levels:
            level = run_level(send, concurrency, concurrency * args.requests_per_worker)
            results.append(level)
            print(format_table([level]).splitlines()[-1], flush=True)

    server.should_exit = True
    thread.join(timeout=30)
    print()
    print(format_table(results))
    args.out.write_text(
        json.dumps(
            {
                "settings": {
                    "stubbed": "OpenAI (expansion, injection check, embedding, answer)"
                    + (" and Pinecone" if args.reranker == "stub" else ""),
                    "reranker": args.reranker,
                    "delays_seconds": DELAYS,
                    "requests_per_worker": args.requests_per_worker,
                    "answer_cache": "off",
                    **run_info(),
                },
                "levels": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main(sys.argv[1:])
