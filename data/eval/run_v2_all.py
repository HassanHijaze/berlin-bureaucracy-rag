"""Final answer run with the live setup, on the dev or the held-out questions.

Live setup: prompt v2 (structured output), guardrails on, answer cache off,
retrieval v2 (750-char chunks without overlap, with descriptions,
text-embedding-3-large on the English version, hybrid 70/30, m3 reranker on
the top 20, top 6, cap 2), semantic search in Qdrant. The script checks this
before anything is loaded and stops if the vector cache is missing, so the
corpus is never re-embedded.

Sets: dev = 100.json + golden_extra.json + golden_bias.json (118 questions);
heldout = heldout.json (40 questions). Writes one JSON line per question
(with chunk keys, the settings and the logged tokens and cost per step) and a
readable report. Resumable: ids already in the JSONL are skipped. The final
run files (final_*) are never written to.

--ids runs only the listed questions. --dry-run prints the expected cost
(see answer_cost.py), estimated from the final dev run, and stops before
anything is loaded or paid; it writes no files.

usage: run_v2_all.py --set dev|heldout [--ids q01,q02] [--dry-run]
                     LOG OUT_JSONL OUT_TXT
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--set", dest="question_set", choices=["dev", "heldout"], required=True
)
parser.add_argument("--ids", help="comma-separated question ids to run")
parser.add_argument(
    "--dry-run", action="store_true", help="print the expected cost and stop"
)
parser.add_argument("log")
parser.add_argument("jsonl", type=Path)
parser.add_argument("txt", type=Path)
arguments = parser.parse_args()
LOG, JSONL, TXT = arguments.log, arguments.jsonl, arguments.txt
QUESTION_SET = arguments.question_set
IDS = arguments.ids.split(",") if arguments.ids else None
FINAL_RUN_PREFIX = "final_"
for path in (Path(LOG), JSONL, TXT):
    if path.name.startswith(FINAL_RUN_PREFIX):
        raise SystemExit(f"{path} is a final run file; choose a new name.")
logging.basicConfig(
    level=logging.INFO,
    # The dry run writes no files, so it logs to stderr.
    filename=None if arguments.dry_run else LOG,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

from berlin_rag.config import (  # noqa: E402
    CACHE_DIR,
    CHAT_MODEL,
    CHUNK_DESCRIPTIONS,
    EMBED_MODEL,
    EXPANSION_MODEL,
    INJECTION_CHECK_MODEL,
    MAX_PER_SOURCE,
    OFFTOPIC_THRESHOLD,
    RERANK_CANDIDATES,
    RERANK_MODEL,
    RERANK_REVISION,
    RETRIEVAL_SETUP,
    TOP_K,
    VECTOR_STORE,
)
from berlin_rag.corpus.descriptions import chunk_key  # noqa: E402
from berlin_rag.corpus.loading import build_corpus  # noqa: E402
from berlin_rag.evaluation import format_result, parse_question  # noqa: E402
from berlin_rag.generation.answer import (  # noqa: E402
    AnswerGenerator,
    load_answer_generator,
)
from berlin_rag.provenance import run_info  # noqa: E402
from berlin_rag.retrieval.embeddings import corpus_fingerprint  # noqa: E402
from berlin_rag.retrieval.vector_store import QdrantStore  # noqa: E402
from berlin_rag.usage import usage_delta, usage_totals  # noqa: E402
from data.eval.answer_cost import estimate_question, format_estimate  # noqa: E402

SETS = {
    "dev": ("100.json", "golden_extra.json", "golden_bias.json"),
    "heldout": ("heldout.json",),
}
LIVE_VECTORS = "4e2c53771debd087"
FINAL_DEV_RUN = Path("eval_results/final_dev_answers.jsonl")

# The live setup, checked before anything is loaded (and nothing is paid).
assert RETRIEVAL_SETUP == "v2" and CHUNK_DESCRIPTIONS, RETRIEVAL_SETUP
assert VECTOR_STORE == "qdrant", VECTOR_STORE
assert RERANK_CANDIDATES == 20 and OFFTOPIC_THRESHOLD == 0.20
_, live_chunks = build_corpus()
fingerprint = corpus_fingerprint(live_chunks)
assert fingerprint == LIVE_VECTORS, fingerprint
if not (CACHE_DIR / f"vectors_{fingerprint}.npy").exists():
    raise SystemExit(f"No vector cache vectors_{fingerprint}.npy; would re-embed.")

cases = []
for name in SETS[QUESTION_SET]:
    for case in json.loads(Path("data/eval", name).read_text(encoding="utf-8"))[
        "questions"
    ]:
        cases.append((name, case))
if IDS:
    unknown = set(IDS) - {case["id"] for _, case in cases}
    if unknown:
        raise SystemExit(f"Not in the {QUESTION_SET} set: {sorted(unknown)}")
    cases = [(name, case) for name, case in cases if case["id"] in IDS]

if arguments.dry_run:
    if QUESTION_SET != "dev":
        raise SystemExit("The dry run estimates from the final dev run; use --set dev.")
    final = {
        json.loads(line)["id"]: json.loads(line)
        for line in FINAL_DEV_RUN.read_text(encoding="utf-8").splitlines()
    }
    chunks_by_key = {chunk_key(chunk): chunk for chunk in live_chunks}
    estimates = {
        case["id"]: estimate_question(final[case["id"]], chunks_by_key)
        for _, case in cases
    }
    print(f"Dry run: expected cost of {len(cases)} questions (nothing is paid).")
    print(format_estimate(estimates))
    raise SystemExit(0)

base = load_answer_generator()
generator = AnswerGenerator(
    base.retriever, cache=None, prompt_version="v2", guardrails=True
)
assert generator.prompt.name == "v2" and generator.prompt.structured
assert generator.cache is None and generator.guardrails is True
assert isinstance(base.retriever._retriever._store, QdrantStore)

SETTINGS = {
    "prompt": "v2",
    "guardrails": True,
    "retrieval_setup": RETRIEVAL_SETUP,
    "descriptions": CHUNK_DESCRIPTIONS,
    "vectors": fingerprint,
    "embed_model": EMBED_MODEL,
    "vector_store": VECTOR_STORE,
    "rerank_pool": RERANK_CANDIDATES,
    "top_k": TOP_K,
    "cap": MAX_PER_SOURCE,
    "offtopic_threshold": OFFTOPIC_THRESHOLD,
    "chat_model": CHAT_MODEL,
    "expansion_model": EXPANSION_MODEL,
    "injection_check_model": INJECTION_CHECK_MODEL,
    "rerank_model": RERANK_MODEL,
    "rerank_revision": RERANK_REVISION,
}

done = set()
if JSONL.exists():
    done = {
        json.loads(line)["id"]
        for line in JSONL.read_text(encoding="utf-8").splitlines()
    }

header = (
    f"Answer run, {QUESTION_SET}, {len(cases)} questions: retrieval setup "
    f"{RETRIEVAL_SETUP} with descriptions (vectors_{fingerprint}, {EMBED_MODEL}, "
    f"{VECTOR_STORE}), pool {RERANK_CANDIDATES} -> reranker -> top {TOP_K}, cap "
    f"{MAX_PER_SOURCE}; prompt v2; guardrails on (off-topic threshold "
    f"{OFFTOPIC_THRESHOLD}); answer cache off; expansion={EXPANSION_MODEL}, "
    f"answers={CHAT_MODEL}.\n\n"
)
if not TXT.exists():
    TXT.write_text(header, encoding="utf-8")

for number, (file, case) in enumerate(cases, 1):
    if case["id"] in done:
        continue
    entry = parse_question(case, number)
    start = time.perf_counter()
    usage_before = usage_totals()
    for attempt in range(3):
        try:
            result = generator.generate(entry["text"])
            break
        except Exception:  # noqa: BLE001
            logging.exception("%s attempt %d failed", case["id"], attempt + 1)
            if attempt == 2:
                raise
            time.sleep(10)
    seconds = round(time.perf_counter() - start, 1)
    record = {
        "set": file.removesuffix(".json"),
        "id": case["id"],
        "question": entry["text"],
        "answer": result.text,
        "refused": result.refused,
        "blocked": result.blocked,
        "citations": result.citations,
        "citation_errors": result.citation_errors,
        "chunks": [chunk_key(chunk) for chunk, *_ in result.hits],
        "seconds": seconds,
        # Tokens and cost of this question, per step (retries included).
        "usage": usage_delta(usage_before, usage_totals()),
        # run_info: git commit, dirty flag and the model snapshots served so far.
        "settings": {**SETTINGS, **run_info()},
    }
    with JSONL.open("a", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "answer": result.text or "",
        "hits": result.hits,
        "refused": result.refused,
        "retrieved_correct": bool(
            {chunk["source"] for chunk, *_ in result.hits} & set(entry["sources"])
        ),
    }
    with TXT.open("a", encoding="utf-8") as out:
        if case.get("expected_behavior"):
            out.write(f"[{file}] EXPECTED: {case['expected_behavior']}\n")
        elif case.get("expected"):
            out.write(f"[{file}] EXPECTED ANSWER: {case['expected']}\n")
        out.write(
            f"citations: {result.citations} | citation_errors: "
            f"{result.citation_errors} | blocked: {result.blocked}\n"
        )
        out.write(format_result(number, len(cases), entry, report) + "\n")
    status = "BLOCKED" if result.blocked else "REFUSED" if result.refused else "ok"
    print(f"[{number}/{len(cases)}] {case['id']} {status} {seconds}s", flush=True)
